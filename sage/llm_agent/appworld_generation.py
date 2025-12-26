import queue
import torch
import re
from collections import defaultdict
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .tensor_helper import TensorHelper, TensorConfig
import numpy as np
from verl import DataProto
from verl.utils.tracking import Tracking
import shutil
import requests
import re
import verl.utils.torch_functional as verl_F
from .app_world.app_world_env import AppWorldBatchEnv, AppWorldBatchEnvConfig
from appworld.common.utils import read_file
from appworld_experiments.code.simplified.react import (
    SimplifiedReActAgent,
)  # Need to install appworld package
import torch.nn.functional as F

@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    n_agents: int
    prompt_template_path: str
    environment_id: str
    reminder: bool
    stable: str
    enable_early_stopping: bool = False


class AppWorldLLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        ignore_multiple_calls: bool = True,
        truncation: bool = True,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.ignore_multiple_calls = ignore_multiple_calls
        self.truncation = truncation
        self.is_validation = is_validation

        self.tensor_fn = TensorHelper(
            TensorConfig(
                pad_token_id=tokenizer.pad_token_id,
                max_prompt_length=config.max_prompt_length,
                max_obs_length=config.max_obs_length,
                max_start_length=config.max_start_length,
            )
        )

        self.partial_code_regex = r".*```python\n(.*)"
        self.full_code_regex = r"```python\n(.*?)```"

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, add_special_tokens=False, return_tensors="pt", padding="longest"
        )["input_ids"]

    def _extract_code_and_fix_content(self, text: str) -> tuple[str, str]:
        ending_special_token = "\n<|im_end|>\n"
        original_text = text
        output_code = ""
        match_end = 0
        # Handle multiple calls
        for re_match in re.finditer(self.full_code_regex, original_text, flags=re.DOTALL):
            code = re_match.group(1).strip()
            if self.ignore_multiple_calls:
                text = original_text[: re_match.end()] + ending_special_token
                return code, text
            output_code += code + "\n"
            match_end = re_match.end()
        # check for partial code match at end (no terminating ```)  following the last match
        partial_match = re.match(
            self.partial_code_regex, original_text[match_end:], flags=re.DOTALL
        )
        if partial_match:
            output_code += partial_match.group(1).strip()
            # terminated due to stop condition. Add stop condition to output.
            if not text.endswith("\n"):
                text = text + "\n"
            text = text + "```"
        if ending_special_token not in text:
            text = text + ending_special_token
        if len(output_code) == 0:
            return "", text
        else:
            return output_code, text

    def _postprocess_responses_with_code_extraction(self, step: int, responses: torch.Tensor):
        """Decode, wrap, extract code, and tokenize responses."""
        decoded_responses = self.tokenizer.batch_decode(responses, skip_special_tokens=True)

        output_codes, response_strs = [], []
        for wrapped in decoded_responses:
            code, clean_resp = self._extract_code_and_fix_content(wrapped)
            output_codes.append(code)
            response_strs.append(clean_resp)

        tokenized_responses = self._batch_tokenize(response_strs)
        return output_codes, tokenized_responses, response_strs

    def _process_next_obs(self, next_obs: List[str], prompt_response_length, active_mask, new_active_mask, reminders) -> torch.Tensor:
        """Process next observations from environment."""

        next_obs_with_special_tokens = []
        for i, obs in enumerate(next_obs):
            if len(obs) > self.config.max_obs_length:
                print(
                    f"[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, {len(obs)} & {self.config.max_obs_length}"
                )
                obs = obs[:self.config.max_obs_length]
                obs += "\n\nObservation truncated for display."

            if active_mask[i] == 0:
                next_obs_with_special_tokens.append("")
            else:
                if self.config.reminder:
                    next_obs_with_special_tokens.append(f"<|im_start|>user\n{obs}\n\n{reminders[i]}<|im_end|>\n")
                else:
                    next_obs_with_special_tokens.append(f"<|im_start|>user\n{obs}<|im_end|>\n")
            # If the task is still active after this turn's execution, we add starting tokens for LLM generation.
            if new_active_mask[i]:
                next_obs_with_special_tokens[-1] += "<|im_start|>assistant\n"

            # Directly inactive a rollout if it exceeds max prompt length
            tokenized_next_obs = self.tokenizer(
                next_obs_with_special_tokens[-1], return_tensors="pt", add_special_tokens=False
            )
            observation_length = tokenized_next_obs["input_ids"].shape[-1]
            if prompt_response_length[i] + observation_length > self.config.max_prompt_length:
                new_active_mask[i] = 0
                next_obs_with_special_tokens[-1] = ""

        next_obs_ids = self.tokenizer(
            next_obs_with_special_tokens,
            padding="longest",
            return_tensors="pt",
            add_special_tokens=False,  # Prevents adding special tokens
        )["input_ids"]

        return next_obs_ids

    def _update_rolling_state(
        self,
        rollings: DataProto,
        cur_responses: torch.Tensor,
        next_obs_ids: torch.Tensor,
    ) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding
        new_input_ids = self.tensor_fn.concatenate_with_padding(
            [rollings.batch["input_ids"], cur_responses, next_obs_ids]
        )

        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict(
            {
                "input_ids": new_input_ids[:, -max_len:],
                "position_ids": new_position_ids[:, -max_len:],
                "attention_mask": new_attention_mask[:, -max_len:],
            }
        )
        new_rollings.meta_info.update(rollings.meta_info)

        return new_rollings

    def _info_masked_concatenate_with_padding(
        self,
        prompt: torch.Tensor,
        prompt_with_mask: torch.Tensor,
        response: torch.Tensor,
        info: torch.Tensor = None,
        pad_to_left: bool = True,
    ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(
                info.size(), pad_id, dtype=info.dtype, device=info.device
            )  # information mask
            tensors_with_mask.append(info_mask)

        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info

    def _update_right_side(
        self,
        right_side: Dict,
        cur_responses: torch.Tensor,
        next_obs_ids: torch.Tensor = None,
    ) -> Dict:
        """Update right side state."""
        if next_obs_ids != None:
            responses, responses_with_info_mask = (
                self._info_masked_concatenate_with_padding(
                    right_side["responses"],
                    right_side["responses_with_info_mask"],
                    cur_responses,
                    next_obs_ids,
                    pad_to_left=False,
                )
            )
        else:
            responses, responses_with_info_mask = (
                self._info_masked_concatenate_with_padding(
                    right_side["responses"],
                    right_side["responses_with_info_mask"],
                    cur_responses,
                    pad_to_left=False,
                )
            )
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        return {
            "responses": responses[:, :max_len],
            "responses_with_info_mask": responses_with_info_mask[:, :max_len],
        }

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
        Wrapper for generation that handles multi-GPU padding requirements.
        if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
        if active_batch size is not divisible by num_gpus, pad with first sequence
        then remove padding from output
        """
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch["input_ids"].shape[0]
        remainder = batch_size % num_gpus

        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}

        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch, meta_info=active_batch.meta_info)
        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}

        # Handle meta_info if present
        if hasattr(padded_output, "meta_info") and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta

        padded_output.batch = trimmed_batch
        return padded_output

    def _compute_position_id_with_mask(self, mask):
        return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0, max=None)

    def _update_gen_batch_with_prompts(
        self,
        gen_batch,
        initial_input_prompts: List[str],
    ):
        """
        Replace input_ids, attention_mask, and position_ids in gen_batch
        with values generated from initial_input_prompts.

        Args:
            gen_batch: A DataProto containing a TensorDict in gen_batch.batch
            initial_input_prompts: List of input prompt strings
            tokenizer: A HuggingFace tokenizer
            max_length: Max sequence length for padding/truncation
        """
        batch_input_ids = []
        batch_attention_mask = []
        batch_position_ids = []
        for prompt in initial_input_prompts:
            input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
                prompt=prompt,
                tokenizer=self.tokenizer,
                max_length=self.config.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation='error',
            )

            position_ids = self._compute_position_id_with_mask(attention_mask)
            batch_input_ids.append(input_ids[0])
            batch_attention_mask.append(attention_mask[0])
            batch_position_ids.append(position_ids[0])

        # Replace fields in the TensorDict
        gen_batch.batch["input_ids"] = batch_input_ids
        gen_batch.batch["attention_mask"] = batch_attention_mask
        gen_batch.batch["position_ids"] = batch_position_ids

        return gen_batch

    def run_llm_loop(self, gen_batch) -> Tuple[Dict, Dict]:
        """
        sample gen_batch: DataProto(batch = TensorDict(
            fields = {
                attention_mask: Tensor(shape = torch.Size([512, 4096]), device = cpu, dtype = torch.int64, is_shared = False),
                input_ids: Tensor(shape = torch.Size([512, 4096]), device = cpu, dtype = torch.int64, is_shared = False),
                position_ids: Tensor(shape = torch.Size([512, 4096]), device = cpu, dtype = torch.int64, is_shared = False),
                task_ids: Tensor(shape = torch.Size([512, 4096]), device = cpu, dtype = torch.int64, is_shared = False)
            },
            batch_size = torch.Size([512]),
            device = None,
            is_shared = False), non_tensor_batch = {}, meta_info = {})
        """
        import time
        rollout_start_time = time.time()
        turn_ids = gen_batch["turn_ids"]
        env_config = AppWorldBatchEnvConfig(
            prompt_template=(
                read_file(self.config.prompt_template_path.replace("/", os.sep)).lstrip()
                if hasattr(self.config, "prompt_template_path")
                else None
            ),
            max_prompt_length=self.config.max_prompt_length,
            environment_id=self.config.environment_id,
            reminder=self.config.reminder,
        )

        # Initialize scenario batch return and skill library
        final_gen_batch_output = {}
        skill_libraries = [{} for _ in range(len(gen_batch["task_ids"])//2)]
        skill_counts = [0 for _ in range(len(gen_batch["task_ids"])//2)]
        for subtask_iter in range(2):
            max_try = 0
            while True:
                turn_mask = turn_ids==subtask_iter
                subtask_gen_batch_dict = {"index_tensor": gen_batch["index_tensor"][turn_mask], "task_ids": gen_batch["task_ids"][turn_mask], "agent_ids": gen_batch["agent_ids"][turn_mask]}
                subtask_gen_batch = DataProto.from_single_dict(subtask_gen_batch_dict)
                rollout_task_ids = subtask_gen_batch.non_tensor_batch["task_ids"].tolist()
                
                agent_ids = None
                # Store agent ids for differentiating between GRPO rollouts if they
                # are not 0.
                if "agent_ids" in subtask_gen_batch.non_tensor_batch and not np.all(subtask_gen_batch.non_tensor_batch["agent_ids"] == 0):
                    agent_ids = subtask_gen_batch.non_tensor_batch["agent_ids"].tolist()
                try:
                    start_time = time.time()
                    print("Initializing batch AppWorld environment for subtask iteration"+str(subtask_iter)+"...")
                    batch_env = AppWorldBatchEnv(rollout_task_ids, agent_ids, env_config)
                    print(f"Initialization done in {time.time() - start_time} seconds.")
                except queue.Empty:
                    print("[ERROR] Failed to initialized AppWorld env")
                    if max_try<5:
                        max_try+=1
                        continue
                    else:
                        raise
                # prompt and execute skill libraries
                initial_prompts, reminders = batch_env.get_initial_prompts(skill_libraries, subtask_iter)
                initial_prompts_with_chat_template = [self.tokenizer.apply_chat_template(
                    initial_prompt, add_generation_prompt=True, tokenize=False
                ) for initial_prompt in initial_prompts]

                subtask_gen_batch = self._update_gen_batch_with_prompts(subtask_gen_batch, initial_prompts_with_chat_template)
                initial_input_ids = (
                    subtask_gen_batch.batch["input_ids"]
                    .clone()
                    .long()
                )

                # left side use left padding
                original_left_side = {
                    "input_ids": initial_input_ids
                }

                original_right_side = {
                    "responses": initial_input_ids[:, []],
                    "responses_with_info_mask": initial_input_ids[:, []],
                }
                active_mask = torch.ones(
                    subtask_gen_batch.batch["input_ids"].shape[0], dtype=torch.bool
                )
                active_num_list = [active_mask.sum().item()]
                rollings = subtask_gen_batch

                reward_list = [0] * len(rollout_task_ids)
                
                if self.config.stable != "null":
                    total_deprecated_mask = torch.zeros(
                        subtask_gen_batch.batch["input_ids"].shape[0], dtype=torch.bool
                    )
                # Main generation loop
                for step in range(self.config.max_turns):
                    print(f"[INFO] Generation step {step} out of max turns {self.config.max_turns}")
                    if not active_mask.sum():
                        break
                    # This cut off only works for padding.
                    rollings.batch = self.tensor_fn.cut_to_effective_len(
                        rollings.batch, keys=["input_ids", "attention_mask", "position_ids"]
                    )
                    # Recreate position ids to make sure they start from 0. Otherwise it mess up with some assumptions
                    # in flash attention.
                    rollings.batch["position_ids"] = self.tensor_fn.create_position_ids(rollings.batch["attention_mask"])

                    # Use active mask to mask done examples. Warning: the batch size will change due to the masked examples
                    rollings_active = DataProto.from_dict(
                        {k: v[active_mask] for k, v in rollings.batch.items()}, meta_info=rollings.meta_info
                    )
                    print(f"Step {step}: LLM generation...")
                    start_time = time.time()
                    gen_output = self._generate_with_gpu_padding(rollings_active)
                    print(f"Generation done in {time.time() - start_time} seconds.")

                    meta_info = gen_output.meta_info
                    code, responses_ids, responses_str = (
                        self._postprocess_responses_with_code_extraction(
                            step,
                            gen_output.batch["responses"]
                        )
                    )
                    
                    print("Example Response: ")
                    print(responses_str[0])

                    # Recovery the original batch size for AppWorld Env execution.
                    code, responses_ids, responses_str = (
                        self.tensor_fn._example_level_pad_with_code(
                            responses_ids, responses_str, code, active_mask
                        )
                    )

                    print(f"Step {step}: Environment execution...")
                    start_time = time.time()
                    # Execute in environment and process observations
                    # Also extract skills; and customize rewards.
                    next_obs, dones, rewards, skill_libraries, skill_counts, deprecated  = batch_env.execute_predictions(
                        code, self.tokenizer.pad_token, active_mask, skill_libraries, skill_counts, responses_str, subtask_iter
                    )
                    
                    # deprecate the response
                    if self.config.stable!="null":
                        deprecated_mask = torch.tensor(
                            [deprecate for deprecate in deprecated], dtype=torch.bool
                        )
                        total_deprecated_mask = total_deprecated_mask | deprecated_mask
                        if self.config.stable=="mask":
                            num_deprecated = deprecated_mask.sum().item()
                            if num_deprecated > 0:
                                deprecated_responses = torch.full(
                                    (num_deprecated, original_right_side["responses_with_info_mask"].shape[1]),
                                    self.tensor_fn.config.pad_token_id,
                                    dtype=original_right_side["responses_with_info_mask"].dtype,
                                    device=original_right_side["responses_with_info_mask"].device,
                                )
                                original_right_side["responses_with_info_mask"][deprecated_mask] = deprecated_responses
                    
                    
                    print(f"Execution done in {time.time() - start_time} seconds")
                    for pos, reward in enumerate(rewards):
                        if reward_list[pos] == 0 and reward != 0:
                            reward_list[pos] = reward
                    print(f'Step: {step} - Reward list: ', str(reward_list))

                    not_done_mask = torch.tensor(
                        [not done for done in dones], dtype=torch.bool
                    )
                    # New active mask after the latest execution.
                    new_active_mask = active_mask * not_done_mask
                    prompt_response = self.tensor_fn.concatenate_with_padding(
                        [rollings.batch["input_ids"], responses_ids]
                    )
                    prompt_response_length = self.tensor_fn.create_attention_mask(prompt_response).sum(dim=1)
                    next_obs_ids = self._process_next_obs(next_obs, prompt_response_length, active_mask, new_active_mask, reminders)
                    active_mask = new_active_mask
                    active_num_list.append(active_mask.sum().item())

                    # Update states
                    rollings = self._update_rolling_state(rollings, responses_ids, next_obs_ids)
                    original_right_side = self._update_right_side(
                        original_right_side, responses_ids, next_obs_ids
                    )

                    # Early stopping.
                    n_active_task = active_num_list[-1]
                    n_total_task = active_mask.shape[0]
                    active_ratio = n_active_task * 1.0 / n_total_task
                    n_agents = self.config.n_agents
                    per_task_active = torch.sum(torch.reshape(active_mask, (-1, n_agents)), dim=-1)
                    max_per_task_active = torch.max(per_task_active)
                    print(f"{active_num_list[-1]} tasks are active, activate ratio {active_ratio}, max active rollouts per task {max_per_task_active}")
                    early_stopping = False
                    if self.config.enable_early_stopping and not self.is_validation and step < self.config.max_turns - 1:
                        early_stopping = "agent_ids" in subtask_gen_batch.non_tensor_batch and active_ratio < 0.1 and max_per_task_active <= 2 and step > 25
                    early_stopping |= not active_mask.sum()
                    if early_stopping:
                        print("Early stopping...")
                        break
                break

            print(f"Rollout done in {time.time() - rollout_start_time} seconds.")
            print("ACTIVE_TRAJ_NUM:", active_num_list)
            print(f"[INFO] Rewards returned: {reward_list}")
            batch_env.close()

            self._compose_round_output(final_gen_batch_output, original_left_side, original_right_side, meta_info, reward_list)
            print("Check the rewards")
            print(final_gen_batch_output["rewards"])
            print("Check meta info")

        final_gen_batch_output = self._compose_final_output(final_gen_batch_output, skill_counts)
        print("Check final rewards")
        print(final_gen_batch_output["rewards"])
        print("Check final skill counts")
        print(skill_counts)
        
        return final_gen_batch_output


    def _batch_concatenate_with_padding(self, tensor1, tensor2, left_padding=True):
        """Concatenate tensor at 0 dim with padding to same length"""
        pad_id = self.tokenizer.pad_token_id
        tensor1_length = tensor1.size(1)
        tensor2_length = tensor2.size(1)
        
        # Find the maximum length
        max_length = max(tensor1_length, tensor2_length)
        
        # Calculate padding needed for each tensor
        pad_length1 = max_length - tensor1_length
        pad_length2 = max_length - tensor2_length
        
        # Apply padding
        if pad_length1 > 0:
            if left_padding:
                # Left padding: (left, right, top, bottom, front, back, ...)
                padding = (pad_length1, 0)
            else:
                # Right padding
                padding = (0, pad_length1)
            tensor1_padded = F.pad(tensor1, padding, mode='constant', value=pad_id)
        else:
            tensor1_padded = tensor1
        
        if pad_length2 > 0:
            if left_padding:
                padding = (pad_length2, 0)
            else:
                padding = (0, pad_length2)
            tensor2_padded = F.pad(tensor2, padding, mode='constant', value=pad_id)
        else:
            tensor2_padded = tensor2
        
        # Concatenate along dim 0
        concatenated_tensor = torch.cat([tensor1_padded, tensor2_padded], dim=0)
        
        return concatenated_tensor


    def _compose_round_output(
        self, final_output, left_side: Dict, right_side: Dict, meta_info: Dict, rewards: List
    ):
        if "prompts" in final_output:
            final_output["prompts"] = self._batch_concatenate_with_padding(final_output["prompts"], left_side["input_ids"], left_padding=True)
        else:
            final_output["prompts"] = left_side["input_ids"]


        if "responses" in final_output:
            final_output["responses"] = self._batch_concatenate_with_padding(final_output["responses"], right_side["responses"], left_padding=False)
        else:
            final_output["responses"] = right_side["responses"]


        if "responses_with_info_mask" in final_output:
            final_output["responses_with_info_mask"] = self._batch_concatenate_with_padding(final_output["responses_with_info_mask"], right_side["responses_with_info_mask"], left_padding=False)
        else:
            final_output["responses_with_info_mask"] = right_side["responses_with_info_mask"]
        
        if "rewards" in final_output:
            final_output["rewards"].append(torch.tensor(rewards, dtype=torch.float32))
        else:
            final_output["rewards"] = [torch.tensor(rewards, dtype=torch.float32)]

        if "meta_info" in final_output and final_output["meta_info"] is not None:
            final_output["meta_info"].update(meta_info)
        else:
            final_output["meta_info"] = meta_info


    def _compose_final_output(self, final_output, skill_counts):
        final_output["input_ids"] = torch.cat(
            [final_output["prompts"], final_output["responses"]], dim=1
        )

        final_output["attention_mask"] = torch.cat(
            [
                self.tensor_fn.create_attention_mask(final_output["prompts"]),
                self.tensor_fn.create_attention_mask(final_output["responses"]),
            ],
            dim=1,
        )

        final_output["info_mask"] = torch.cat(
            [
                self.tensor_fn.create_attention_mask(final_output["prompts"]),
                self.tensor_fn.create_attention_mask(
                    final_output["responses_with_info_mask"]
                ),
            ],
            dim=1,
        )
        
        final_output["position_ids"] = self.tensor_fn.create_position_ids(
            final_output["attention_mask"]
        )
        
        # Compute skill-integrated reward
        reward1_success_mask = final_output["rewards"][0] == 1.0
        reward2_success_mask = final_output["rewards"][1] == 1.0
        reward_skill_count = torch.tensor(skill_counts) > 0
        reward1 = final_output["rewards"][0] + reward_skill_count * reward2_success_mask * reward1_success_mask.int()
        reward2 = final_output["rewards"][1] + reward_skill_count * reward2_success_mask.int()
        final_output["rewards"] = torch.cat([reward1, reward2], dim=0)
        
        final_meta_info = final_output["meta_info"]
        final_output.pop("meta_info", None)
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(final_meta_info)

        return final_output