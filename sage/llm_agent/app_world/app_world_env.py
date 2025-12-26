import json
import queue
import re
import multiprocessing
from typing import List, Dict, Tuple
from dataclasses import dataclass
from jinja2 import Template
from .app_world_proxies import AppWorldProxy
import ast


@dataclass
class AppWorldBatchEnvConfig:
    """Configuration for the AppWorldBatchEnv class"""
    prompt_template: str = None
    task_prompts: Dict[str, str] = None  # Maps task_ids to specific prompt templates
    max_prompt_length: int = 4096
    experiment_prefix: str = "ppo_experiment_"
    environment_id: str = None  # Additional identifier to distinguish environments with same task IDs
    reminder: bool = False

class AppWorldBatchEnv:
    """
    Manages multiple AppWorld instances (each in a subprocess)
    and provides prompt template.
    """

    def __init__(self, task_ids: List[str], agent_ids: List[int], config: AppWorldBatchEnvConfig = None):
        self.task_ids = task_ids
        # uid is used to uniquely identify a simulation environment, even though two simulation env might independently
        # execute the same task.
        self.uids = []
        for i, task_id in enumerate(self.task_ids):
            uid = task_id
            if agent_ids:
                uid = f"{task_id}_a{agent_ids[i]}"
            self.uids.append(uid)
        assert len(set(self.uids)) == len(self.uids), "Duplicate uids found"

        self.config = config or AppWorldBatchEnvConfig()
        self.manager = multiprocessing.Manager()
        self.command_queues = {uid: self.manager.Queue() for uid in self.uids}
        self.response_queues = {uid: self.manager.Queue() for uid in self.uids}
        self.world_processes = {}
        self.world_proxies = {}
        self.task_completion_status = {uid: False for uid in self.uids}
        self.prompt_template = self.config.prompt_template
        self.max_prompt_length = self.config.max_prompt_length
        self._start_world_processes()

    def _start_world_processes(self):
        # Import here for safety in subprocesses
        for i, task_id in enumerate(self.task_ids):
            uid = self.uids[i]
            p = multiprocessing.Process(
                target=self._run_appworld_process,
                args=(
                    task_id,
                    uid,
                    self.command_queues[uid],
                    self.response_queues[uid],
                ),
            )
            p.start()
            self.world_processes[uid] = p

        for i, task_id in enumerate(self.task_ids):
            uid = self.uids[i]
            try:
                result = self.response_queues[uid].get(block=True, timeout=500)
            except queue.Empty:
                self.close()
                raise
            if result["status"] == "initialized":
                self.world_proxies[uid] = AppWorldProxy(
                    task_id,
                    self.command_queues[uid],
                    self.response_queues[uid],
                    result["task_info"],
                )
            else:
                raise Exception(f"Failed to initialize task {uid}: {result}")

    def _run_appworld_process(self, task_id, uid, command_queue, response_queue):
        from appworld import AppWorld

        try:
            # Create a unique experiment name incorporating the prefix, task ID, and optional environment ID
            experiment_name = f"{self.config.experiment_prefix}{uid}"
            if self.config.environment_id:
                experiment_name = f"{experiment_name}_{self.config.environment_id}"

            with AppWorld(
                task_id=task_id,
                experiment_name=experiment_name,
                raise_on_failure=False,
            ) as world:
                # Compose all available apis in app world, this is done because
                # we are snot storing appworld object in main process
                # many suprocesses are spun up, where app world objects are
                # created and we don't have access to them, so we create them as
                # simlinks using proxies
                task_info = {
                    "instruction": world.task.instruction,
                    "supervisor": world.task.supervisor,
                    "datetime": (
                        world.task.datetime.isoformat()
                        if getattr(world.task, "datetime", None)
                        else None
                    ),
                    "allowed_apps": getattr(world.task, "allowed_apps", []),
                    "app_descriptions": getattr(world.task, "app_descriptions", {}),
                    "ground_truth": None,
                    "api_docs": None,
                }
                try:
                    if hasattr(world.task, "ground_truth") and world.task.ground_truth:
                        task_info["ground_truth"] = {
                            "required_apis": list(
                                getattr(world.task.ground_truth, "required_apis", [])
                            ),
                            "required_apps": getattr(
                                world.task.ground_truth, "required_apps", []
                            ),
                            "metadata": getattr(
                                world.task.ground_truth, "metadata", {}
                            ),
                            "answer": getattr(world.task.ground_truth, "answer", None),
                        }
                except Exception:
                    pass
                try:
                    api_docs_dict = {}
                    for app_name, apis in getattr(world.task, "api_docs", {}).items():
                        api_docs_dict[app_name] = {}
                        for api_name, api_doc in apis.items():
                            try:
                                api_docs_dict[app_name][api_name] = dict(api_doc)
                            except Exception:
                                api_docs_dict[app_name][api_name] = str(api_doc)
                    task_info["api_docs"] = api_docs_dict
                except Exception:
                    pass
                # Put initialization info in the response queue
                response_queue.put({"status": "initialized", "task_info": task_info})

                # This loop is necessary to keep the subprocess alive and handle commands from the main process
                # The main process will send commands via command_queue through the AppWorldProxy objects
                while True:
                    command = command_queue.get()
                    action = command.get("action")
                    if action == "terminate":
                        break
                    elif action == "execute":
                        try:
                            code = command["code"]
                            output = world.execute(code)
                            task_completed = world.task_completed()
                            reward = 0.0
                            if task_completed:
                                evaluate_result = world.evaluate()
                                evaluate_result_dict = evaluate_result.to_dict()
                                reward = (len(evaluate_result_dict["passes"]) * 1.0 ) / evaluate_result_dict["num_tests"]
                            response_queue.put(
                                {
                                    "status": "success",
                                    "output": output,
                                    "task_completed": task_completed,
                                    "reward": reward,
                                }
                            )
                        except Exception as e:
                            response_queue.put({"status": "error", "error": str(e)})
                    elif action == "task_completed":
                        completed = world.task_completed()
                        response_queue.put({"completed": completed})
                    elif action == "evaluate":
                        if not world.task_completed():
                            print(f"[ERROR] Task {task_id} not completed yet, cannot evaluate.", flush=True)
                            response_queue.put(
                                {
                                    "status": "error",
                                    "error": "Task not completed yet",
                                }
                            )
                            continue
                        try:
                            eval_results = world.evaluate()
                        except Exception as e:
                            print(f"[ERROR] Error during evaluation for task {task_id}: {str(e)}", flush=True)
                            response_queue.put(
                                {"status": "error", "error": str(e)}
                            )
                            continue
                        if eval_results:
                            reward = eval_results.to_dict()["success"]
                            response_queue.put({
                                "status": "success",
                                "output": reward,
                            })
                        else:
                            response_queue.put(
                                {"status": "error", "error": "Evaluation failed"}
                            )
                    else:
                        print(f"[Error]Unknown action received: {action}", flush=True)

                        response_queue.put(
                            {"status": "error", "error": f"Unknown action: {action}"}
                        )
        except Exception as e:
            response_queue.put({"status": "error", "error": str(e)})
        finally:
            try:
                from appworld import AppWorld
                AppWorld.close_all()
            except Exception as e:
                print(f"[ERROR] Error closing AppWorld for task {task_id}: {str(e)}", flush=True)
                pass

    def get_world(self, uid: str) -> AppWorldProxy:
        return self.world_proxies[uid]

    def text_to_messages(self, input_str: str) -> list[dict]:
        messages_json = []
        last_start = 0

        for m in re.finditer(
            "(USER|ASSISTANT|SYSTEM):\n", input_str, flags=re.IGNORECASE
        ):
            last_end = m.span()[0]
            if len(messages_json) == 0:
                if last_end != 0:
                    raise ValueError(
                        f"Start of the prompt has no assigned role: {input_str[:last_end]}"
                    )
            else:
                if "ASSISTANT" in m.group():
                    messages_json[-1]["content"] = input_str[last_start:last_end].strip()
                else:
                    messages_json[-1]["content"] = input_str[last_start:last_end].strip()+"\n"
            role = m.group(1).lower()
            messages_json.append({"role": role, "content": None})
            last_start = m.span()[1]
        messages_json[-1]["content"] = input_str[last_start:].strip()
        return messages_json

    def get_initial_prompts(self, skill_libraries, subtask_iter) -> List[Dict]:
        prompts = []
        reminders = []
        for i, task_id in enumerate(self.task_ids):
            retrieved_skills_prompt = ""
                
            if subtask_iter == 1:
                skill_library = skill_libraries[i]
            else:
                skill_library = {}
            
            for skill in skill_library.values():
                retrieved_skills_prompt += skill + "\n\n\n"

            uid = self.uids[i]

            world_proxy = self.get_world(uid)
            try:
                world_proxy.command_queue.put({"action": "execute", "code": retrieved_skills_prompt})
                response = world_proxy.response_queue.get()
                if "Execution successful." not in response["output"]:
                    retrieved_skills_prompt = ""
            except:
                print("Skill execution failed.")
                
            app_descriptions = json.dumps(
                [
                    {"name": k, "description": v}
                    for (k, v) in world_proxy.task.app_descriptions.items()
                ],
                indent=1,
            )
            if self.config.reminder:
                template_params = {
                    "datetime": world_proxy.task.datetime,
                    "input_str": world_proxy.task.instruction,
                    "main_user": world_proxy.task.supervisor,
                    "app_descriptions": app_descriptions,
                    "relevant_apis": str(
                        getattr(
                            getattr(world_proxy.task, "ground_truth", None),
                            "required_apis",
                            [],
                        )
                    ),
                    "retrieved_skills": retrieved_skills_prompt
                }
            else:
                template_params = {
                    "input_str": world_proxy.task.instruction,
                    "main_user": world_proxy.task.supervisor,
                    "app_descriptions": app_descriptions,
                    "relevant_apis": str(
                        getattr(
                            getattr(world_proxy.task, "ground_truth", None),
                            "required_apis",
                            [],
                        )
                    ),
                    "retrieved_skills": retrieved_skills_prompt
                }

            # Use task-specific prompt template if available, otherwise fall back to default
            prompt_template = None
            if self.config.task_prompts and task_id in self.config.task_prompts:
                prompt_template = self.config.task_prompts[task_id]
            else:
                prompt_template = self.prompt_template

            if not prompt_template:
                raise ValueError(f"No prompt template available for task {task_id}")

            template = Template(prompt_template)
            output_str = template.render(template_params)
            
            messages = self.text_to_messages(output_str)
            prompts.append(messages)
            if self.config.reminder:
                reminder = "As a reminder\n\n"+messages[-1]['content'].split("\n\n")[-1]
                reminders.append(reminder)
        return prompts, reminders

    def truncate_input(self, input_str: str) -> str:
        # This is different from self.max_prompt_length, which count the size of tokens. Here max_prompt_length
        # count the length of prompt string, and the truncation only happens on the first prompt. Here we set
        # it to a large value and rely on appworld_generation.py to do trunction on the tokenized prompts.
        max_prompt_length = 50000
        goal_index = input_str.rfind("Task:")
        if goal_index == -1:
            raise ValueError(f"No goal found in input string:\n{input_str}")
        next_new_line_index = input_str.find("\n", goal_index) + 1
        init_prompt = input_str[:next_new_line_index]
        prompt = input_str[next_new_line_index:]
        if len(init_prompt) > max_prompt_length:
            raise ValueError("Input prompt longer than max allowed length")
        if len(prompt) > max_prompt_length - len(init_prompt):
            new_prompt = prompt[-(max_prompt_length - len(init_prompt)) :]
            cmd_index = new_prompt.find("ASSISTANT:") if "ASSISTANT:" in new_prompt else 0
            prompt = "\n[TRIMMED HISTORY]\n\n" + new_prompt[cmd_index:]
        return init_prompt + prompt

    def compute_rewards(self) -> List[int]:
        """
        Compute rewards for each task based on the task completion status.
        
        Returns:
            List of rewards for each task, where 1 indicates success and 0 indicates failure.
        """
        # Initialize default rewards to 0
        rewards = [0] * len(self.task_ids)
        for task_id in self.task_ids:
            try:
                if self.task_completion_status[task_id]:
                    world = self.get_world(task_id)
                    world.command_queue.put({"action": "evaluate"})
                    print(f"[INFO] Command sent for task {task_id}. Waiting for response..")
            except Exception as e:
                print(f"[ERROR] Failed to evaluate task {task_id}: {str(e)}")
                continue
        # Collect rewards from each world

        for i, task_id in enumerate(self.task_ids):
            try:
                world = self.get_world(task_id)
                response = world.response_queue.get()
                if response["status"] == "success":
                    rewards[i] = response.get("reward")
                else:
                    print(f"[ERROR] Failed to get reward for task {task_id}: {response.get('error', 'Unknown error')}")
            except Exception as e:
                print(f"[ERROR] Error collecting reward for task {task_id}: {str(e)}")
        return rewards

    def execute_predictions(
        self, codes: List[str], pad_token: str, active_mask: List[bool], skill_libraries, skill_counts, responses_str, subtask_iter
    ) -> Tuple[List[str], List[bool]]:
        """
        Execute generated code across active environments and return observations and completion status.
        
        This implementation sends commands to all active environments first, then collects
        all responses, allowing the environments to process code execution in parallel.
        
        Args:
            code: The code/prediction string to execute
            pad_token: Token used for padding in batch operations
            active_mask: Boolean mask indicating which environments are active
            
        Returns:
            observations: List of observation strings from executing the code
            done_flags: List of booleans indicating if tasks are complete
        """
        # Initialize results arrays for all environments
        observations = [""] * len(self.task_ids)
        done_flags = [False] * len(self.task_ids)
        rewards = [0.0] * len(self.task_ids)
        deprecated = [False] * len(self.task_ids)
        # Convert active_mask to list of indices
        active_indices = [i for i, is_active in enumerate(active_mask) if is_active]

        # Track which environments we need to collect responses from
        worlds_to_check = []

        # First, send commands to all active environments
        for world_index in range(len(active_mask)):
            if world_index not in active_indices:
                continue
            code = codes[world_index]

            uid = self.uids[world_index]
            if self.task_completion_status[uid]:
                observations[world_index] = ""
                done_flags[world_index] = True
                continue

            try:
                world = self.get_world(uid)
                world.command_queue.put({"action": "execute", "code": code})
                worlds_to_check.append((world_index, uid, None))
            except Exception as e:
                observations[world_index] = f"Error executing prediction: {str(e)}"
                done_flags[world_index] = False

        # Now collect all responses
        for world_index, uid, answer_content in worlds_to_check:
            world = self.get_world(uid)
            try:
                response = world.response_queue.get()
                if response["status"] == "success":
                    output = response["output"]
                    is_completed = response["task_completed"]
                    is_deprecated = False
                    if "No code available to execute." in output:
                        print("No Code Check")
                        print(response)
                        print(responses_str[world_index])
                        
                        reward = -1.0
                        is_deprecated = True
                        is_completed = True
                    else:
                        reward = response["reward"]
                    if is_completed:
                        self.task_completion_status[uid] = True

                    observations[world_index] = output
                    done_flags[world_index] = is_completed
                    rewards[world_index] = reward
                    deprecated[world_index] = is_deprecated

                    if "Execution failed." not in output:
                        # count the skill usage num
                        if subtask_iter == 1:
                            for name in skill_libraries[world_index].keys():
                                if name in codes[world_index] and "def "+name not in codes[world_index]:
                                    skill_counts[world_index] += 1
                        
                        # save the generated skills
                        if subtask_iter == 0:
                            try:
                                functions, names = self._extract_functions_from_code(codes[world_index])
                                for func, name in zip(functions, names):
                                    skill_libraries[world_index][name] = func
                            except:
                                print("Function Extraction Failed.")

                else:
                    print(f"[ERROR] Error in response for task {uid}: {vars(response)}",flush=True)
                    observations[world_index] = f"Error: {response.get('error', 'Unknown error')}"
                    done_flags[world_index] = False
                    deprecated[world_index] = False

            except Exception as e:
                print(f"[ERROR] Exception collecting response for task {uid}: {str(e)}", flush=True)
                observations[world_index] = f"Error collecting response: {str(e)}"
                done_flags[world_index] = False
        return observations, done_flags, rewards, skill_libraries, skill_counts, deprecated

    def _extract_functions_from_code(self, code):
        parsed = ast.parse(code)
        function_names = []
        function_bodies = []

        lines = code.splitlines()
        import_lines = []
        for node in parsed.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                import_lines.append(lines[node.lineno - 1])

        for node in parsed.body:
            if isinstance(node, ast.FunctionDef):
                function_names.append(node.name)
                start_lineno = node.lineno - 1
                end_lineno = max(
                    n.lineno for n in ast.walk(node) if hasattr(n, 'lineno')
                )
                func_code = "\n".join(import_lines + lines[start_lineno:end_lineno])
                function_bodies.append(func_code)

        return function_bodies, function_names

    def close(self):
        for uid in self.uids:
            self.command_queues[uid].put({"action": "terminate"})
        for p in self.world_processes.values():
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.manager.shutdown()
