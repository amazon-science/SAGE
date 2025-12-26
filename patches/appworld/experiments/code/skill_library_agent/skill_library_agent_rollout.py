import copy
import json
import os
import re
import torch
import ast
from typing import Any

from jinja2 import Template

from appworld import AppWorld
from appworld.common.utils import read_file
from appworld_experiments.code.skill_library_agent.agent import Agent, ExecutionIO
from sentence_transformers import SentenceTransformer

def extract_functions_from_code(code):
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

def split_functions(functions_text):
    tree = ast.parse(functions_text)
    function_list = []
    lines = functions_text.splitlines()
    
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            start = node.lineno - 1
            end = node.end_lineno
            func_code = '\n'.join(lines[start:end])
            function_list.append(func_code)
    
    return function_list

@Agent.register("skill_library_agent_rollout")
class SkillLibraryAgent_Rollout(Agent):
    def __init__(
        self,
        prompt_file_path: str | None = None,
        ignore_multiple_calls: bool = True,
        max_prompt_length: int = 50000,
        max_output_length: int = 20000,
        max_observation_length: int = 12000,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.prompt_template = read_file(prompt_file_path.replace("/", os.sep)).lstrip()
        self.max_prompt_length = max_prompt_length
        self.max_output_length = max_output_length
        self.max_observation_length = max_observation_length
        self.ignore_multiple_calls = ignore_multiple_calls
        self.partial_code_regex = r".*```python\n(.*)"
        self.full_code_regex = r"```python\n(.*?)```"
        self.skill_library_functions = []
        self.saved_skills = []
        self.retrieved_skills_prompt = ""

    def initialize(self, world: AppWorld):
        super().initialize(world)
        template = Template(self.prompt_template)
        app_descriptions = json.dumps(
            [{"name": k, "description": v} for (k, v) in world.task.app_descriptions.items()],
            indent=1,
        )
        self.retrieved_skills_prompt = ""

        # same scenario retrieval
        for skill in self.skill_library_functions:
            self.retrieved_skills_prompt += skill['function'] + "\n\n\n"
        retrieval_execution_output = world.execute(self.retrieved_skills_prompt),
        if retrieval_execution_output[0]!='Execution successful.':
            self.retrieved_skills_prompt = ""

        template_params = {
            "input_str": world.task.instruction,
            "main_user": world.task.supervisor,
            "app_descriptions": app_descriptions,
            "relevant_apis": str(world.task.ground_truth.required_apis),
            "retrieved_skills": self.retrieved_skills_prompt
        }
        output_str = template.render(template_params)
        self.messages = self.text_to_messages(output_str)
        self.code_list = []

    def next_execution_inputs_and_cost(
        self, last_execution_outputs: list[ExecutionIO], sampling_temperature:float
    ) -> tuple[ExecutionIO, float]:
        cost = {"cost": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,}
        if last_execution_outputs:
            assert (
                len(last_execution_outputs) == 1
            ), "React expects exactly one last_execution_output."
            last_execution_output_content = last_execution_outputs[0].content.strip()
            last_execution_output_content = last_execution_output_content[:self.max_observation_length]
            self.logger.show_message(
                role="environment",
                message=last_execution_output_content,
                step_number=self.step_number,
            )
            self.messages.append({"role": "user", "content": last_execution_output_content})
        try:
            output = self.language_model.generate(messages=self.messages, temperature=sampling_temperature)
            code, fixed_output_content = self.extract_code_and_fix_content(output["content"], output['finish_reason'])
            self.code_list.append(code)
            self.messages.append({"role": "assistant", "content": fixed_output_content})
            cost = {"cost": output['cost'], "prompt_tokens": output['usage']['prompt_tokens'], "completion_tokens": output['usage']['completion_tokens'], "total_tokens": output['usage']['total_tokens'],}
        except:
            fixed_output_content = "```python\napis.supervisor.complete_task()\n```\n"
            code  = "apis.supervisor.complete_task()"

        self.logger.show_message(
            role="agent", message=fixed_output_content.strip(), step_number=self.step_number
        )
        return [ExecutionIO(content=code)], cost


    def extract_skills_rollout(self, task_id):
        functions_list = []
        names_list = []
        start_idx = len(self.skill_library_functions)
        for code in self.code_list:
            try:
                functions, names = extract_functions_from_code(code)
            except:
                continue
            for name_id in range(len(names)):
                if names[name_id] not in names_list:
                    functions_list.append({"idx":start_idx, "task_id":task_id, "function":functions[name_id], "name":names[name_id]})
                    start_idx += 1
                    names_list.append(names[name_id])
                else:
                    functions_list_id = names_list.index(names[name_id])
                    functions_list[functions_list_id]["function"] = functions[name_id]

        return functions_list


    def save_skills_rollout(self, world):
        with open(world.output_misc_directory+"/skill_library_functions.jsonl", "w", encoding="utf-8") as f:
            for skill in self.skill_library_functions:
                json_line = json.dumps(skill, ensure_ascii=False)
                f.write(json_line + "\n")


    def text_to_messages(self, input_str: str) -> list[dict]:
        messages_json = []
        last_start = 0
        for m in re.finditer("(USER|ASSISTANT|SYSTEM):\n", input_str, flags=re.IGNORECASE):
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

    def extract_code_and_fix_content(self, text: str, finish_reason: str) -> tuple[str, str]:
        original_text = text
        output_code = ""
        match_end = 0
        # Handle multiple calls
        for re_match in re.finditer(self.full_code_regex, original_text, flags=re.DOTALL):
            code = re_match.group(1).strip()
            if self.ignore_multiple_calls:
                text = original_text[: re_match.end()]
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
            if finish_reason=='stop':
                text = text + "```\n"
        if len(output_code) == 0:
            return "", text
        else:
            return output_code, text