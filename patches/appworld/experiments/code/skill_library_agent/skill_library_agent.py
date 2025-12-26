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
from nltk.util import ngrams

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

def ngram_similarity(sent1, sent2, n=2):
    words1 = sent1.lower().split()
    words2 = sent2.lower().split()

    ngrams1 = set(ngrams(words1, n))
    ngrams2 = set(ngrams(words2, n))

    intersection = ngrams1.intersection(ngrams2)
    union = ngrams1.union(ngrams2)

    if not union:
        return 0.0
    
    similarity = len(intersection) / len(union)
    return similarity

@Agent.register("skill_library_agent")
class SkillLibraryAgent(Agent):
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
        self.retrieved_skills_prompt = ""
        self.reminder = ""
        
        # load retrieval models
        if self.retrieval_method=="skill_embedding" or self.retrieval_method=="query_embedding":
            self.device = torch.device("cpu")
            if self.retrieval_method=="skill_embedding":
                self.retrieval_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True, device=self.device)
                self.skill_embeddings = None
            elif self.retrieval_method=="query_embedding":
                self.retrieval_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", trust_remote_code=True, device=self.device)
                self.query_embeddings = None
                self.query_list = []
        
        if self.retrieval_method=="ngram":
            self.query_list = []

        # load predefined skills
        if os.path.exists("./predefined_skill_library/skill_library_functions.jsonl"):
            with open("./predefined_skill_library/skill_library_functions.jsonl", 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.skill_library_functions.append(json.loads(line))
            if self.retrieval_method=="skill_embedding" and os.path.exists("./predefined_skill_library/skill_embeddings.pt"):
                self.skill_embeddings = torch.load("./predefined_skill_library/skill_embeddings.pt").to(self.device)
            if self.retrieval_method=="query_embedding" and os.path.exists("./predefined_skill_library/query_embeddings.pt") and os.path.exists("./predefined_skill_library/query_list.jsonl"):
                with open("./predefined_skill_library/query_list.jsonl", 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            self.query_list.append(json.loads(line))
                self.query_embeddings = torch.load("./predefined_skill_library/query_embeddings.pt").to(self.device)

    def initialize(self, world: AppWorld):
        super().initialize(world)
        template = Template(self.prompt_template)
        app_descriptions = json.dumps(
            [{"name": k, "description": v} for (k, v) in world.task.app_descriptions.items()],
            indent=1,
        )
        self.retrieved_skills_prompt = ""
        skill_name_list = []

        # skill embedding retrieval
        if self.retrieval_method=="skill_embedding" and self.skill_embeddings is not None:
            query_embedding = self.retrieval_model.encode(world.task.instruction)
            scores = self.retrieval_model.similarity(query_embedding, self.skill_embeddings)[0]
            if len(scores.shape) == 0:
                scores = scores.unsqueeze(0)
            top_actions = scores.argsort(descending=True)
            s = 0
            for idx in top_actions:
                if self.skill_library_functions[idx]['name'] not in skill_name_list:
                    self.retrieved_skills_prompt += self.skill_library_functions[idx]['function'] + "\n\n\n"
                    skill_name_list.append(self.skill_library_functions[idx]['name'])
                s+=1
                if s>5:
                    break
                
        # query embedding retrieval
        elif self.retrieval_method=="query_embedding" and self.query_embeddings is not None:
            query_embedding = self.retrieval_model.encode(world.task.instruction)
            scores = self.retrieval_model.similarity(query_embedding, self.query_embeddings)[0]
            top_actions = scores.argsort(descending=True)[:2]
            query_id_list = []
            for idx in top_actions:
                if scores[idx] > self.retrieval_threshold:
                    query_id_list.append(self.query_list[idx]['task_id'])
            for skill in self.skill_library_functions:
                if skill['task_id'] in query_id_list and skill['name'] not in skill_name_list:
                    self.retrieved_skills_prompt += skill['function'] + "\n\n\n"
                    skill_name_list.append(skill['name'])

        # same scenario retrieval
        elif self.retrieval_method=="default":
            for skill in self.skill_library_functions:
                group_id = world.task_id.split('_')[0] + "_1"
                if group_id in skill['task_id'] and skill['name'] not in skill_name_list:
                    self.retrieved_skills_prompt += skill['function'] + "\n\n\n"
                    skill_name_list.append(skill['name'])

            for skill in self.skill_library_functions:
                group_id = world.task_id.split('_')[0] + "_2"
                if group_id in skill['task_id'] and skill['name'] not in skill_name_list:
                    self.retrieved_skills_prompt += skill['function'] + "\n\n\n"
                    skill_name_list.append(skill['name'])
        
        # n-gram retrieval
        elif self.retrieval_method=="ngram":
            instruction_list = [query['query'] for query in self.query_list]
            task_id_list = [query['task_id'] for query in self.query_list]
            score_list = []
            for instruction in instruction_list:
                score_list.append(ngram_similarity(world.task.instruction, instruction))
            top_actions = [i for i, _ in sorted(enumerate(score_list), key=lambda x: x[1], reverse=True)[:2]]
            query_id_list = []
            for idx in top_actions:
                if score_list[idx] > self.retrieval_threshold:
                    query_id_list.append(task_id_list[idx])
            for skill in self.skill_library_functions:
                if skill['task_id'] in query_id_list and skill['name'] not in skill_name_list:
                    self.retrieved_skills_prompt += skill['function'] + "\n\n\n"
                    skill_name_list.append(skill['name'])

        retrieval_execution_output = world.execute(self.retrieved_skills_prompt),
        if retrieval_execution_output[0]!='Execution successful.':
            self.retrieved_skills_prompt = ""

        template_params = {
            "datetime": world.task.datetime,
            "input_str": world.task.instruction,
            "main_user": world.task.supervisor,
            "app_descriptions": app_descriptions,
            "relevant_apis": str(world.task.ground_truth.required_apis),
            "retrieved_skills": self.retrieved_skills_prompt
        }
        output_str = template.render(template_params)
        self.messages = self.text_to_messages(output_str)
        self.reminder = "As a reminder\n\n"+self.messages[-1]['content'].split("\n\n")[-1]
        self.code_list = []

    def next_execution_inputs_and_cost(
        self, last_execution_outputs: list[ExecutionIO]
    ) -> tuple[ExecutionIO, float]:
        cost = {"cost": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,}
        if last_execution_outputs:
            assert (
                len(last_execution_outputs) == 1
            ), "React expects exactly one last_execution_output."
            last_execution_output_content = last_execution_outputs[0].content.strip()
            if "Execution failed." in last_execution_output_content and len(self.code_list)!=0:
                del self.code_list[-1]
            if len(last_execution_output_content)>12000:
                last_execution_output_content = last_execution_output_content[:12000]
                last_execution_output_content += "\n\nOutput truncated for display."
            last_execution_output_content += "\n\n" + self.reminder
            self.logger.show_message(
                role="environment",
                message=last_execution_output_content,
                step_number=self.step_number,
            )
            self.messages.append({"role": "user", "content": last_execution_output_content})
        try:
            output = self.language_model.generate(messages=self.messages)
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


    def extract_and_save_skills(self, world):
        functions_list = []
        names_list = []
        if self.retrieval_method!="skill_embedding":
            try:
                functions, names = extract_functions_from_code(self.retrieved_skills_prompt)
            except:
                pass
            for name_id in range(len(names)):
                if names[name_id] not in names_list:
                    functions_list.append(functions[name_id])
                    names_list.append(names[name_id])
                else:
                    functions_list_id = names_list.index(names[name_id])
                    functions_list[functions_list_id] = functions[name_id]

        for code in self.code_list:
            try:
                functions, names = extract_functions_from_code(code)
            except:
                continue
            for name_id in range(len(names)):
                if names[name_id] not in names_list:
                    functions_list.append(functions[name_id])
                    names_list.append(names[name_id])
                else:
                    functions_list_id = names_list.index(names[name_id])
                    functions_list[functions_list_id] = functions[name_id]

        start_idx = len(self.skill_library_functions)
        # save skill text
        if len(functions_list)!=0:
            with open(world.base_output_directory+"/skill_library_functions.jsonl", "a", encoding="utf-8") as f:
                for i in range(len(functions_list)):
                    skill_jsonl = {"task_id":world.task_id, "name":names_list[i], "function":functions_list[i]}
                    self.skill_library_functions.append(skill_jsonl)
                    json_line = json.dumps(skill_jsonl, ensure_ascii=False)
                    f.write(json_line + "\n")

            # save skill embeddings
            if self.retrieval_method=="skill_embedding":
                skill_embeddings = self.retrieval_model.encode(functions_list)
                skill_embeddings = torch.from_numpy(skill_embeddings)
                if self.skill_embeddings is None:
                    if len(skill_embeddings.shape) == 1:
                        skill_embeddings = skill_embeddings.unsqueeze(0)
                    self.skill_embeddings=skill_embeddings
                else:
                    self.skill_embeddings = torch.cat([self.skill_embeddings, skill_embeddings], dim=0)
                torch.save(self.skill_embeddings.cpu(), world.base_output_directory+"/skill_embeddings.pt")
            
            # save query embedding
            if self.retrieval_method=="query_embedding":
                self.query_list.append({"task_id":world.task_id, "query":world.task.instruction})
                query_embedding = self.retrieval_model.encode(world.task.instruction)
                query_embedding = torch.from_numpy(query_embedding)
                query_embedding = query_embedding.unsqueeze(0)
                if self.query_embeddings is None:
                    self.query_embeddings=query_embedding
                else:
                    self.query_embeddings = torch.cat([self.query_embeddings, query_embedding], dim=0)
                torch.save(self.query_embeddings.cpu(), world.base_output_directory+"/query_embeddings.pt")

            if self.retrieval_method=="ngram":
                self.query_list.append({"task_id":world.task_id, "query":world.task.instruction})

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