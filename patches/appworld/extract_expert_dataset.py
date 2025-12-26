import json
import os
from datasets import Dataset
import re

base_directory = "experiments/outputs/expert_data_generation_train"
temperature_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

scenarios_list = [
    "82e2fac", "692c77d", "2a163ab", "6104387", "29caf6f", "afc0fce",
    "287e338", "27e1026", "22cc237", "d0b1f43", "b7a9ee9", "76f2c72",
    "34d9492", "ce359b5", "b0a8eae", "229360a", "7d7fbf6", "e3d6c94",
    "ccb4494", "60d0b5b", "771d8fc", "07b42fd", "3c13f5a", "cf6abd2",
    "302c169", "e7a10f8", "c901732", "6ea6792", "e85d92a", "aa8502b"
]

def extract_code_and_fix_content(text: str, finish_reason: str) -> tuple[str, str]:
    full_code_regex = r"```python\n(.*?)```"
    partial_code_regex = r".*```python\n(.*)"
    ignore_multiple_calls = True
    original_text = text
    output_code = ""
    match_end = 0
    # Handle multiple calls
    for re_match in re.finditer(full_code_regex, original_text, flags=re.DOTALL):
        code = re_match.group(1).strip()
        if ignore_multiple_calls:
            text = original_text[: re_match.end()]
            return code, text
        output_code += code + "\n"
        match_end = re_match.end()
    # check for partial code match at end (no terminating ```)  following the last match
    partial_match = re.match(
        partial_code_regex, original_text[match_end:], flags=re.DOTALL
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

def make_map_fn(split):

    def process_fn(example, idx):
        data = {
            "data_source": "AppWorld",
            "prompt": example['messages'][0:21],
            "ability": "AppWorld",
            "reward_model": {
                "style": "rule",
                "ground_truth": "None"
            },
            "extra_info": {
                'split': split,
                'index': idx
            }
        }
        return data

    return process_fn

train_data_list = []
for temperature in temperature_list:
    dataset_folder = base_directory+"_"+str(temperature)

    # obtain failed scenarios to skip
    skipped_scenarios_list = []
    partial_scenarios_list = []
    with open(dataset_folder+"/failed_tasks.txt", "r", encoding="utf-8") as f:
        for line in f:
            failed_scenario = line.strip().split("_")[0]
            skipped_scenarios_list.append(failed_scenario)
            if line.endswith("3\n"):
                partial_scenarios_list.append(failed_scenario)

    complete_scenarios_list = [scenario for scenario in scenarios_list if scenario not in skipped_scenarios_list]

    for scenario_id in complete_scenarios_list:
        for task_id in [scenario_id+"_1", scenario_id+"_2", scenario_id+"_3"]:
            with open(dataset_folder+"/tasks/"+task_id+"/logs/lm_calls.jsonl") as f:
                for last_line in f:
                    pass
            last_line_data = json.loads(last_line)
            messages = last_line_data["input"]["messages"]
            messages.append({'role': 'assistant', 'content': last_line_data['output']['choices'][0]['message']['content']})
            train_data_list.append({'messages': messages})

    for scenario_id in partial_scenarios_list:
        for task_id in [scenario_id+"_1", scenario_id+"_2"]:
            with open(dataset_folder+"/tasks/"+task_id+"/logs/lm_calls.jsonl") as f:
                for last_line in f:
                    pass
            last_line_data = json.loads(last_line)
            messages = last_line_data["input"]["messages"]
            messages.append({'role': 'assistant', 'content': last_line_data['output']['choices'][0]['message']['content']})
            train_data_list.append({'messages': messages})


for train_data in train_data_list:
    if train_data["messages"][-1]['role']=='assistant':
        output_code, fixed_output = extract_code_and_fix_content(train_data["messages"][-1]['content'], "stop")
        train_data["messages"][-1]['content']=fixed_output

    for message in train_data["messages"]:
        if message['role']=='user':
            if message['content'].endswith("\n"):
                message['content']=message['content'].strip()
        elif message['role']=='assistant':
            if not message['content'].endswith("\n"):
                message['content']=message['content']+"\n"

revised_data_list = []
for data in train_data_list:
    no_code_marker = False
    for message in data['messages']:
        if "No code available to execute." in message['content']:
            no_code_marker = True
            break
    if not no_code_marker:
        revised_data_list.append(data)


output_file = "../LLaMA-Factory/data/appworld_expert_dataset.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(revised_data_list, f, ensure_ascii=False, indent=2)