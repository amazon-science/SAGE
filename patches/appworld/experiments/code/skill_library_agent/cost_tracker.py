from appworld.common.utils import write_file
import json


class CostTracker:
    def __init__(self, overall_limit: float, per_task_limit: float):
        self.overall_limit = overall_limit
        self.per_task_limit = per_task_limit
        self.overall_cost = 0
        self.overall_input_tokens = 0
        self.overall_output_tokens = 0
        self.overall_steps = 0
        self.overall_skill_library_input_tokens = 0
        self.overall_skill_library_output_tokens = 0
        self.task_costs = {}
        self.task_input_tokens = {}
        self.task_output_tokens = {}
        self.task_steps = {}
        self.task_trajectory_tokens = {}
        self.task_skill_library_input_tokens = {}
        self.task_skill_library_output_tokens = {}
        self.task_skill_library_trajectory_tokens = {}

    @property
    def cost_per_task(self) -> float:
        return round(self.overall_cost / len(self.task_costs), 2) if self.task_costs else 0

    def reset(self, task_id: str):
        self.task_costs[task_id] = 0
        self.task_input_tokens[task_id] = 0
        self.task_output_tokens[task_id] = 0
        self.task_steps[task_id] = 0
        self.task_skill_library_input_tokens[task_id] = 0
        self.task_skill_library_output_tokens[task_id] = 0
        self.task_trajectory_tokens[task_id] = 0
        self.task_skill_library_trajectory_tokens[task_id] = 0

    def add(self, task_id: str, cost: float):
        self.task_costs[task_id] += cost['cost']
        self.task_input_tokens[task_id] += cost['prompt_tokens']
        self.task_output_tokens[task_id] += cost['completion_tokens']
        self.task_steps[task_id] += 1

        self.overall_cost += cost['cost']
        self.overall_input_tokens += cost['prompt_tokens']
        self.overall_output_tokens += cost['completion_tokens']
        self.overall_steps += 1 

    def add_skill_library(self, task_id: str, cost: float):
        self.task_costs[task_id] += cost['cost']
        self.task_skill_library_input_tokens[task_id] += cost['prompt_tokens']
        self.task_skill_library_output_tokens[task_id] += cost['completion_tokens']

        self.overall_cost += cost['cost']
        self.overall_skill_library_input_tokens += cost['prompt_tokens']
        self.overall_skill_library_output_tokens += cost['completion_tokens']

        self.task_skill_library_trajectory_tokens[task_id] = cost['total_tokens']
        

    def add_trajectory_tokens(self, task_id: str, cost: float):
        self.task_trajectory_tokens[task_id] = cost['total_tokens']


    def exceeded(self):
        return self.overall_cost >= self.overall_limit

    def save(self, file_path: str, task_id: str | None = None):
        cost = {
            "task_costs": self.task_costs[task_id],
            "task_input_tokens": self.task_input_tokens[task_id],
            "task_output_tokens": self.task_output_tokens[task_id],
            "task_steps": self.task_steps[task_id],
            "task_trajectory_tokens": self.task_trajectory_tokens[task_id],
            "task_skill_library_input_tokens": self.task_skill_library_input_tokens[task_id],
            "task_skill_library_output_tokens": self.task_skill_library_output_tokens[task_id],
            "task_skill_library_trajectory_tokens": self.task_skill_library_trajectory_tokens[task_id],
            "overall_cost": self.overall_cost,
            "overall_input_tokens": self.overall_input_tokens,
            "overall_output_tokens": self.overall_output_tokens,
            "overall_steps": self.overall_steps,
            "overall_skill_library_input_tokens": self.overall_skill_library_input_tokens,
            "overall_skill_library_output_tokens": self.overall_skill_library_output_tokens,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(cost, f, ensure_ascii=False, indent=2)
