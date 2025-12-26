import os
from dataclasses import dataclass, field
from typing import Any
from datetime import datetime, timedelta

from appworld import AppWorld
from appworld.evaluator import evaluate_task
from appworld.common.constants import DEFAULT_EXPERIMENT_NAME
from appworld.common.random import set_random_seed
from appworld.common.utils import FromDict, chunk_and_return
from appworld_experiments.code.skill_library_agent.cost_tracker import CostTracker
from appworld_experiments.code.skill_library_agent.lite_llm_generator import LiteLLMGenerator
from appworld_experiments.code.skill_library_agent.logger import Logger


@dataclass
class ExecutionIO:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Agent(FromDict):
    def __init__(
        self,
        model_config: dict,
        appworld_config: dict | None = None,
        logger_config: dict | None = None,
        max_steps: int = 40,
        max_cost_overall: float = 3000,
        max_cost_per_task: float = 10,
        log_lm_calls: bool = False,
        use_skill_library: bool = False,
        use_label: bool = False,
        retrieval_method: str = "default",
        retrieval_threshold: float = 0.6,
    ):
        self.language_model = LiteLLMGenerator(**model_config)
        self.messages: list[dict] = []
        self.max_steps = max_steps
        self.step_number = 0
        self.model_config = model_config
        self.appworld_config = appworld_config or {}
        self.random_seed = self.appworld_config.get("random_seed", None)
        self.cost_tracker = CostTracker(
            overall_limit=max_cost_overall, per_task_limit=max_cost_per_task
        )
        self.log_lm_calls = log_lm_calls
        logger_config = logger_config or {}
        logger_config["cost_tracker"] = self.cost_tracker
        self.logger = Logger(**logger_config)
        self.use_skill_library = use_skill_library
        self.use_label = use_label
        self.retrieval_method = retrieval_method
        self.retrieval_threshold = retrieval_threshold

    def initialize(self, world: AppWorld):
        self.world = world
        if self.log_lm_calls:
            self.language_model.log_calls_to(world=world)
        self.cost_tracker.reset(world.task_id)
        self.step_number = 0
        self.messages = []
        self.logger.start_task(world)
        set_random_seed(self.random_seed)

    def next_execution_inputs_and_cost(
        self, last_execution_outputs: list[ExecutionIO]
    ) -> tuple[ExecutionIO, float]:
        raise NotImplementedError

    def solve_task(self, last_task_success, task_id: str, experiment_name: str | None = None):
        experiment_name = experiment_name or DEFAULT_EXPERIMENT_NAME
        self.cost_tracker.reset(task_id)

        with AppWorld(
            task_id=task_id, experiment_name=experiment_name, **self.appworld_config
        ) as world:
            # perform the task
            execution_outputs: list[ExecutionIO] = []
            self.initialize(world)
            for _ in range(self.max_steps):
                self.step_number += 1
                execution_inputs, cost = self.next_execution_inputs_and_cost(execution_outputs)
                execution_outputs = [
                    ExecutionIO(
                        content=world.execute(execution_input.content),
                        metadata=execution_input.metadata,
                    )
                    for execution_input in execution_inputs
                ]
                self.cost_tracker.add(task_id, cost)
                if world.task_completed() or self.cost_tracker.exceeded():
                    break
            evaluate_result = world.evaluate()
            evaluate_result_dict = evaluate_result.to_dict()
            reward = (len(evaluate_result_dict["passes"]) * 1.0 ) / evaluate_result_dict["num_tests"]
            task_success = reward==1.0

        self.cost_tracker.add_trajectory_tokens(task_id, cost)
        self.log_cost(task_id)

        if self.use_skill_library:
            if self.use_label:
                if last_task_success:
                    self.extract_and_save_skills(world)
            else:
                self.extract_and_save_skills(world)

        self.logger.complete_task()
        return task_success

    def solve_tasks(
        self,
        task_ids: list[str],
        experiment_name: str | None = None,
        num_processes: int = 1,
        process_index: int = 0,
    ):
        num_tasks = len(task_ids)
        num_processes = min(num_processes, num_tasks)
        task_ids = chunk_and_return(task_ids, num_chunks=num_processes, chunk_index=process_index)
        self.logger.initialize(
            experiment_name=experiment_name,
            num_tasks=num_tasks,
            num_processes=num_processes,
            process_index=process_index,
        )
        last_task_success = False
        for task_id in task_ids:
            last_task_success = self.solve_task(last_task_success, task_id, experiment_name)

    def log_cost(self, task_id) -> None:
        self.cost_tracker.save(os.path.join(self.world.output_misc_directory, "cost.json"), task_id)

    def rollout_scenarios(
        self,
        scenario_ids: list[str],
        sampling_temperature: float,
        experiment_name: str | None = None,
    ):
        self.logger.initialize(
            experiment_name=experiment_name,
            num_tasks=len(scenario_ids),
            num_processes=1,
            process_index=0,
        )
        for scenario_id in scenario_ids:
            experiment_name_delta = experiment_name+"_"+str(sampling_temperature)
            self.skill_library_functions = []
            for task_id in [scenario_id+"_1", scenario_id+"_2", scenario_id+"_3"]:
                retry_num = 0
                success_rollout = False
                while not success_rollout and retry_num < 20:
                    retry_num+=1
                    self.cost_tracker.reset(task_id)
                    with AppWorld(
                        task_id=task_id, experiment_name=experiment_name_delta, **self.appworld_config
                    ) as world:
                        base_output_directory = world.base_output_directory
                        # generate skill
                        if "_1" not in task_id:
                            self.save_skills_rollout(world)

                        # perform the task
                        execution_outputs: list[ExecutionIO] = []
                        self.initialize(world)

                        for _ in range(self.max_steps):
                            self.step_number += 1
                            execution_inputs, cost = self.next_execution_inputs_and_cost(execution_outputs, sampling_temperature)
                            execution_outputs = [
                                ExecutionIO(
                                    content=world.execute(execution_input.content),
                                    metadata=execution_input.metadata,
                                )
                                for execution_input in execution_inputs
                            ]
                            self.cost_tracker.add(task_id, cost)
                            if world.task_completed() or self.cost_tracker.exceeded():
                                break

                        if execution_outputs:
                            assert (
                                len(execution_outputs) == 1
                            ), "React expects exactly one last_execution_output."
                            last_execution_output_content = execution_outputs[0].content.strip()
                            last_execution_output_content = last_execution_output_content[:self.max_observation_length]
                            self.logger.show_message(
                                role="environment",
                                message=last_execution_output_content,
                                step_number=self.step_number,
                            )

                    self.cost_tracker.add_trajectory_tokens(task_id, cost)
                    self.log_cost(task_id)
                    test_tracker = evaluate_task(task_id,experiment_name_delta,True,False)

                    with AppWorld(task_id=task_id, experiment_name=experiment_name_delta+"_verify", **self.appworld_config) as world_verify:
                        if not test_tracker.success:
                            continue
                        else:
                            skill_library_functions = self.extract_skills_rollout(task_id)
                            if len(skill_library_functions)==0 and "_1" in task_id:
                                continue
                            else:
                                retrieved_skills_prompt = ""
                                for skill in skill_library_functions:
                                    retrieved_skills_prompt += skill['function'] + "\n\n\n"
                                retrieval_execution_output = world_verify.execute(retrieved_skills_prompt)
                                if "Execution failed." in retrieval_execution_output:
                                    continue
                    success_rollout=True

                    merged = {}
                    for record in self.skill_library_functions + skill_library_functions:
                        id_tuple = tuple(record['name'])
                        merged[id_tuple] = record
                    self.skill_library_functions = list(merged.values())

                    self.logger.complete_task()
                
                if not success_rollout:
                    with open(base_output_directory+"/failed_tasks.txt", "a", encoding="utf-8") as f:
                        f.write(task_id+"\n")
                    break