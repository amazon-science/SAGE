import os
import json
import argparse

from typing import Any
from appworld.task import Task, load_task_ids
from appworld_experiments.code.skill_library_agent.agent import Agent
from appworld.common.utils import ensure_package_installed, jsonnet_load
from appworld import update_root
from appworld.common.path_store import path_store
from appworld.common.utils import override_dict, rprint
from rich.tree import Tree
from rich.console import Console
from collections import defaultdict
from io import StringIO


def verify_data_exists() -> None:
    if not os.path.exists(path_store.data):
        raise Exception(
            "Did not find any ./data in the AppWorld's root directory "
            f"which is set to '{path_store.root}'. Make sure you have "
            "downloaded it (e.g., by 'appworld download data') and/or "
            "set the AppWorld root directory appropriately. See the README "
            "for more information."
        )


def verify_fully_installed() -> None:
    import appworld

    try:
        _ = appworld.apps.api_docs
    except (AttributeError, ModuleNotFoundError) as exception:
        raise Exception(
            "The appworld package is not fully installed; Run 'appworld install' or "
            "'python -m appworld.cli install' to complete installation."
        ) from exception


def run_rollout(
    experiment_name: str,
    runner_config: dict[str, Any],
    sampling_temperature: float,
    scenario_ids: list | None = None,
) -> None:
    agent_config = runner_config.pop("agent")
    dataset_name = runner_config.pop("dataset")
    if runner_config:
        raise Exception(f"Unexpected keys in the runner config: {runner_config}")
    task_ids = load_task_ids(dataset_name)
    # Done to assure all the tasks can be loaded fine without running any of them.
    all_scenario_ids = []
    for task_id in task_ids:
        task = Task.load(task_id=task_id)
        scenario_id = task_id.split('_')[0]
        if scenario_id not in all_scenario_ids:
            all_scenario_ids.append(scenario_id)

    if scenario_ids is None:
        scenario_ids = all_scenario_ids

    agent = Agent.from_dict(agent_config)
    agent.rollout_scenarios(
        scenario_ids=scenario_ids,
        sampling_temperature=sampling_temperature,
        experiment_name=experiment_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an AppWorld experiment.")
    parser.add_argument(
        "--experiment_name",
        type=str,
        help=(
            "Name of the experiment to run. E.g., {experiment_name} corresponds "
            "to the config in ./configs/{experiment_name}.jsonnet "
            "relative to where appworld-experiments is installed. "
            "Set to 'options' to see all experiment name options."
        )
    )
    parser.add_argument(
        "--scenario_ids",
        type=str,
        nargs='+',
        default=None,
        help="If passed, the agent will run only on these scenarios (as a list)."
    )
    parser.add_argument(
        "--sampling_temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for rollout."
    )
    parser.add_argument(
        "--override",
        type=str,
        default=None,
        help=(
            "JSON string, if passed, the experiment config will be deeply "
            'overridden with values from this JSON. E.g., \'{"config": {"dataset": "dev"}}\'.'
        )
    )
    args = parser.parse_args()

    update_root(".")
    ensure_package_installed("appworld_experiments")
    verify_data_exists()
    verify_fully_installed()

    experiment_file_path = os.path.join(path_store.experiment_configs, args.experiment_name + ".jsonnet")
    if not os.path.exists(experiment_file_path):
        raise Exception(f"The experiment config file {experiment_file_path} does not exist.")
    experiment_config = jsonnet_load(
        experiment_file_path,
        APPWORLD_EXPERIMENT_PROMPTS_PATH=path_store.experiment_prompts,
        APPWORLD_EXPERIMENT_CONFIGS_PATH=path_store.experiment_configs,
        APPWORLD_EXPERIMENT_CODE_PATH=path_store.experiment_code,
    )
    override = args.override or "{}"
    try:
        override_config: dict = json.loads(override)
    except json.JSONDecodeError as exception:
        raise Exception("'override' argument is not a valid JSON!") from exception
    override_dict(experiment_config, override_config)
    runner_type = experiment_config.pop("type")
    runner_config = experiment_config.pop("config")
    if experiment_config:
        raise Exception(f"Unexpected keys in the experiment config: {experiment_config}")
    run_rollout(
        experiment_name=args.experiment_name,
        runner_config=runner_config,
        sampling_temperature=args.sampling_temperature,
        scenario_ids=args.scenario_ids,
    )