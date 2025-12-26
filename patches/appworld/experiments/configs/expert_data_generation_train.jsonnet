local experiment_prompts_path = std.extVar("APPWORLD_EXPERIMENT_PROMPTS_PATH");
local experiment_configs_path = std.extVar("APPWORLD_EXPERIMENT_CONFIGS_PATH");
local experiment_code_path = std.extVar("APPWORLD_EXPERIMENT_CODE_PATH");
{
    "type": "skill_library_agent",
    "config": {
        "agent": {
            "type": "skill_library_agent_rollout",
            "model_config": {
                "completion_method":"openai",
                "name": "claude-3.5-sonnet-v2",
                "max_tokens": 1500,
                "stop": ["```\n"],
                "retry_after_n_seconds": 10,
                "use_cache": false,
                "max_retries": 50,
            },
            "appworld_config": {
                "random_seed": 123,
            },
            "logger_config": {
                "color": true,
                "verbose": true,
            },
            "prompt_file_path": experiment_prompts_path + "/skill_library_agent_rollout.txt",
            "ignore_multiple_calls": true,
            "max_prompt_length": 50000,
            "max_output_length": 20000,
            "max_steps": 40,
            "max_cost_overall": 1000,
            "max_cost_per_task": 10,
            "log_lm_calls": true,
            "max_observation_length": 12000,
        },
        "dataset": "train",
    }
}