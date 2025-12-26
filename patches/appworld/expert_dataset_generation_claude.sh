#!/bin/bash

for TEMP in $(seq 0.5 0.05 1.0); do
    nohup python experiments/code/skill_library_agent/run_rollout.py --experiment_name expert_data_generation_train --sampling_temperature ${TEMP} > expert_dataset_temp_${TEMP}.log 2>&1 &
done

python extract_expert_dataset.py