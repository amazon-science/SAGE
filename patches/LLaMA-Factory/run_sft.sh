#!/bin/bash 

#SBATCH --job-name=sft
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --output=training_log/%j.out
#SBATCH --time=UNLIMITED 
#SBATCH --gres=gpu:h100:8
#SBATCH --exclusive

nodes=($(scontrol show hostname $SLURM_NODELIST))
echo "Allocated nodes: ${nodes[@]}"
echo "Total nodes: ${#nodes[@]}"

if [ ${#nodes[@]} -ne 4 ]; then
    echo "ERROR: Expected 4 nodes, got ${#nodes[@]}"
    exit 1
fi

cd SAGE/LLaMA-Factory
source llama-factory/bin/activate

MASTER_ADDR=${nodes[0]}
export MASTER_ADDR
export MASTER_PORT=2048
export PYTHONNOUSERSITE=1
export WANDB_API_KEY='YOUR_WANDB_KEY'

echo "Master address: $MASTER_ADDR"

srun --ntasks=4 --ntasks-per-node=1 bash -c '
    NODE_RANK=$SLURM_NODEID
    echo "Starting training on node $SLURM_NODEID ($(hostname))"

    accelerate launch \
        --config_file examples/accelerate/fsdp_config_multi_node_offload.yaml \
        --machine_rank $NODE_RANK \
        --main_process_ip $MASTER_ADDR \
        --main_process_port $MASTER_PORT \
        --num_machines 4 \
        --num_processes 32 \
        src/train.py examples/train_full/qwen2_5_32B_appworld.yaml \
        > run_sft_${NODE_RANK}.log 2>&1