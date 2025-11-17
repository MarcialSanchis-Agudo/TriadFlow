#!/bin/bash
#SBATCH -A NAISS2025-5-144
#SBATCH -N 1
#SBATCH --gpus-per-node=A100:1
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH -J triad-train
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
module purge
module load virtualenv/20.24.6-GCCcore-13.2.0

source "$PWD/.venv_triad/bin/activate"

echo "SLURM_JOB_NUM_NODES=$SLURM_JOB_NUM_NODES"
echo "SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "-----------------"

# Full CIFAR-10
srun python -u train_ddpm.py       --save_dir runs/ddpm_full   --subset 50000 --epochs 100 --max_steps 0
srun python -u train_triad_flow.py --save_dir runs/triad_full  --subset 50000 --epochs 100 --max_steps 0
