#!/bin/bash
#SBATCH -A NAISS2025-5-144
#SBATCH -N 1
#SBATCH --gpus-per-node=A100fat:1
#SBATCH --ntasks-per-node=1
#SBATCH -t 08:00:00
#SBATCH -J triad-daps-sweep
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
module purge
module load virtualenv/20.24.6-GCCcore-13.2.0
source "$PWD/.venv_triad/bin/activate"

LAM_LIST=(0.1 0.3 1.0)
K_LIST=(20 40 80)
NFE_LIST=(10 20 35)
HOLE=12
BATCH=128
DDPM_STEPS=50
SMALLT=300
SEED=42

METRICS_CSV="figs/inpaint_full/metrics_sweep.csv"

for lam in "${LAM_LIST[@]}"; do
  for K in "${K_LIST[@]}"; do
    for nfe in "${NFE_LIST[@]}"; do
      OUT_DIR="figs/inpaint_full/K${K}_lam${lam}_nfe${nfe}"
      echo "=== DAPS sweep: K=${K}, lam=${lam}, nfe=${nfe} ==="

      srun python -u run_cifar_inpaint_daps.py \
        --device cuda \
        --ddpm_ckpt runs/ddpm_full/last.pt \
        --triad_ckpt runs/triad_full/last.pt \
        --K "${K}" --lam "${lam}" \
        --ddpm_steps "${DDPM_STEPS}" \
        --nfe "${nfe}" \
        --smallT "${SMALLT}" \
        --batch "${BATCH}" \
        --hole "${HOLE}" \
        --seed "${SEED}" \
        --out "${OUT_DIR}" \
        --metrics_csv "${METRICS_CSV}" \
        --append_metrics
    done
  done
done
