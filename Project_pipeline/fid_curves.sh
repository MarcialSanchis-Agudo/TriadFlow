#!/bin/bash
#SBATCH -A NAISS2025-5-144
#SBATCH -N 1
#SBATCH --gpus-per-node=A100fat:1
#SBATCH --ntasks-per-node=1
#SBATCH -t 08:00:00
#SBATCH -J triad-fid
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
module purge
module load virtualenv/20.24.6-GCCcore-13.2.0
source "$PWD/.venv_triad/bin/activate"


#srun python -u compare_fid_verbose.py \
#  --ddpm_ckpt runs/ddpm_full/last.pt \
#  --triad_ckpt runs/triad_full/last.pt \
#  --n 10000 --ddpm_steps 1000 \
#  --nfe_list 10 20 35 \
#  --csv results/results_fid_full.csv


#srun python -u make_grids_verbose.py \
#  --ddpm_ckpt runs/ddpm_full/last.pt \
# --triad_ckpt runs/triad_full/last.pt \
#  --n 256 --nfe_list 10 20 35 50 \
#  --outdir figs/full

#srun python plot_daps_sweep.py

srun python -u run_cifar_inpaint_daps.py \
  --device cuda \
  --ddpm_ckpt runs/ddpm_full/last.pt \
  --triad_ckpt runs/triad_full/last.pt \
  --K 30 --lam 1.0 \
  --smallT 200 \
  --nfe 20 \
  --batch 128 --hole 12 \
  --out figs/inpaint_debug




