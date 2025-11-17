#!/bin/bash
#SBATCH -A NAISS2025-5-144
#SBATCH -N 1
#SBATCH --gpus-per-node=A40:2
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:20:00
#SBATCH -J setup-triad
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module purge
module load virtualenv/20.24.6-GCCcore-13.2.0

# path for this project env (change if you want)
ENV_DIR="$PWD/.venv_triad"
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"

python -m pip install --upgrade pip

# Install PyTorch with bundled CUDA 12.1
pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.* torchvision==0.18.*

# Project deps
pip install numpy scipy tqdm pillow scikit-image lpips

echo "Env ready at $ENV_DIR"
python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'is_available', torch.cuda.is_available())"
