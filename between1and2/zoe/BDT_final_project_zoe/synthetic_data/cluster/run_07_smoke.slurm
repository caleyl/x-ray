#!/bin/bash
# Notebook 07, SMOKE TEST (~1 h): encodes the NIH X-rays, short LoRA run, guidance sweep, smoke_check.csv
# Submit from ~/xray_interp:   sbatch run_07_smoke.slurm
# If it stops, submit it again: everything resumes where it stopped.
#SBATCH --job-name=xray-diff-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --exclude=fortran

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source "$HOME/venvs/xray/bin/activate"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see the GPU on this node"; print("GPU:", torch.cuda.get_device_name(0))'
export PHASE=smoke
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_diffusion_kpi.ipynb
echo "Smoke test finished: check outputs_07_diffusion/smoke_check.csv and the figures"
