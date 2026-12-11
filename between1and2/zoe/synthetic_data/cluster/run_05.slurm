#!/bin/bash
# Notebook 05: healthy KPI baseline (about 30-60 min on one GPU).
# Submit from ~/xray_interp:   sbatch run_05.slurm
# If it stops, submit it again: finished chunks are skipped.
#SBATCH --job-name=xray-kpis
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --exclude=fortran

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export DATA_DIR="${DATA_DIR:-/home/carlapalmes/xray_data}"
source "$HOME/venvs/xray/bin/activate"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see the GPU on this node"; print("GPU:", torch.cuda.get_device_name(0))'
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_healthy_kpi_baseline.ipynb
echo "Finished. Results in outputs_05_healthy_kpis/"
