#!/bin/bash
# Notebook 08b: synthetic Hernia X-rays + training experiment (~1-2 h)
# Submit from ~/xray_interp:   sbatch run_08b.slurm
# If it stops, submit it again: everything resumes where it stopped.
#SBATCH --job-name=xray-08b-hernia
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --exclude=fortran,julia

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source "$HOME/venvs/xray/bin/activate"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see the GPU on this node"; print("GPU:", torch.cuda.get_device_name(0))'

jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 08b_hernia_synthetic.ipynb
echo "Finished. Results in outputs_08b_hernia/"
