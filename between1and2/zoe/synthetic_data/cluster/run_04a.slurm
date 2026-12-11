#!/bin/bash
# Notebook 04a: GAN pilot on healthy X-rays (about 2 hours on one GPU).
# Submit from ~/xray_interp:   sbatch run_04a.slurm
# If it stops (time limit, disconnect), submit it again: finished steps are skipped.
#SBATCH --job-name=xray-gan-healthy
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export DATA_DIR="${DATA_DIR:-/home/carlapalmes/xray_data}"
source "$HOME/venvs/xray/bin/activate"
nvidia-smi
python -c 'import torch, sklearn; print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))'
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    04a_gan_pilot_healthy.ipynb
echo "Finished. Results in outputs_04a_gan_healthy/"
