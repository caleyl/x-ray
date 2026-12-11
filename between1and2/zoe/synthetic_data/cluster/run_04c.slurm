#!/bin/bash
# Notebook 04c: FastGAN on healthy X-rays (about 5.5 hours on one GPU).
# Submit from ~/xray_interp:   sbatch run_04c.slurm
# If it stops (time limit, disconnect), submit it again: finished steps are skipped and FastGAN resumes.
#SBATCH --job-name=xray-fastgan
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
python -c 'import torch, scipy; print("torch", torch.__version__, "| scipy", scipy.__version__, "| GPU:", torch.cuda.get_device_name(0))'
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    04c_fastgan_healthy.ipynb
echo "Finished. Results in outputs_04c_fastgan_healthy/"
