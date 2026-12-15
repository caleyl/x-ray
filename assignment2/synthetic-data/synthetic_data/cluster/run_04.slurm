#!/bin/bash
# Notebook 04: learning curve + synthetic data (about 3-4 hours on one GPU).
# Submit from ~/xray_interp:   sbatch run_04.slurm
# If it stops (time limit, disconnect), submit it again: finished steps are skipped.
#SBATCH --job-name=xray-synth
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
    04_learning_curve_and_synthetic_data.ipynb
echo "Finished. Results in outputs_04_learning_curve_synthetic/"
