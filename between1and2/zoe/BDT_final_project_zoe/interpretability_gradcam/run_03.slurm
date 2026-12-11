#!/bin/bash
# Run the Grad-CAM interpretability notebook on one GPU (about 5-10 minutes).
# Submit from this folder:  sbatch run_03.slurm
#SBATCH --job-name=xray-gradcam
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export DATA_DIR="${DATA_DIR:-hf}"   # hf = read from Hugging Face directly

nvidia-smi
source "${VENV:-$HOME/venvs/xray}/bin/activate"
python -c 'import torch; print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))'
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    03_model_interpretability_gradcam.ipynb
echo "Finished. Figures are in outputs_03_interpretability/figures/"
