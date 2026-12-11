#!/bin/bash
# Notebook 06, SMOKE TEST: 4,000 training steps (~40 min) to check that the GAN learns X-rays.
# Submit from ~/xray_interp:   sbatch run_06_smoke.slurm
# If it stops, submit it again: training resumes from the last checkpoint and finished steps are skipped.
#SBATCH --job-name=xray-kpigan-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=1:30:00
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
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 06_kpi_guided_gan.ipynb
echo "Smoke test finished: check outputs_06b_kpi_gan/smoke_check.csv and kpigan/samples_step*.png"
