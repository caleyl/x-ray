#!/bin/bash
# Notebook 06, FULL run: continues the KPI-guided GAN from the smoke test, trains the ablation, evaluates (~8-9 h).
# Submit from ~/xray_interp:   sbatch run_06.slurm
# If it stops, submit it again: training resumes from the last checkpoint and finished steps are skipped.
#SBATCH --job-name=xray-kpigan
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=10:00:00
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
export PHASE=full
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 06_kpi_guided_gan.ipynb
echo "Finished. Results in outputs_06b_kpi_gan/"
