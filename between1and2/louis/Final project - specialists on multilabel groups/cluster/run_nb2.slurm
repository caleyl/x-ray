#!/bin/bash
# Execute Notebook 2 on one GPU. Re-submitting the job resumes: finished parquet shards are skipped.
#SBATCH --job-name=xray-nb2
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"                       # submit from the project folder
mkdir -p logs

DATA_DIR="${DATA_DIR:-$HOME/xray_data}"
export NIH_PARQUET_DIR="$DATA_DIR/nih"
export CHEXPERT_PARQUET_DIR="$DATA_DIR/chexpert"
export NB2_TEST_MODE="${NB2_TEST_MODE:-0}"   # NB2_TEST_MODE=1 sbatch ... for a 5-minute pipeline check
export NB2_EVAL_SPLIT="${NB2_EVAL_SPLIT:-validation}"

nvidia-smi
# Pick the first Python environment whose PyTorch can use this GPU (stop early otherwise: a CPU run would take hours).
CHECK='import torch; print("torch", torch.__version__, "| CUDA", torch.version.cuda); torch.cuda.init(); print("GPU:", torch.cuda.get_device_name(0))'
CHOSEN=""
for V in ${VENV:-} "$HOME/venvs/xray128" "$HOME/venvs/xray"; do
    [ -x "$V/bin/python" ] || continue
    echo "== Testing $V"
    if "$V/bin/python" -c "$CHECK"; then CHOSEN="$V"; break; fi
done
[ -n "$CHOSEN" ] || { echo "ERROR: no environment can use the GPU"; exit 1; }
echo "== Using $CHOSEN"
source "$CHOSEN/bin/activate"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    02_single_specialists_on_multilabel_groups.ipynb
echo "Finished. Results are in outputs/nb2/"
