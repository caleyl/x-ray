#!/bin/bash
# BACKUP: execute Notebook 2 on CPU only (no GPU queue). Slower than the GPU job, but the cpu partition is usually free.
# It writes to outputs/nb2_cpu/ and to a separate notebook copy, so it can run at the same time as the GPU job.
# Re-submitting the job resumes: finished parquet shards are skipped.
#SBATCH --job-name=xray-nb2-cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --partition=cpu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"                       # submit from the project folder
mkdir -p logs

source "${VENV:-$HOME/venvs/xray128}/bin/activate"
DATA_DIR="${DATA_DIR:-$HOME/xray_data}"
export NIH_PARQUET_DIR="$DATA_DIR/nih"
export CHEXPERT_PARQUET_DIR="$DATA_DIR/chexpert"
export NB2_EVAL_SPLIT="${NB2_EVAL_SPLIT:-validation}"
export NB2_OUT_DIR="${NB2_OUT_DIR:-outputs/nb2_cpu}"
export NB2_CONFIG="${NB2_CONFIG:-outputs/nb2_cpu_config.json}"
NB_OUT="${NB_OUT:-02_single_specialists_on_multilabel_groups_CPU_RUN.ipynb}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # PyTorch uses exactly the cores Slurm gave us
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python -c "import torch; print('torch', torch.__version__, '| CPU threads', torch.get_num_threads())"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output "$NB_OUT" \
    02_single_specialists_on_multilabel_groups.ipynb
echo "Finished. Results are in $NB2_OUT_DIR/ (notebook: $NB_OUT)"
