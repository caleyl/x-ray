#!/bin/bash
# Download the two Hugging Face datasets as parquet files (about 45 GB NIH + 11 GB CheXpert).
# Run once. No GPU needed. Public datasets: no Hugging Face account or token needed.
#SBATCH --job-name=xray-download
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=cpu

set -euo pipefail
DATA_DIR="${DATA_DIR:-$HOME/xray_data}"      # <-- change if your home quota is too small for 56 GB
mkdir -p "$DATA_DIR" logs

source "${VENV:-$HOME/venvs/xray}/bin/activate"

# `hf` is the CLI of huggingface_hub >= 0.34; older versions use `huggingface-cli download`.
hf download BahaaEldin0/NIH-Chest-Xray-14 --repo-type dataset --local-dir "$DATA_DIR/nih"
hf download danjacobellis/chexpert        --repo-type dataset --local-dir "$DATA_DIR/chexpert"

du -sh "$DATA_DIR"/*
echo "Done. Parquet shards are in $DATA_DIR/nih/data and $DATA_DIR/chexpert/data"
