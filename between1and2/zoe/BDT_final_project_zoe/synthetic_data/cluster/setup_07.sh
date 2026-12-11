#!/bin/bash
# Run ONCE on rust (login node) before notebook 07:   bash setup_07.sh
# 1) installs the diffusion libraries in your venv   2) downloads the pretrained model (~5 GB) to ~/hf_models
set -euo pipefail
source "$HOME/venvs/xray/bin/activate"
pip install -q "diffusers>=0.35" transformers accelerate peft safetensors huggingface_hub
python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("mahmoudibra98/compdiff-chest-xray", local_dir=os.path.expanduser("~/hf_models/compdiff-chest-xray"))
print("Model downloaded to", p)
PY
ls -lh ~/hf_models/compdiff-chest-xray
echo "Setup OK. Now:  sbatch run_07_smoke.slurm"
