#!/bin/bash
# Run on your Mac, from this folder:  bash get_cluster_results.sh
# Downloads the EXECUTED notebooks (with plots) and every outputs_* folder from the cluster,
# skipping big files that GitHub can't hold (image arrays, model weights, checkpoints).
set -e
HOST="zmekin@10.205.20.10"; JUMP="zmekin@ssh.iesci.tech"; SRC="~/xray_interp"
cd "$(dirname "$0")"
rsync -av -e "ssh -J $JUMP" "$HOST:$SRC/0[4-8]*.ipynb" notebooks/
rsync -avm -e "ssh -J $JUMP" \
  --include='outputs_0[4-8]*/' --include='outputs_0[4-8]*/**/' \
  --include='*.csv' --include='*.png' --include='*.json' --include='*.txt' \
  --exclude='*' "$HOST:$SRC/" outputs/
echo "Done. Check sizes with:  du -sh outputs/*"
