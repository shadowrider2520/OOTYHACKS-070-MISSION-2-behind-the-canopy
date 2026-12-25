#!/usr/bin/env bash
# End-to-end run. Usage: bash run_all.sh <labelled_image_root> [held-out species...]
#   e.g. bash run_all.sh data/swg_subset nilgiri_marten small_indian_civet
set -euo pipefail
IMAGES=${1:?usage: run_all.sh <image_root> [holdout species...]}; shift || true
WORK=${WORK:-work}

python -m ctpipe detect   --images "$IMAGES" --out "$WORK"
python -m ctpipe embed    --work "$WORK" --backbones bioclip dinov2_b --holdout "$@"
python -m ctpipe finetune --work "$WORK"
python -m ctpipe openset  --work "$WORK"
python -m ctpipe explain  --work "$WORK"
echo "Open $WORK/explain/index.html"
