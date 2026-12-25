#!/usr/bin/env bash
# CPU-only, no downloads: synthetic images + tiny debug CNN through all layers.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
python tests/make_synthetic.py "$T/images"
python -m ctpipe detect   --images "$T/images" --out "$T/work" --passthrough
python -m ctpipe embed    --work "$T/work" --backbones debug --holdout peafowl civet --num-workers 0
python -m ctpipe finetune --work "$T/work" --probe-epochs 2 --epochs 6 --lr 1e-3 --llrd 0.9 --batch-size 16 --num-workers 0
python -m ctpipe openset  --work "$T/work" --min-cluster-size 4 --num-workers 0
python tests/make_fake_meta.py "$T/work" "$T/meta"
python -m ctpipe plausibility --work "$T/work" --wilds-root "$T/meta" --min-timed-photos 8 --min-site-photos 5 --no-range --checks activity site burst timestamp
python -m ctpipe explain  --work "$T/work"
echo "OK -> $T/work/explain/index.html"
