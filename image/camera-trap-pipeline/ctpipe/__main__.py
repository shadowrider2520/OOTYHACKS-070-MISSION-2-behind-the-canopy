"""python -m ctpipe <stage> [options]

Stages (run in order, each reads the previous stage's output from --work):
  prepare    Layer 0  iWildCam (WILDS) -> species folders + holdout  -> data/iwildcam/
  detect     Layer 1  MegaDetector -> animal crops            -> work/crops.csv
  embed      Layer 2  BioCLIP vs DINOv2, pick winner          -> work/winner.json
  finetune   Layer 3  fine-tune winner + classifier head      -> work/model/
  openset    Layer 4  MSP known/unknown + HDBSCAN discovery   -> work/openset/
  plausibility Layer 4b ecological checks (time, site, burst) -> work/plausibility/
  explain    Layer 5  Grad-CAM, neighbours, rationale         -> work/explain/index.html
  taxonomy   helper   preview BioCLIP prompts / fill CSV from GBIF (free)
"""
import argparse
import sys

from . import prepare_iwildcam, layer1_detect, layer2_embed, layer3_finetune, layer4_openset, layer4b_plausibility, layer5_explain, taxonomy

STAGES = {
    "prepare": prepare_iwildcam,
    "detect": layer1_detect,
    "embed": layer2_embed,
    "finetune": layer3_finetune,
    "openset": layer4_openset,
    "plausibility": layer4b_plausibility,
    "explain": layer5_explain,
    "taxonomy": taxonomy,
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ctpipe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name, mod in STAGES.items():
        p = sub.add_parser(name, help=(mod.__doc__ or "").strip().splitlines()[0])
        mod.add_args(p)
    args = ap.parse_args(argv)
    mod = STAGES[args.stage]
    (mod.main if args.stage == "taxonomy" else mod.run)(args)


if __name__ == "__main__":
    sys.exit(main())
