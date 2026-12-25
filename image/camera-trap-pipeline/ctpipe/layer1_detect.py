"""Layer 1: MegaDetector -> animal bounding boxes -> square-padded crops.

MegaDetector only answers "is there an animal / person / vehicle and where".
We keep `animal` boxes above a confidence threshold, crop them (with context
padding) and write a manifest that every later layer reads.

Backends (--backend):
  ultralytics      MegaDetector v6 weights run directly with `ultralytics` on GPU,
                   batched. Lightest install; the default (and the one for Kaggle).
  pytorchwildlife  Same weights through Microsoft's Pytorch-Wildlife package.
  json             Read boxes from an existing MegaDetector batch-output JSON
                   (e.g. the iWildCam 2020 competition's megadetector results).
  passthrough      Whole image = one crop (pre-cropped data such as ATRW).

Output (in --out):
    crops/<label or _unlabelled>/<image-stem>_<k>.jpg
    crops.csv        path, source_image, label, group, det_conf, x1, y1, x2, y2 (normalised)
    detections.json  raw per-image results (also counts empty frames)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import get_device, load_json, load_rgb, read_images_with_labels, save_json

ANIMAL, PERSON, VEHICLE = 0, 1, 2

MDV6_URLS = {
    "MDV6-yolov9-c": "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1",
    "MDV6-yolov9-e": "https://zenodo.org/records/15398270/files/MDV6-yolov9-e-1280.pt?download=1",
    "MDV6-yolov10-c": "https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1",
    "MDV6-yolov10-e": "https://zenodo.org/records/15398270/files/MDV6-yolov10-e-1280.pt?download=1",
    "MDV6-rtdetr-c": "https://zenodo.org/records/15398270/files/MDV6-rtdetr-c.pt?download=1",
}


class UltralyticsMD:
    """MegaDetector v6 checkpoints are ultralytics checkpoints, so `ultralytics`
    alone can run them (no gradio / lightning / yolov5 dependency pile)."""

    def __init__(self, version="MDV6-yolov10-e", device="auto", imgsz=1280, weights=None):
        import torch

        if weights is None:
            ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            weights = ckpt_dir / f"{version}.pt"
            if not weights.exists():
                print(f"[layer1] downloading {version} weights from Zenodo")
                torch.hub.download_url_to_file(MDV6_URLS[version], str(weights))
        if "rtdetr" in version:
            from ultralytics import RTDETR as Model
        else:
            from ultralytics import YOLO as Model
        self.model = Model(str(weights))
        try:  # ultralytics warns "'half' is deprecated" on every batch; keep the log readable
            import logging
            from ultralytics.utils import LOGGER
            LOGGER.setLevel(logging.ERROR)
        except Exception:
            pass
        self.device = get_device(device)
        self.imgsz = imgsz

    def batch(self, paths, conf, batch_size=16):
        half = self.device == "cuda"
        paths = list(map(str, paths))
        # Feed one batch at a time: ultralytics decodes a whole list source into RAM up front,
        # so passing all paths at once loads every full-size image and runs out of memory.
        for i in range(0, len(paths), batch_size):
            chunk = paths[i : i + batch_size]
            for res in self.model.predict(chunk, imgsz=self.imgsz, conf=conf, device=self.device,
                                          half=half, batch=len(chunk), verbose=False):
                b = res.boxes
                yield [
                    {"bbox_xyxy": [float(v) for v in xyxy], "conf": float(c), "class_id": int(k)}
                    for xyxy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())
                ]


class PytorchWildlifeMD:
    def __init__(self, version="MDV6-yolov10-e", device="auto"):
        from PytorchWildlife.models import detection as pw_detection

        device = get_device(device)
        if version.upper().startswith("MDV5"):
            self.model = pw_detection.MegaDetectorV5(device=device, pretrained=True, version=version[-1].lower())
        else:
            self.model = pw_detection.MegaDetectorV6(device=device, pretrained=True, version=version)

    def batch(self, paths, conf, batch_size=1):
        for p in paths:
            det = self.model.single_image_detection(np.array(load_rgb(p)), det_conf_thres=conf)["detections"]
            yield [{"bbox_xyxy": [float(v) for v in xyxy], "conf": float(c), "class_id": int(k)}
                   for xyxy, c, k in zip(det.xyxy, det.confidence, det.class_id)]


class JsonMD:
    """MegaDetector batch-output JSON: {"images":[{"file"|"id", "detections":[{"category":"1",
    "conf", "bbox":[x,y,w,h] normalised}]}]}. Category "1"=animal, "2"=person, "3"=vehicle."""

    def __init__(self, path):
        data = load_json(path)
        self.by_key = {}
        for im in data["images"]:
            key = Path(str(im.get("file") or im.get("id"))).stem
            self.by_key[key] = im.get("detections") or []

    def batch(self, paths, conf, batch_size=1):
        for p in paths:
            w, h = Image.open(p).size
            out = []
            for d in self.by_key.get(Path(p).stem, []):
                x, y, bw, bh = d["bbox"]
                out.append({"bbox_xyxy": [x * w, y * h, (x + bw) * w, (y + bh) * h],
                            "conf": float(d["conf"]), "class_id": int(d["category"]) - 1})
            yield out


class Passthrough:
    def batch(self, paths, conf, batch_size=1):
        for p in paths:
            w, h = Image.open(p).size
            yield [{"bbox_xyxy": [0, 0, w, h], "conf": 1.0, "class_id": ANIMAL}]


def square_crop(img: Image.Image, box, pad: float = 0.15, min_side: int = 32) -> Image.Image:
    """Crop a square around the box with `pad` context, clipped to the image."""
    w, h = img.size
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(max(x2 - x1, y2 - y1) * (1 + 2 * pad), min_side)
    l, t = max(0, cx - side / 2), max(0, cy - side / 2)
    r, b = min(w, cx + side / 2), min(h, cy + side / 2)
    return img.crop((int(l), int(t), int(r), int(b)))


def make_detector(args):
    if args.passthrough or args.backend == "passthrough":
        return Passthrough()
    if args.backend == "json" or args.md_json:
        return JsonMD(args.md_json)
    if args.backend == "pytorchwildlife":
        return PytorchWildlifeMD(args.md_version, args.device)
    return UltralyticsMD(args.md_version, args.device, args.imgsz, args.md_weights)


def run(args) -> pd.DataFrame:
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)

    images = read_images_with_labels(args.images, labelled=not args.unlabelled)
    meta_csv = args.meta or (Path(args.images) / "meta.csv")
    group_of = {}
    if Path(meta_csv).exists():
        m = pd.read_csv(meta_csv)
        if "group" in m.columns:
            group_of = {os.path.abspath(k): str(g) for k, g in zip(m["path"], m["group"])}
            print(f"[layer1] using sequence/location groups from {meta_csv}")
    if args.limit:
        images = images.sample(min(args.limit, len(images)), random_state=0)
    print(f"[layer1] {len(images)} images from {args.images} (backend={args.backend if not args.passthrough else 'passthrough'})")

    detector = make_detector(args)
    keep_classes = {ANIMAL} | ({PERSON} if args.keep_people else set())
    rows, raw = [], []
    paths, labels = images["path"].tolist(), images["label"].tolist()
    stream = detector.batch(paths, args.conf, args.batch_size)
    for path, label, dets in tqdm(zip(paths, labels, stream), total=len(paths)):
        raw.append({"image": path, "label": label, "detections": dets})
        kept = [d for d in dets if d["class_id"] in keep_classes and d["conf"] >= args.conf]
        if not kept:
            continue
        try:
            img = load_rgb(path)
        except Exception as e:  # corrupt files are common in camera-trap dumps
            print(f"  skip {path}: {e}")
            continue
        w, h = img.size
        kept = sorted(kept, key=lambda d: -d["conf"])[: args.max_per_image]
        for k, d in enumerate(kept):
            crop = square_crop(img, d["bbox_xyxy"], pad=args.pad)
            if min(crop.size) < args.min_size:
                continue
            sub = out / "crops" / (label or "_unlabelled")
            sub.mkdir(parents=True, exist_ok=True)
            cpath = sub / f"{Path(path).stem}_{k}.jpg"
            crop.save(cpath, quality=95)
            x1, y1, x2, y2 = d["bbox_xyxy"]
            rows.append({
                "path": str(cpath), "source_image": path, "label": label,
                "group": group_of.get(os.path.abspath(path), path), "det_conf": d["conf"],
                "x1": x1 / w, "y1": y1 / h, "x2": x2 / w, "y2": y2 / h,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out / "crops.csv", index=False)
    save_json(raw, out / "detections.json")
    n_empty = sum(1 for r in raw if not any(d["class_id"] == ANIMAL for d in r["detections"]))
    print(f"[layer1] {len(df)} animal crops; {n_empty}/{len(raw)} frames had no animal box (filtered as noise)")
    if len(df):
        print(df["label"].value_counts().to_string())
    print(f"[layer1] wrote {out/'crops.csv'}")
    return df


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--images", required=True, help="Folder of camera-trap images (root/<species>/*.jpg if labelled)")
    p.add_argument("--out", default="work")
    p.add_argument("--unlabelled", action="store_true", help="Images are not in species sub-folders")
    p.add_argument("--meta", default=None, help="CSV with path,group (default: <images>/meta.csv if present)")
    p.add_argument("--backend", default="ultralytics", choices=["ultralytics", "pytorchwildlife", "json", "passthrough"])
    p.add_argument("--md-version", default="MDV6-yolov10-e", help=" | ".join(MDV6_URLS) + " | MDV5a (pytorchwildlife)")
    p.add_argument("--md-weights", default=None, help="Local .pt (skips download)")
    p.add_argument("--md-json", default=None, help="MegaDetector batch-output JSON (backend=json)")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--conf", type=float, default=0.2, help="MegaDetector confidence threshold")
    p.add_argument("--pad", type=float, default=0.15, help="Context padding around each box")
    p.add_argument("--min-size", type=int, default=32, help="Drop crops smaller than this (px)")
    p.add_argument("--max-per-image", type=int, default=10)
    p.add_argument("--keep-people", action="store_true")
    p.add_argument("--passthrough", action="store_true", help="Skip MegaDetector; use whole image")
    p.add_argument("--limit", type=int, default=0, help="Random subset for quick runs")
    p.add_argument("--device", default="auto")
