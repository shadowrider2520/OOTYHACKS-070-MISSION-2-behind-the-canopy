"""Make a tiny fake camera-trap dataset (coloured blobs on noisy backgrounds) so the
whole pipeline can be smoke-tested on CPU without downloads."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
rng = np.random.default_rng(0)
SPECIES = {"chital": (200, 120, 60), "sambar": (90, 60, 40), "tiger": (240, 140, 20),
           "langur": (30, 30, 30), "peafowl": (20, 60, 200), "civet": (130, 130, 120)}
SHAPES = {"chital": "ellipse", "sambar": "rect", "tiger": "stripes", "langur": "ellipse",
          "peafowl": "tri", "civet": "rect"}
for sp, col in SPECIES.items():
    d = out / sp
    d.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        bg = (rng.normal(90, 25, (192, 256, 3))).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(bg)
        dr = ImageDraw.Draw(im)
        x, y = rng.integers(20, 150), rng.integers(20, 100)
        w, h = rng.integers(50, 90), rng.integers(40, 80)
        c = tuple(int(v + rng.integers(-20, 20)) for v in col)
        s = SHAPES[sp]
        if s == "ellipse":
            dr.ellipse([x, y, x + w, y + h], fill=c)
        elif s == "rect":
            dr.rectangle([x, y, x + w, y + h], fill=c)
        elif s == "tri":
            dr.polygon([(x, y + h), (x + w, y + h), (x + w // 2, y)], fill=c)
        else:
            dr.rectangle([x, y, x + w, y + h], fill=c)
            for k in range(x, x + w, 10):
                dr.line([k, y, k, y + h], fill=(0, 0, 0), width=3)
        if rng.random() < 0.3:
            im = im.convert("L").convert("RGB")  # "night IR"
        im.filter(ImageFilter.GaussianBlur(0.8)).save(d / f"{sp}_{i:03d}.jpg")
print(f"wrote {out}")
