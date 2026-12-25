"""Fake iwildcam_v2.0 folder (same CSV schema as WILDS) from the synthetic images."""
import sys
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

src, root = Path(sys.argv[1]), Path(sys.argv[2])
(root / "train").mkdir(parents=True, exist_ok=True)
names = {"empty": 0}
rows = []
rng = np.random.default_rng(0)
for i, d in enumerate(sorted(p for p in src.iterdir() if p.is_dir())):
    names[f"genus{i} {d.name}"] = i + 1
    for j, f in enumerate(sorted(d.glob("*.jpg"))):
        fn = f"{d.name}_{j:04d}.jpg"
        shutil.copy(f, root / "train" / fn)
        rows.append({"split": "train", "filename": fn, "y": i + 1, "location_remapped": int(rng.integers(0, 5)),
                     "seq_id": f"{d.name}_seq{j // 3}", "datetime": "2013-01-01 00:00:00.000"})
pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
pd.DataFrame([{"y": y, "category_id": y, "name": n} for n, y in names.items()]).to_csv(root / "categories.csv", index=False)
print("fake wilds at", root)
