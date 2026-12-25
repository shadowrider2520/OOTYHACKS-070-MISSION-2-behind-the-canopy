"""Fake camera-trap metadata (time, site, burst) for the smoke test's source images.
Each species gets its own active hours and home sites, so the plausibility checks have something to find."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

work, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sp = pd.read_csv(work / "split.csv").fillna({"label": ""})
rng = np.random.default_rng(0)
labels = sorted(sp["label"].unique())
rows = []
for src, g in sp.drop_duplicates("source_image").groupby("source_image"):
    lab = g["label"].iloc[0]
    k = labels.index(lab)
    hour = int((k * 7 + rng.normal(0, 2)) % 24) if rng.random() > 0.1 else int(rng.integers(0, 24))
    site = int(k % 4) if rng.random() > 0.1 else int(rng.integers(0, 8))
    year = 2014 if rng.random() > 0.03 else 1999  # a few unset camera clocks
    rows.append({"filename": Path(src).name, "location_remapped": site, "seq_id": g["group"].iloc[0],
                 "datetime": f"{year}-03-01 {hour:02d}:15:00"})
pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
print("fake metadata:", len(rows), "photos ->", out / "metadata.csv")
