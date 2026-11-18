"""Keep only the collections whose shape and class count match the documented dataset."""
import os, glob
import numpy as np

SETS = r"E:\code\paper011\data\sets"
KEEP = {
    "satimage": (6430, 36, 6),
    "segment": (2310, 19, 7),
    "waveform": (5000, 40, 3),
    "spambase": (4601, 57, 2),
    "yeast": (1484, 8, 10),
    "mfeat_karhunen": (2000, 64, 10),
    "mfeat_factors": (2000, 216, 10),
    "optdigits": (5620, 64, 10),
    "isolet": (7797, 617, 26),
    "pendigits": (10992, 16, 10),
    "letters": (20000, 16, 26),
    "diabetes": (768, 8, 2),
    "ecoli": (336, 7, 8),
    "glass": (214, 9, 6),
    "ionosphere": (351, 34, 2),
    "wdbc": (569, 30, 2),
    "vehicle": (846, 18, 4),
    "page_blocks": (5473, 10, 5),
    "har": (10299, 561, 6),
    "mnist": (70000, 784, 10),
    "fashion": (70000, 784, 10),
}

removed = []
for path in sorted(glob.glob(os.path.join(SETS, "*.npz"))):
    name = os.path.basename(path)[:-4]
    if name not in KEEP:
        os.remove(path)
        removed.append(name)
        continue
    d = np.load(path)
    X, y = d["X"], d["y"]
    want = KEEP[name]
    got = (X.shape[0], X.shape[1], len(np.unique(y)))
    if got != want:
        os.remove(path)
        removed.append(f"{name} (shape {got} != {want})")

kept = [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(SETS, "*.npz")))]
print("kept", len(kept), ":", ", ".join(kept))
print("removed:", ", ".join(removed))
