"""Fetch a broad set of real classification datasets from OpenML and store them as npz.

Each entry is (name, openml dataset id, openml file id).  The csv is parsed with the first column as the
class when the header names one, otherwise the last column.
"""
import io, os, sys, json, urllib.request, csv
import numpy as np

OUT = r"E:\code\paper011\data\sets"
os.makedirs(OUT, exist_ok=True)

SETS = [
    ("satimage", 182, 3619),
    ("segment", 40984, 18151937),
    ("vowel", 307, 52210),
    ("waveform", 60, 60),
    ("spambase", 44, 44),
    ("yeast", 181, 3616),
    ("mfeat-karhunen", 16, 16),
    ("mfeat-factors", 12, 12),
    ("mfeat-pixel", 14, 14),
    ("semeion", 1504, 1592296),
    ("optdigits", 28, 28),
    ("isolet", 300, 52405),
    ("coil20", 971, 53505),
    ("credit-g", 31, 31),
    ("madelon", 1489, 1592281),
    ("musk", 1116, 53999),
    ("pendigits", 32, 32),
    ("letters", 6, 6),
    ("diabetes", 37, 37),
    ("ecoli", 39, 39),
    ("glass", 41, 41),
    ("sonar", 151, 2419),
    ("ionosphere", 59, 59),
    ("wdbc", 1510, 1592318),
    ("breast-w", 15, 52350),
    ("vehicle", 54, 54),
    ("page-blocks", 30, 30),
    ("har", 1478, 1589271),
    ("mnist", 554, None),
    ("fashion", 40996, None),
    ("kmnist", 40998, None),
]

def fetch(name, ds_id, file_id):
    if file_id is None:
        u = f"https://www.openml.org/api/v1/json/data/{ds_id}"
        j = json.loads(urllib.request.urlopen(u).read().decode())
        file_id = j["data_set_description"]["file_id"]
    url = f"https://www.openml.org/data/get_csv/{file_id}"
    raw = urllib.request.urlopen(url, timeout=120).read().decode("utf-8", "ignore")
    rows = list(csv.reader(io.StringIO(raw)))
    head = rows[0]
    body = [r for r in rows[1:] if len(r) == len(head)]
    target = None
    for i, h in enumerate(head):
        if h.lower() in ("class", "target", "label", "outcome") or i == len(head) - 1:
            target = i
            break
    try:
        X = np.array([[float(v) for j, v in enumerate(r) if j != target] for r in body], dtype=np.float32)
    except ValueError:
        raise ValueError("non numeric")
    y = np.array([r[target] for r in body])
    codes = {c: i for i, c in enumerate(sorted(set(y)))}
    y = np.array([codes[c] for c in y], dtype=np.int32)
    np.savez_compressed(os.path.join(OUT, name.replace("-", "_") + ".npz"), X=X, y=y)
    return X.shape, len(codes)

for name, ds, fid in SETS:
    try:
        shape, k = fetch(name, ds, fid)
        print(f"{name:16s} X={shape} classes={k}", flush=True)
    except Exception as e:
        print(f"{name:16s} FAIL {type(e).__name__} {e}", flush=True)
print("done")
