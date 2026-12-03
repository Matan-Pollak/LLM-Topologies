"""
Compare two output trees file by file (e.g. a fresh run of this repo against the shipped outputs/).

Usage:  python -B tools/compare_trees.py <tree_a> <tree_b> [--csv report.csv]

A file pair counts as the same when any of these holds, tried in order:
  identical bytes | CSV: same values (pandas, round-trip floats) | .tex/.md: same lines once LaTeX comment lines are
  dropped | PNG: same decoded pixels | NPZ: same arrays | JSON: same values apart from run-time fields (*_s, time*)
Logs (.log, .txt) are listed but not compared. Exit status 1 if any pair differs or a file exists on one side only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOG_SUFFIXES = {".log", ".txt"}
RUNTIME_KEYS = ("elapsed", "time", "seconds", "duration", "wall")


def _json_strip(x):
    if isinstance(x, dict):
        return {k: _json_strip(v) for k, v in x.items() if not any(t in k.lower() for t in RUNTIME_KEYS)}
    if isinstance(x, list):
        return [_json_strip(v) for v in x]
    return x


def compare_file(a: Path, b: Path) -> tuple[bool, str]:
    if a.read_bytes() == b.read_bytes():
        return True, "identical bytes"
    suf = a.suffix.lower()
    if suf in LOG_SUFFIXES:
        return True, "log, not compared"
    if suf == ".csv":
        try:
            da, db = pd.read_csv(a, float_precision="round_trip"), pd.read_csv(b, float_precision="round_trip")
        except Exception as e:                               # noqa: BLE001
            return False, f"unreadable CSV: {e}"
        if da.shape == db.shape and list(da.columns) == list(db.columns) and da.equals(db):
            return True, "identical values"
        if da.shape != db.shape or list(da.columns) != list(db.columns):
            return False, f"DIFFERENT shape/columns {da.shape} vs {db.shape}"
        num = da.select_dtypes("number").columns
        diff = float(np.nanmax(np.abs(da[num].to_numpy(float) - db[num].to_numpy(float)))) if len(num) else float("nan")
        return False, f"DIFFERENT values (max abs diff of numeric columns {diff:.3g})"
    if suf in (".tex", ".md"):
        la = [l for l in a.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("%")]
        lb = [l for l in b.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("%")]
        if la == lb:
            return True, "identical apart from comment lines"
        k = next(i for i, (x, y) in enumerate(zip(la + [None], lb + [None])) if x != y)
        return False, f"DIFFERENT text from line {k + 1}"
    if suf == ".png":
        import matplotlib.image as mpimg
        ia, ib = mpimg.imread(a), mpimg.imread(b)
        if ia.shape == ib.shape and np.array_equal(ia, ib):
            return True, "identical pixels"
        return False, f"DIFFERENT pixels {ia.shape} vs {ib.shape}"
    if suf == ".npz":
        za, zb = np.load(a), np.load(b)
        if sorted(za.files) != sorted(zb.files):
            return False, "DIFFERENT keys"
        for k in za.files:
            x, y = za[k], zb[k]
            same = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y))
            if not same:
                return False, f"DIFFERENT array {k}"
        return True, "identical arrays"
    if suf == ".json":
        ja, jb = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
        if _json_strip(ja) == _json_strip(jb):
            return True, "identical apart from run-time fields"
        return False, "DIFFERENT JSON values"
    return False, "DIFFERENT bytes"


def compare_pairs(pairs: list[tuple[str, Path | None, Path | None]]) -> pd.DataFrame:
    rows = []
    for rel, a, b in pairs:
        if a is None or not a.exists():
            rows.append({"file": rel, "same": False, "how": "only in the second tree"})
        elif b is None or not b.exists():
            rows.append({"file": rel, "same": False, "how": "only in the first tree"})
        else:
            ok, how = compare_file(a, b)
            rows.append({"file": rel, "same": ok, "how": how})
    return pd.DataFrame(rows)


def tree_pairs(ta: Path, tb: Path) -> list[tuple[str, Path, Path]]:
    rels = sorted({p.relative_to(ta).as_posix() for p in ta.rglob("*") if p.is_file()} |
                  {p.relative_to(tb).as_posix() for p in tb.rglob("*") if p.is_file()})
    return [(r, ta / r, tb / r) for r in rels]


if __name__ == "__main__":
    ta, tb = Path(sys.argv[1]), Path(sys.argv[2])
    df = compare_pairs(tree_pairs(ta, tb))
    if "--csv" in sys.argv:
        df.to_csv(sys.argv[sys.argv.index("--csv") + 1], index=False)
    print(df.how.value_counts().to_string())
    bad = df[~df.same]
    if len(bad):
        print(bad.to_string(index=False))
    sys.exit(1 if len(bad) else 0)
