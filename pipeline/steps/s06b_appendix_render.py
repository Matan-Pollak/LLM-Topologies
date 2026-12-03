"""
Appendix A placement study (paper Figs. 14-27): the 12 seed-averaged line plots and the 2 P99 bar charts,
as PNG (graph_overloading plotting code) and TikZ.

Data: every row recomputed by s06a_appendix_compute.py (seed_average.py's computation): Fat-tree, HyperX and
  Dragonfly+. Each is compared with the stored seed-averaged table of the model code
  (graph_overloading/edge_load_comparisons/placement_study/seed_averaged/seed_averaged_full.csv);
  the comparison is written to check_recomputed_rows.csv (expected: identical).
Code: seed_average.load_full_csv / _plot_cdf / _plot_delay, plot_tail_latency_bars.main (PNG);
      numerical_outputs/placement_study/export_placement_for_tikz.line_figure / bar_figure (TikZ).
The single-job bar chart's fixed 0-8000 ms axis is raised (PNG and TikZ) only if a bar exceeds it.
TikZ/CSV are named after the figures (Fat_Tree_single_cdf.csv/.tex, ...).
Usage:  python -B s06b_appendix_render.py
Writes: outputs/work/appendix/
"""
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.axes
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
import seed_average as S  # noqa: E402
import plot_tail_latency_bars as T  # noqa: E402
import export_placement_for_tikz as E  # noqa: E402

W = P.work_dir("appendix")
STORED = P.GO / "edge_load_comparisons" / "placement_study" / "seed_averaged" / "seed_averaged_full.csv"
stored = pd.read_csv(STORED, float_precision="round_trip")
table = stored.copy()
CACHE = P.CACHE / "appendix"                              # rows recomputed by s06a_appendix_compute.py
parts = {"Fat Tree": CACHE / "fat_tree.csv", "HyperX": CACHE / "hyperx.csv", "Dragonfly+": CACHE / "dragonfly_plus.csv"}
key = ["topology", "group", "scenario", "seeds", "percentile"]
checks = []
for label, f in parts.items():
    rows = pd.read_csv(f, float_precision="round_trip")
    m = (table.topology == label).values
    ref = stored[m].reset_index(drop=True)
    assert len(rows) == len(ref) and (rows[key].values == ref[key].values).all(), f"{label}: row layout differs"
    num = [c for c in rows.columns if c not in key]
    rel = ((rows[num] - ref[num]).abs() / ref[num].abs().where(ref[num].abs() > 0, 1.0)).values.max()
    checks.append({"topology": label, "recomputed_vs_stored_table": "identical" if rel == 0 else f"max rel diff {rel:.3g}",
                   "expected": "identical"})
    for c in table.columns:
        table.loc[m, c] = rows[c].values
pd.DataFrame(checks).to_csv(W / "check_recomputed_rows.csv", index=False)
print(pd.DataFrame(checks).to_string(index=False))
table.to_csv(W / "seed_averaged_full.csv", index=False, float_format="%.17g")

_orig = matplotlib.axes.Axes.set_ylim


def _ylim(self, *a, **k):
    if a[:2] == (0, 8000) and self.dataLim.y1 > 8000:
        a = (0, float(np.ceil(1.05 * self.dataLim.y1 / 500) * 500)) + a[2:]
    return _orig(self, *a, **k)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    shutil.copy(W / "seed_averaged_full.csv", tmp / "seed_averaged_full.csv")
    S.OUT, T.OUT = tmp, tmp
    data = S.load_full_csv()
    for (topo, g), d in data.items():
        S._plot_cdf(topo, g, d["refs"], d["mean"], d["std"], d["stoch"])
        S._plot_delay(topo, g, d["refs"], d["mean"], d["std"], d["stoch"])
    matplotlib.axes.Axes.set_ylim = _ylim
    T.main()
    matplotlib.axes.Axes.set_ylim = _orig
    for f in tmp.glob("*.png"):
        shutil.copy(f, W / f.name)
    for f in tmp.glob("tail_latency_bars_*.csv"):
        shutil.copy(f, W / ("values_" + f.name))

E.OUT = W
_orig_ymax = E.bar_ymax


def _bar_ymax(tab, g):
    ymax, top = _orig_ymax(tab, g)
    if g == "single" and 1.05 * top > ymax:
        ymax = float(np.ceil(1.05 * top / 500) * 500)
    return ymax, top


E.bar_ymax = _bar_ymax
names = [E.line_figure(table, t, g, k) for t in E.TOPOS for g in E.GROUPS for k in ("cdf", "delay")]
names += [E.bar_figure(table, g) for g in ("single", "concurrent")]
for n in names:
    p = W / f"{n}.tex"
    txt = p.read_text(encoding="utf-8")
    if n.startswith("tail_latency_bars"):
        txt = txt.replace("ymin=0, ymax=", "ymin=0, scaled y ticks=false, ymax=", 1)
    p.write_text(txt, encoding="utf-8")
print(f"appendix: {len(names)} figures -> {W}")
