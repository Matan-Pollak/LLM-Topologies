"""
Table 1: link counts and configurations for n = 64 ... 4096.

Counting is the Section 6 code's own (abstract_topology_analysis/cli.py: _count_edges and the
DRAGONFLY_PLUS_CFG / HYPERX_3D_CFG presets): "# links" counts every non-HBI link (GPU-to-switch plus
switch-to-switch); the HBI row counts one link per 8-GPU mesh.
Fat-tree: paperlib.instances.FatTreeSec6 (p = 512-GPU blocks, r = HBIs per block).
Usage:  python -B s01_table1.py
Writes: outputs/work/table1/table1.csv, table1.tex
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib.instances import sec6_topology, fat_tree_blocks  # noqa: E402

from cli import DRAGONFLY_PLUS_CFG, HYPERX_3D_CFG, _count_edges  # noqa: E402
from Topology_Gen import get  # noqa: E402

OUT = P.work_dir("table1")
NS = [64, 128, 256, 512, 1024, 2048, 4096]
rows = []
for n in NS:
    ft = sec6_topology("fat_tree", n)
    p = fat_tree_blocks(n)
    dfp = get("dragonfly_plus").from_params(**DRAGONFLY_PLUS_CFG[n])
    hx = get("hyperx").from_params(**HYPERX_3D_CFG[n])
    rec = {"n": n}
    for key, t in (("fat_tree", ft), ("dragonfly_plus", dfp), ("hyperx", hx)):
        assert t.n == n
        intra, inter = _count_edges(t)
        rec["hbi_links"] = intra // 28
        rec[f"{key}_links"] = inter
        rec[f"{key}_switches"] = len(t.switches)
    rec["fat_tree_cfg"] = f"$p = {p}, r = {n // (8 * p)}$"
    rec["dragonfly_plus_cfg"] = f"$g = {DRAGONFLY_PLUS_CFG[n]['g']}, a = {DRAGONFLY_PLUS_CFG[n]['a']}$"
    rec["hyperx_cfg"] = "$" + r" \times ".join(str(x) for x in HYPERX_3D_CFG[n]["L"]) + "$"
    rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(OUT / "table1.csv", index=False)

cols = "|" + "c" * len(NS)
L = ["% Table 1. Fat-tree: p = 512-GPU blocks, r = HBIs per block.",
     rf"\begin{{tabular}}{{c{cols}}}", r"\hline",
     r"Topology $n$ & " + " & ".join(str(n) for n in NS) + r" \\", r"\hline\hline",
     r"HBI (all topologies) & " + " & " * (len(NS) - 1) + r" \\",
     r"\# links & " + " & ".join(str(v) for v in df.hbi_links) + r" \\", r"\hline"]
for key, label in (("fat_tree", "Fat-tree"), ("dragonfly_plus", "Dragonfly+"), ("hyperx", "HyperX")):
    L += [f"{label} & " + " & " * (len(NS) - 1) + r" \\",
          r"\# links & " + " & ".join(str(v) for v in df[f"{key}_links"]) + r" \\",
          r"Configuration & " + " & ".join(df[f"{key}_cfg"]) + r" \\", r"\hline"]
L.append(r"\end{tabular}")
(OUT / "table1.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print(df[["n", "hbi_links", "fat_tree_links", "fat_tree_switches", "dragonfly_plus_links", "hyperx_links"]].to_string(index=False))
