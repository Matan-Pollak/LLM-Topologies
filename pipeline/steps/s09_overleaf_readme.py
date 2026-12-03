"""
Write outputs/overleaf/README.md: how to drop the package into Overleaf, the figure map, the relay-rule
definitions, and the numbers the paper's text quotes (with their source files).
Run after s08_package.py and s10_compile_check.py.  Usage:  python -B s09_overleaf_readme.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402

W = P.WORK
O = P.OVERLEAF
man = pd.read_csv(O / "MANIFEST.csv")
L = []
add = L.append

add("# Overleaf package\n")
add("Every simulated figure and table of the paper, computed from the transport matrices by `run_all.py`. "
    "Fat-tree: per 512-GPU partition (called a block in the code), 8 rails of 64 GPUs and 1 spine; one super-spine.\n")
add("## How to use\n")
add("1. Copy `figures/`, `Plots/`, `png/` and `tables/` into the Overleaf project root. Every `.tex` reads its "
    "data from `Plots/<name>.csv`.\n"
    "2. Preamble (once):\n```latex\n" + pgf.PREAMBLE + "```\n"
    "3. Figures: `\\input{figures/<name>.tex}` inside your own `figure` environment (each file is a bare "
    "`tikzpicture`). Heatmaps are PNG only: `\\includegraphics[width=...]{png/<name>.png}`. Tables: "
    "`\\input{tables/<name>.tex}` inside a `table` environment.\n"
    "4. `data/` holds the numbers behind PNG-only figures and the numbers quoted in the text; it is not needed by LaTeX.\n")

add("## Figure map\n")
add("| Paper | Content | File |\n|---|---|---|")
for _, r in man.iterrows():
    if r.content in ("pgfplots data", "PNG"):
        continue
    add(f"| {r.paper} | {r.content} | `{r.file}` |")
add("\nRows marked *Section 6, other relay rules* are supplementary: the Section 6 analysis under each single relay "
    "rule. Every `figures/*.tex` has a PNG twin with the same stem in `png/`, and its CSVs in `Plots/`.\n")

add("## Section 6: relay rules\n")
add("The paper uses **total PXN for the Fat-tree** and **noit for Dragonfly+ and HyperX** (Figs. 12(a)–(c), 13, "
    "Table 2); Fig. 11 uses strict no-relay.\n\n"
    "- **total PXN** (the Fat-tree rule): any GPU may relay, as often as needed; every pair takes its shortest "
    "path in the full graph. For Dragonfly+ and HyperX it gives the same worst case as noit (checked by s05d).\n"
    "- **noit** (the Dragonfly+ and HyperX rule): no GPU may relay traffic, except that a GPU whose own rail/ToR link "
    "failed is reached through its HBI peers, in both directions.\n"
    "- **pxn_noit** (supplementary): noit plus sender-side PXN — any path may start with one HBI hop to a peer of the sender.\n"
    "- **pxn** (supplementary): pure sender-side PXN — strict no-relay plus that one sender-side HBI hop; a GPU whose own "
    "uplink failed can send but cannot be reached from outside its HBI (counted as unreachable).\n"
    "- **strict** (Fig. 11): no GPU relays at all.\n\n"
    "The same rule is applied with and without the failure, so every change is measured against the rule's own "
    "baseline. One failed HBI link fails the whole 8-GPU mesh (the Section 6 code's shared-fate rule). In Fig. 13, "
    "y is the percentage of ordered GPU pairs and pairs disconnected by the failure have their own `unreach.` bar.\n")

# ---------------- numbers quoted in the text ----------------
add("## Numbers quoted in the text\n")
add("Source files are in `data/` (or `../work/`).\n")
n9 = pd.read_csv(W / "fig08_09" / "fig09_numbers.csv").set_index("item").value
n8 = pd.read_csv(W / "fig08_09" / "fig08hbi_numbers.csv").set_index("item").value
f7 = pd.read_csv(W / "fig07" / "fig07_hops.csv").set_index("hops")
f5 = pd.read_csv(W / "fig04_05" / "fig05_hop_distribution.csv").set_index("hops")
t1 = pd.read_csv(W / "table1" / "table1.csv").set_index("n")
rows = []
R = lambda where, value, src: rows.append((where, value, src))
R("§4.1 Fat-tree formula", "per 512-GPU partition: k=8 rails, s=1 spine, u=1 super-spine → links = n + 9p", "tables/table1.tex")
R("Table 1, Fat-tree row", " / ".join(str(v) for v in t1.fat_tree_links) + "; p = 512-GPU partitions, r = HBIs per partition",
  "tables/table1.tex")
R("§5.1 Fat-tree size at 1024 GPUs",
  f"{int(t1.loc[1024, 'fat_tree_switches'])} switches (16 rails, 2 spines, 1 super-spine), {int(t1.loc[1024, 'fat_tree_links'])} links",
  "data/table1.csv")
R("Fig. 5 / §3.2 Fat-tree", " / ".join(f"{f5.loc[h, 'Fat-tree']:.2f}" for h in (1, 2, 4)) + " % of pairs i ≠ j at 1 / 2 / 4 hops",
  "Plots/fig05_hop_distribution.csv")
R("§5.2 (Fig. 7) Fat-tree", f"{f7.loc[2, 'Fat-tree']:.1f} % at 2, {f7.loc[4, 'Fat-tree']:.1f} % at 4, {f7.loc[6, 'Fat-tree']:.1f} % at 6 hops",
  "Plots/fig07_hops.csv")
R("§5.2 (Fig. 7) Dragonfly+ / HyperX",
  f"DF+ {f7.loc[5, 'Dragonfly+']:.1f} % at 5, {f7.loc[4, 'Dragonfly+']:.1f} % at 4; HyperX {f7.loc[3, 'HyperX']:.1f} % at 3",
  "Plots/fig07_hops.csv")
R("§5.5(i) Fat-tree path length", f"up to {int(f7.index.max())} hops", "Plots/fig07_hops.csv")
R("§5.4 P97 delays",
  f"HyperX {n9['Fig 9 HyperX: P97 delay (s)']:.3f} s, Dragonfly+ {n9['Fig 9 Dragonfly+: P97 delay (s)']:.3f} s "
  f"({n9['Fig 9 Dragonfly+: P97 relative to HyperX (%)']:.0f} % higher), Fat-tree {n9['Fig 9 Fat-tree: P97 delay (s)']:.3f} s "
  f"({n9['Fig 9 Fat-tree: P97 relative to HyperX (%)']:.0f} % higher)", "data/fig09_numbers.csv")
R("§5.3 (Fig. 8) Fat-tree tail",
  f"P95 {n8['P95: Fat-tree / HyperX / Dragonfly+ (bytes; ratio FT/HX, FT/DF+)']}; "
  f"P99 {n8['P99: Fat-tree / HyperX / Dragonfly+ (bytes; ratio FT/HX, FT/DF+)']}; max "
  f"{n8['Fat-tree: max load (bytes)']} / {n8['HyperX: max load (bytes)']} / {n8['Dragonfly+: max load (bytes)']} B; "
  f"Fat-tree strictly heaviest at {n8['Fat-tree strictly the heaviest of the three (0.05-percentile grid)']}", "data/fig08hbi_numbers.csv")
R("§5.3 (Fig. 8) HyperX vs Dragonfly+",
  f"largest gap {n8['HyperX - Dragonfly+: largest CDF gap']}; within 1 pp for every load above "
  f"{n8['HyperX and Dragonfly+ within 1 pp for every load above']}", "data/fig08hbi_numbers.csv")
R("§5.5 (Fig. 8) share of percentiles",
  f"HyperX higher / Dragonfly+ higher / equal: "
  f"{n8['0.5-percentile grid: HyperX higher / Dragonfly+ higher / equal (% of percentiles)']} % "
  f"({n8['  of which equal because both are idle (load 0)']} % both idle)", "data/fig08hbi_numbers.csv")

# Section 6 numbers from Fig. 13 (with zero): the paper's rules first, then each single rule
for rule in ("paper", "noit", "pxn_noit", "pxn"):
    vals = {}
    for sub, n in (("a", 128), ("b", 1024)):
        f = W / "sec6" / f"fig13{sub}_{rule}_with_zero.csv"
        vals[n] = pd.read_csv(f, dtype={"change": str}).set_index("change")   # keep "+1", "0", "unreach." as text
    get = lambda df, k, t: float(df.loc[k, t]) if k in df.index else 0.0
    zero = [get(v, "0", t) for v in vals.values() for t in ("Fat-tree", "Dragonfly+", "HyperX")]
    plus1 = [get(v, "+1", t) for v in vals.values() for t in ("Fat-tree", "Dragonfly+", "HyperX")]
    m1 = [get(v, "-1", "Fat-tree") for v in vals.values()]
    p2 = [get(v, "+2", "Fat-tree") for v in vals.values()]
    p3 = [get(v, "+3", "Fat-tree") for v in vals.values()]
    unr = [get(v, "unreach.", t) for v in vals.values() for t in ("Fat-tree", "Dragonfly+", "HyperX")]
    label = {"paper": "Fat-tree total PXN, Dragonfly+ / HyperX noit"}.get(rule, f"{rule}, supplementary")
    value = (f"{min(zero):.2f}–{max(zero):.2f} % no change; {min(plus1):.3g}–{max(plus1):.3g} % +1 "
             f"(non-zero entries: {min([v for v in plus1 if v > 0] or [0.0]):.3g}–{max(plus1):.3g} %); "
             f"Fat-tree −1: {min(m1):.3g}–{max(m1):.3g} %; Fat-tree +2: {min(p2):.3g}–{max(p2):.3g} %; "
             f"Fat-tree +3: {min(p3):.3g}–{max(p3):.3g} %"
             + (f"; unreachable up to {max(unr):.3g} %" if max(unr) > 0 else ""))
    R(f"§6.4 ranges ({label})", value, f"data/fig13a_{rule}_with_zero.csv, data/fig13b_{rule}_with_zero.csv")
t2p = pd.read_csv(W / "sec6" / "table2_paper.csv")
ft = t2p[t2p.topology == "Fat-tree"]
R("Table 2, Fat-tree column (total PXN)",
  "; ".join("(" + ", ".join(f"{np.floor(r[f'delta_{k}'] * 1000) / 1000:g}" for k in (1, 2, 3)) + ")" for _, r in ft.iterrows()),
  "tables/table2_paper.tex")
R("A.1 Fat-tree at 1024 GPUs", f"{int(t1.loc[1024, 'fat_tree_switches'] - 1) // 9} partitions of 512 GPUs; "
  "the same instance as Section 5", "data/table1.csv")
add("| Where | Value | Source |\n|---|---|---|")
for w, v, s in rows:
    add(f"| {w} | {v} | `{s}` |")
add("")

es = pd.read_csv(W / "power_cost_energy" / "energy_summary_by_topology.csv")
add("## Appendix B: cost, static power, energy\n")
add("| Topology | static power (kW) | completion time (s) | static energy (MJ) | traffic energy (MJ) | total (MJ) |\n|---|---|---|---|---|---|")
for _, r in es.iterrows():
    add(f"| {r.topology} | {r.mean_static_power_w / 1e3:.1f} | {r.mean_completion_time_s:.1f} | "
        f"{r.mean_static_energy_j / 1e6:.2f} | {r.mean_traffic_energy_j / 1e6:.2f} | {r.mean_total_energy_j / 1e6:.2f} |")
add("\nMeans over the 55 workloads at 1024 GPUs. Cost and static power vs n: `tables/table_cost_rows.tex`, "
    "`tables/table_static_power_rows.tex`. The energy-per-bit value 1.35e-10 J/bit is derived from the "
    "port/transceiver wattages (topologies_for_llm/power_cost_energy/params.json). The completion time is the largest "
    "per-pair delay of the power/cost/energy ECMP router, averaged over the equal-cost paths; Fig. 9 takes one shortest "
    "path per pair (same capacity rule).\n")

comp = O.parent / "work" / "compile_check.csv"
if comp.exists():
    c = pd.read_csv(comp)
    engine = str(c.engine.iloc[0]) if "engine" in c and len(c) else "pdflatex"
    add(f"## Compile check\n\n{int(c.ok.sum())}/{len(c)} figure files compile with pdflatex ({engine}) "
        "inside a standalone wrapper with the preamble above.\n")
(O / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"README written: {O / 'README.md'}")
