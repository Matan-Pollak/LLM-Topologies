"""
Figs. 4-5 (128 GPUs): hop-distance heatmaps and hop-count distribution for the three topologies.

Fat-tree: computed on the graph (paperlib.instances.go_fat_tree(128)) with no GPU transit
(assign_and_plot._single_source_shortest_path_length_no_gpu_transit). Checked equal to the analytic Fat_Tree_latency
of "Topologies Runtime.py" and to its stored output (topologies_for_llm/outputs/standard/heatmaps/fat_tree_heatmap.csv).
Dragonfly+ and HyperX: computed by running the analytic dragonFlyP_latency / HyperX_latency_8_nodes_under_switch
of "Topologies Runtime.py" (definitions only, see analytic_matrices), checked equal to its stored output
(topologies_for_llm/outputs/standard/heatmaps/{DragonFly+,HyperX}_heatmap.csv). They do not depend on the Fat-tree.
Heatmap style: the seaborn code of "Topologies Runtime.py" (discrete cold-to-warm palette, >= 6 colours).
Fig. 5: shares are over ordered pairs i != j.
Usage:  python -B s02_fig04_05.py
Writes: outputs/work/fig04_05/  fig04_<topo>_heatmap.png/.csv, fig05_hop_distribution.png/.csv/.tex, checks.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
from paperlib.instances import go_fat_tree  # noqa: E402
from assign_and_plot import _single_source_shortest_path_length_no_gpu_transit as sssp  # noqa: E402

OUT = P.work_dir("fig04_05")
STORED = P.TFL / "outputs" / "standard" / "heatmaps"
N = 128

def analytic_matrices() -> dict:
    """Run the analytic hop functions of "Topologies Runtime.py" as they are: only its imports-free
    definitions (dataclasses, constants, functions) are executed, not the script's top level (which parses
    arguments and writes into outputs/). The 128-GPU matrices are built with the script's own loop."""
    import ast
    import math
    import typing
    from dataclasses import dataclass
    src = (P.TFL / "Topologies Runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep_defs = {"Location", "HyperX_Location", "HyperXGPUPlacement", "index_to_location", "location_to_HyperX_location",
                 "Fat_Tree_latency", "dragonFlyP_latency", "minimal_balanced_3d_dims", "HyperX_latency_8_nodes_under_switch"}
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in keep_defs:
            body.append(node)
        elif (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)
              and not any(isinstance(x, (ast.Call, ast.Subscript, ast.Attribute)) for x in ast.walk(node.value))):
            body.append(node)                                          # module-level constants (no calls)
    ns = {"dataclass": dataclass, "np": np, "Tuple": typing.Tuple, "ceil": math.ceil, "floor": math.floor, "math": math}
    exec(compile(ast.Module(body=body, type_ignores=[]), "Topologies Runtime.py (definitions only)", "exec"), ns)
    ns.update(GPUs_num=N, N_hbi=8, N_nodes_1dim=4)                     # the script's settings before its heatmap loop
    funcs = {"Fat-tree": ns["Fat_Tree_latency"], "Dragonfly+": ns["dragonFlyP_latency"],
             "HyperX": ns["HyperX_latency_8_nodes_under_switch"]}
    out = {}
    for name, f in funcs.items():
        M = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                li, lj = ns["index_to_location"](i), ns["index_to_location"](j)
                M[i, j] = f(li, lj, N) if name == "HyperX" else f(li, lj)
        out[name] = M
    return out


G = go_fat_tree(N)
FT = np.array([[sssp(G, s, num_endpoints=N).get(t, np.nan) for t in range(N)] for s in range(N)], dtype=float)
AN = analytic_matrices()
stored = {"Fat-tree": "fat_tree_heatmap.csv", "Dragonfly+": "DragonFly+_heatmap.csv", "HyperX": "HyperX_heatmap.csv"}
storedm = {k: pd.read_csv(STORED / v, index_col=0).to_numpy(float) for k, v in stored.items()}
mats = {"Fat-tree": FT, "Dragonfly+": AN["Dragonfly+"], "HyperX": AN["HyperX"]}
checks = [{"check": "Fat-tree heatmap (graph BFS) == stored fat_tree_heatmap.csv",
           "passed": bool(np.array_equal(FT, storedm["Fat-tree"]))},
          {"check": "Fat-tree heatmap (graph BFS) == analytic Fat_Tree_latency",
           "passed": bool(np.array_equal(FT, AN["Fat-tree"]))}]
for k in ("Dragonfly+", "HyperX"):
    checks.append({"check": f"{k} heatmap (analytic code) == stored {stored[k]}",
                   "passed": bool(np.array_equal(AN[k], storedm[k]))})

COLD_TO_WARM = ['#313695', '#74add1', '#e0f3f8', '#fee090', '#f46d43', '#a50026']
TITLE = {"Fat-tree": "Fat Tree", "Dragonfly+": "DragonFly+", "HyperX": "HyperX"}
for name, M in mats.items():
    lo, hi = int(np.nanmin(M)), int(np.nanmax(M))
    if hi - lo + 1 < 6:
        hi = lo + 5
    vals = list(range(lo, hi + 1))
    idx = np.linspace(0, len(COLD_TO_WARM) - 1, len(vals)).astype(int) if len(vals) <= 6 else None
    cmap = ListedColormap([COLD_TO_WARM[i] for i in idx] if idx is not None else plt.cm.coolwarm(np.linspace(0, 1, len(vals))))
    norm = BoundaryNorm(np.arange(len(vals) + 1) - 0.5 + lo, cmap.N)
    plt.figure(figsize=(10, 8))
    sns.heatmap(M, cmap=cmap, norm=norm, square=True, cbar=True, mask=np.isnan(M), vmin=lo, vmax=hi,
                linewidths=0, linecolor=None)
    cb = plt.gca().collections[0].colorbar
    cb.set_ticks(vals); cb.set_ticklabels(vals)
    plt.title(f"{TITLE[name]} – Latency Heatmap", fontsize=14)
    plt.xlabel("GPU j", fontsize=12); plt.ylabel("GPU i", fontsize=12)
    plt.tight_layout()
    safe = name.replace("+", "plus").replace("-", "_").lower()
    plt.savefig(OUT / f"fig04_{safe}_heatmap.png", dpi=300); plt.close()
    pd.DataFrame(M, index=[f"GPU{i}" for i in range(N)], columns=[f"GPU{i}" for i in range(N)]).to_csv(OUT / f"fig04_{safe}_heatmap.csv")

# Fig. 5
off = ~np.eye(N, dtype=bool)
hops = sorted({int(v) for M in mats.values() for v in M[off]})
share = pd.DataFrame({"hops": [str(h) for h in hops],
                      **{n: [100 * float((M[off] == h).mean()) for h in hops] for n, M in mats.items()}})
share.to_csv(OUT / "fig05_hop_distribution.csv", index=False, float_format="%.10g")

x = np.arange(len(hops)); bw = 0.25
fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
cols = plt.rcParams['axes.prop_cycle'].by_key()['color']
for i, n in enumerate(mats):
    bars = ax.bar(x + (i - 1) * bw, share[n], bw, label=n, color=cols[i], edgecolor='white', linewidth=0.5)
    for b, v in zip(bars, share[n]):
        if v > 0:
            ax.annotate(f'{v:.1f}%', xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha='center', va='bottom', fontsize=8)
ax.set_xlabel("Number of Hops", fontsize=12, fontweight='bold')
ax.set_ylabel("Percentage of GPU Pairs (%)", fontsize=12, fontweight='bold')
ax.set_title(f"Hop Count Distribution Across Topologies\n({N} GPUs, 8 GPUs per HBI)", fontsize=14, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels([str(h) for h in hops], fontsize=11)
ax.legend(loc='upper right', fontsize=10, framealpha=0.9); ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True); ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.0f}%'))
plt.tight_layout(); plt.savefig(OUT / "fig05_hop_distribution.png", dpi=300, bbox_inches='tight'); plt.close()

tex = pgf.header("Fig. 5 - hop-count distribution over ordered GPU pairs i != j, 128 GPUs.")
tex += pgf.grouped_bar("Plots/fig05_hop_distribution.csv", "hops", list(share["hops"]),
                       [(n, n, f"fill={c}, draw=white") for n, c in zip(mats, ("mplblue", "mplorange", "mplgreen"))],
                       xlabel="Number of hops", ylabel="Percentage of GPU pairs (\\%)", width="9cm", height="5.5cm",
                       ymax=100)                       # colours follow the PNG (matplotlib order FT, DF+, HyperX)
(OUT / "fig05_hop_distribution.tex").write_text(tex, encoding="utf-8")
pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
print(share.round(2).to_string(index=False)); print(checks)
