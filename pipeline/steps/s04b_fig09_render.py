"""
Fig. 9 from the per-workload data in outputs/work/fig08_09/ (Fig. 8 is drawn by s04d_fig08_one_link_hbi.py).

  Fig. 9   averaged per-pair delay percentiles: graph_overloading/assign_and_plot.py ::
           plot_average_delay_percentiles_from_dir (normalize=False), drawn with the delay axis in seconds
           (D_ij = S_ij * sum(1/bw * 1/(1-rho)) with bw = 50e9 B/s is in seconds)          -> PNG, TikZ
Usage:  python -B s04b_fig09_render.py
Writes: outputs/work/fig08_09/  fig09_*, fig09_numbers.csv
"""
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
from assign_and_plot import plot_average_delay_percentiles_from_dir  # noqa: E402

W = P.work_dir("fig08_09")
SUM = W / "per_workload_delay_summary"
TOPOS = [("Fat Tree", "FatTree", "mplblue", "*", "o"), ("HyperX", "HyperX", "mplorange", "square*", "s"),
         ("Dragonfly+", "DragonflyPlus", "mplgreen", "triangle*", "^")]
LABEL = {"Fat Tree": "Fat-tree", "HyperX": "HyperX", "Dragonfly+": "Dragonfly+"}
FMT = "%.17g"
nums = []


# ---------------- Fig. 9 (seconds) ----------------
with tempfile.TemporaryDirectory() as tmp:
    plot_average_delay_percentiles_from_dir(csv_dir=str(SUM), num_gpus=1024, title="x", use_log_y=True,
                                            connect_points=True, save_dir=tmp, filename="avg.png", normalize=False)
    a = pd.read_csv(Path(tmp) / "avg.csv", float_precision="round_trip").set_index("topology").loc[[t for t, *_ in TOPOS]]
a.to_csv(W / "fig09_delay_percentiles_wide.csv")
pcts = [int(c[1:]) for c in a.columns]
mark_idx, last = [], None
for i, p in enumerate(pcts):                     # repo rule: a marker every >= 5 percentile points, plus the last
    if last is None or p - last >= 5:
        mark_idx.append(i); last = p
if mark_idx[-1] != len(pcts) - 1:
    mark_idx.append(len(pcts) - 1)
plt.figure(figsize=(14, 6))
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for k, (topo, short, c, mk, pmk) in enumerate(TOPOS):
    plt.plot(a.loc[topo].values, pcts, color=colors[k], label=LABEL[topo], linewidth=2, marker=pmk, markersize=8,
             markevery=mark_idx)
plt.xlabel("Delay (s)", fontsize=18); plt.ylabel("Percentile (%)", fontsize=18)
plt.title("Average Delay Percentiles (1024 GPUs)", fontsize=16)
plt.grid(True, which="both", linestyle="--", linewidth=0.5); plt.legend(loc="lower right", fontsize=16)
plt.xticks(fontsize=16); plt.yticks(fontsize=16)
plt.gca().yaxis.set_major_locator(mpl.ticker.MultipleLocator(5)); plt.ylim(min(pcts) - 5, max(pcts) + 5)
plt.xscale("log"); plt.savefig(W / "fig09_delay_percentiles.png", dpi=200, bbox_inches="tight"); plt.close()
tab = pd.DataFrame({"percentile": pcts, **{f"{s}_s": a.loc[t].values for t, s, *_ in TOPOS}})
tab.to_csv(W / "fig09_delay.csv", index=False, float_format=FMT)
tab.iloc[mark_idx].to_csv(W / "fig09_delay_marks.csv", index=False, float_format=FMT)
plots = "\n".join(
    rf"\addlegendimage{{{c}, thick, mark={mk}}} \addlegendentry{{{LABEL[t]}}}" + "\n"
    rf"\addplot[{c}, thick, forget plot] table[col sep=comma, x={s}_s, y=percentile] {{Plots/fig09_delay.csv}};" + "\n"
    rf"\addplot[only marks, mark={mk}, {c}, forget plot] table[col sep=comma, x={s}_s, y=percentile] {{Plots/fig09_delay_marks.csv}};"
    for t, s, c, mk, _ in TOPOS)
tex = pgf.header("Fig. 9 - per-GPU-pair delay percentiles, 1024 GPUs, averaged over 55 workloads.\n"
                 "Delay in seconds.")
tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=14cm, height=6cm, xmode=log, ymin=0, ymax=100, ytick distance=10,
  enlarge y limits={{upper, value=0.04}}, xlabel={{Delay (s)}}, ylabel={{Percentile (\%)}},
  grid=both, grid style={{dashed, line width=0.25pt}}, legend pos=south east, legend cell align=left]
{plots}
\end{{axis}}
\end{{tikzpicture}}
"""
(W / "fig09_delay_percentiles.tex").write_text(tex, encoding="utf-8")
for t, *_ in TOPOS:
    for p in (50, 97, 99):
        nums.append({"item": f"Fig 9 {LABEL[t]}: P{p} delay (s)", "value": float(a.loc[t, f"p{p}"])})
p97 = {t: float(a.loc[t, "p97"]) for t, *_ in TOPOS}
for t in ("Dragonfly+", "Fat Tree"):
    nums.append({"item": f"Fig 9 {LABEL[t]}: P97 relative to HyperX (%)", "value": 100 * (p97[t] / p97["HyperX"] - 1)})
pd.DataFrame(nums).to_csv(W / "fig09_numbers.csv", index=False)
print(pd.DataFrame(nums).to_string(index=False))
