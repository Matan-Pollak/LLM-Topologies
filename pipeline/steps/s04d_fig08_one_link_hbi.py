"""
Fig. 8: edge-load CDF over the network links plus ONE link per HBI, mean of the 55 per-workload CDFs, 1024 GPUs.
Counting each HBI as one link keeps the figure comparable when GPU relaying (PXN) is switched on, which moves
traffic onto HBI and access links.

Per workload and topology, the population is
  - every directed network link (GPU-switch and switch-switch), with its ECMP load from s04a, and
  - 128 HBI links, one per 8-GPU HBI, each carrying all bytes exchanged inside that HBI: the sum of the loads of its
    56 directed mesh links (both directions). Routing never uses a GPU as transit, so a mesh link i->j carries
    exactly S_ij and an HBI link's load is the same in all three topologies.
Curve = mean over the 55 workloads of the per-workload CDF (fraction of links with load <= x), evaluated at every
distinct positive load (numerical_outputs/edge_load_cdf/mean_cdf.py: mean_cdf / marker_indices; mean_cdf
needs each population sorted, which this step asserts). The left anchor is (min positive load / 2, idle share).
A P95-P100 zoom inset sits in the empty lower right of the plot; the script asserts that neither the inset nor the
legend covers a curve.
Input:  outputs/work/fig08_09/per_workload_links/<topology>__<w>.npz (written by s04a)
Writes: outputs/work/fig08_09/  fig08hbi_{FatTree,HyperX,DragonflyPlus}.csv (+ _marks.csv), fig08hbi_one_link_per_hbi.tex,
        fig08hbi_one_link_per_hbi.png, fig08hbi_numbers.csv
Usage:  python -B s04d_fig08_one_link_hbi.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
sys.path.insert(0, str(P.NUMOUT / "edge_load_cdf"))
from mean_cdf import mean_cdf, marker_indices  # noqa: E402

N, H = 1024, 8
W = P.work_dir("fig08_09")
LINKS = W / "per_workload_links"
FMT = "%.17g"
TOPOS = [("Fat Tree", "FatTree", "Fat_Tree", "mplblue", "*", "o", "#1f77b4"),
         ("HyperX", "HyperX", "HyperX", "mplorange", "square*", "s", "#ff7f0e"),
         ("Dragonfly+", "DragonflyPlus", "Dragonflyplus", "mplgreen", "triangle*", "^", "#2ca02c")]
LABEL = {"Fat Tree": "Fat-tree", "HyperX": "HyperX", "Dragonfly+": "Dragonfly+"}
TITLE = "Average Edge-load CDF (1024 GPUs, one link per HBI)"
# inset box in the main axis (rel. axis coords) and legend corner; checked against the curves below
IN_X0, IN_W, IN_Y0, IN_H = 0.545, 0.41, 0.30, 0.44
LEG_X0, LEG_TOP = 0.45, 0.13


def Q(X, F, F0, p):
    """p-th percentile of the mean CDF (smallest load whose mean CDF reaches p)."""
    if p <= F0 + 1e-12:
        return 0.0
    return float(X[min(np.searchsorted(F, p - 1e-12, side="left"), len(X) - 1)])


def F_at(X, F, F0, x):
    k = np.searchsorted(X, x, side="right") - 1
    return np.where(k >= 0, F[np.maximum(k, 0)], F0)


# ---------------- populations ----------------
# Each workload's population is SORTED: mean_cdf (mean_cdf.py) evaluates every per-workload CDF with
# np.searchsorted, which needs sorted input.
dist, hbi_top, sizes, hbi = {}, {}, {}, {}
for topo, short, pref, *_ in TOPOS:
    L, top, Hs = [], 0, []
    for w in P.workloads():
        z = np.load(LINKS / f"{pref}__{w}.npz")
        load, hid = z["load"], z["hbi_id"]
        net = load[hid < 0]
        per_hbi = np.bincount(hid[hid >= 0], weights=load[hid >= 0], minlength=N // H)
        assert len(per_hbi) == N // H
        top += int(per_hbi.min() > net.max())
        Hs.append(np.sort(per_hbi))
        L.append(np.sort(np.concatenate([net, per_hbi])))
    dist[topo], hbi_top[topo], sizes[topo], hbi[topo] = L, top, (min(map(len, L)), max(map(len, L))), Hs
# HBI link loads must be identical across topologies (no GPU transit): compare workload by workload
for k in range(len(P.workloads())):
    for topo in ("HyperX", "Dragonfly+"):
        assert np.allclose(hbi[topo][k], hbi["Fat Tree"][k], rtol=1e-9, atol=0), "HBI loads differ across topologies"
for topo in dist:                                                   # mean_cdf's precondition
    for l in dist[topo]:
        assert np.all(np.diff(l) >= 0), "population not sorted"
xl = min(np.min(l[l > 0]) for L in dist.values() for l in L) / 2.0
xr = max(np.max(l) for L in dist.values() for l in L) * 2.0

# ---------------- curves, CSVs ----------------
curves, nums = {}, []
for topo, short, pref, c, mk, pmk, hexc in TOPOS:
    X, F, F0 = mean_cdf(dist[topo])
    curves[topo] = (X, F, F0)
    x, y = np.concatenate([[xl], X]), np.concatenate([[F0], F])
    pd.DataFrame({"load": x, "cdf": y}).to_csv(W / f"fig08hbi_{short}.csv", index=False, float_format=FMT)
    m = marker_indices(x)
    pd.DataFrame({"load": x[m], "cdf": y[m]}).to_csv(W / f"fig08hbi_{short}_marks.csv", index=False, float_format=FMT)
    lo, hi = sizes[topo]
    nums.append({"item": f"{LABEL[topo]}: links per workload (network + 128 HBI)", "value": f"{lo}" if lo == hi else f"{lo}-{hi}"})
    nums.append({"item": f"{LABEL[topo]}: HBI share of the links (%)",
                 "value": f"{100 * 128 / hi:.2f}" if lo == hi else f"{100 * 128 / hi:.2f}-{100 * 128 / lo:.2f}"})
    nums.append({"item": f"{LABEL[topo]}: idle-link share (%)", "value": f"{F0:.4f}"})
    for p in (50, 75, 90, 95, 97, 99):
        nums.append({"item": f"{LABEL[topo]}: P{p} load (bytes)", "value": f"{Q(X, F, F0, p):.6g}"})
    nums.append({"item": f"{LABEL[topo]}: max load (bytes)", "value": f"{X.max():.6g}"})
    nums.append({"item": f"{LABEL[topo]}: workloads in which all 128 HBI links are heavier than every network link",
                 "value": f"{hbi_top[topo]}/55"})

# ---------------- comparisons quoted in the text ----------------
(Xf, Ff, F0f), (Xh, Fh, F0h), (Xd, Fd, F0d) = curves["Fat Tree"], curves["HyperX"], curves["Dragonfly+"]
xs = np.unique(np.concatenate([Xh, Xd]))
gap = F_at(Xh, Fh, F0h, xs) - F_at(Xd, Fd, F0d, xs)
k = int(np.argmax(np.abs(gap)))
nums.append({"item": "HyperX - Dragonfly+: largest CDF gap", "value": f"{gap[k]:+.2f} pp at {xs[k]:.3g} B"})
within = np.abs(gap) <= 1.0
stay = next(xs[i] for i in range(len(xs)) if within[i:].all())
nums.append({"item": "HyperX and Dragonfly+ within 1 pp for every load above",
             "value": f"{stay:.3g} B (HyperX CDF {float(F_at(Xh, Fh, F0h, np.array([stay]))[0]):.1f}%)"})
g = np.arange(1, 2001) * 0.05
qh = np.array([Q(Xh, Fh, F0h, p) for p in g]); qd = np.array([Q(Xd, Fd, F0d, p) for p in g])
qf = np.array([Q(Xf, Ff, F0f, p) for p in g])
s = np.sign(qh - qd); ch = np.r_[0, np.nonzero(np.diff(s))[0] + 1, len(g)]
nums.append({"item": "heavier of HyperX / Dragonfly+ by percentile range (0.05-percentile grid)",
             "value": "; ".join(f"P{g[a]:.2f}-P{g[b - 1]:.2f} {'HyperX' if s[a] > 0 else 'Dragonfly+' if s[a] < 0 else 'equal'}"
                                for a, b in zip(ch[:-1], ch[1:]))})
g2 = np.arange(1, 201) * 0.5
qh2 = np.array([Q(Xh, Fh, F0h, p) for p in g2]); qd2 = np.array([Q(Xd, Fd, F0d, p) for p in g2])
nums.append({"item": "0.5-percentile grid: HyperX higher / Dragonfly+ higher / equal (% of percentiles)",
             "value": f"{100 * np.mean(qh2 > qd2):.1f} / {100 * np.mean(qd2 > qh2):.1f} / {100 * np.mean(qh2 == qd2):.1f}"})
nums.append({"item": "  of which equal because both are idle (load 0)", "value": f"{100 * np.mean((qh2 == qd2) & (qh2 == 0)):.1f}"})
fh = (qf > qh) & (qf > qd); ch = np.r_[0, np.nonzero(np.diff(fh.astype(int)))[0] + 1, len(g)]
nums.append({"item": "Fat-tree strictly the heaviest of the three (0.05-percentile grid)",
             "value": "; ".join(f"P{g[a]:.2f}-P{g[b - 1]:.2f}" for a, b in zip(ch[:-1], ch[1:]) if fh[a]) or "never"})
for p in (90, 95, 97, 99):
    f_, h_, d_ = Q(Xf, Ff, F0f, p), Q(Xh, Fh, F0h, p), Q(Xd, Fd, F0d, p)
    nums.append({"item": f"P{p}: Fat-tree / HyperX / Dragonfly+ (bytes; ratio FT/HX, FT/DF+)",
                 "value": f"{f_:.3g} / {h_:.3g} / {d_:.3g} ({f_ / h_:.2f}x, {f_ / d_:.2f}x)"})
pd.DataFrame(nums).to_csv(W / "fig08hbi_numbers.csv", index=False)

# ---------------- layout check: inset and legend must not cover a curve ----------------
lx0, lx1 = np.log10(xl), np.log10(xr)
rel2x = lambda r: 10 ** (lx0 + r * (lx1 - lx0))
ymax_axis = 100 * 1.03                                         # enlarge y limits={upper, value=0.03}
inset_top_cdf = (IN_Y0 + IN_H) * ymax_axis
low = min(float(F_at(*curves[t][:2], curves[t][2], np.array([rel2x(IN_X0)]))[0]) for t in curves)
assert low > inset_top_cdf + 2, f"a curve passes under the inset: min CDF {low:.1f}% at its left edge"
low_leg = min(float(F_at(*curves[t][:2], curves[t][2], np.array([rel2x(LEG_X0)]))[0]) for t in curves)
assert low_leg > LEG_TOP * ymax_axis + 2, f"a curve passes through the legend: min CDF {low_leg:.1f}%"
p95 = min(Q(*curves[t][:2], curves[t][2], 95) for t in curves)
ZX0, ZX1, ZY0, ZY1 = 10 ** np.floor(np.log10(p95)), 10 ** np.ceil(np.log10(xr / 2)), 95, 100

# ---------------- TikZ ----------------
main, inset = [], []
for topo, short, pref, c, mk, *_ in TOPOS:
    curve = (rf"\addplot[{c}, thick, const plot, forget plot] table[col sep=comma, x=load, y=cdf] {{Plots/fig08hbi_{short}.csv}};" + "\n"
             rf"\addplot[only marks, mark={mk}, {c}, forget plot] table[col sep=comma, x=load, y=cdf] {{Plots/fig08hbi_{short}_marks.csv}};")
    main.append(rf"\addlegendimage{{{c}, thick, mark={mk}}} \addlegendentry{{{LABEL[topo]}}}" + "\n" + curve)
    inset.append(curve)
idle = ", ".join(f"{LABEL[t]} {curves[t][2]:.1f}%" for t in curves)
tex = pgf.header("Fig. 8 - edge-load CDF under ECMP over the network links plus one link per HBI (all bytes exchanged inside\n"
                 "the HBI), mean of the 55 per-workload CDFs, 1024 GPUs, with a P95-P100 zoom.\n"
                 f"Each curve starts at its idle-link share (load 0 is off the log axis): {idle}.")
tex += (rf"""\begin{{tikzpicture}}
\begin{{axis}}[name=main, width=14cm, height=6.4cm, xmode=log, xmin={xl:.6g}, xmax={xr:.6g}, ymin=0, ymax=100,
  ytick distance=10, enlarge y limits={{upper, value=0.03}},
  xlabel={{Edge load (bytes in matrix window)}}, ylabel={{CDF (\%)}}, title={{{TITLE}}},
  grid=both, grid style={{dashed, line width=0.25pt}},
  legend columns=3, legend cell align=left,
  legend style={{at={{(0.975,0.03)}}, anchor=south east, font=\footnotesize, /tikz/every even column/.append style={{column sep=0.3cm}}}}]
""" + "\n".join(main) + "\n"
        + rf"""\draw[black!55, dashed, line width=0.5pt] (axis cs:{ZX0:.6g},{ZY0}) rectangle (axis cs:{ZX1:.6g},{ZY1});
\coordinate (zoomSW) at (rel axis cs:{IN_X0},{IN_Y0});
\end{{axis}}
\begin{{axis}}[at={{(zoomSW)}}, anchor=south west, scale only axis, width=5.2cm, height=2.0cm,
  xmode=log, xmin={ZX0:.6g}, xmax={ZX1:.6g}, ymin={ZY0}, ymax={ZY1}, ytick={{95,96,...,100}},
  tick label style={{font=\scriptsize}}, axis background/.style={{fill=white}},
  grid=both, grid style={{dashed, line width=0.2pt}}, title={{P95--P100}}, title style={{font=\scriptsize, yshift=-1.5ex}}]
""" + "\n".join(inset) + "\n\\end{axis}\n\\end{tikzpicture}\n")
(W / "fig08hbi_one_link_per_hbi.tex").write_text(tex, encoding="utf-8")

# ---------------- PNG (same layout) ----------------
fig = plt.figure(figsize=(14, 6.4))
ax = fig.add_axes([0.07, 0.12, 0.9, 0.8])
axi = ax.inset_axes([IN_X0, IN_Y0, IN_W, IN_H])
for topo, short, pref, c, mk, pmk, hexc in TOPOS:
    X, F, F0 = curves[topo]
    x, y = np.concatenate([[xl], X]), np.concatenate([[F0], F])
    m = marker_indices(x)
    ax.step(x, y, where="post", color=hexc, linewidth=2, label=LABEL[topo], marker=pmk, markersize=6, markevery=m)
    axi.step(x, y, where="post", color=hexc, linewidth=1.5, marker=pmk, markersize=4, markevery=m)
ax.set_xscale("log"); ax.set_xlim(xl, xr); ax.set_ylim(0, ymax_axis)
ax.set_xlabel("Edge load (bytes in matrix window)", fontsize=16); ax.set_ylabel("CDF (%)", fontsize=16)
ax.set_title(TITLE, fontsize=16); ax.grid(True, which="both", linestyle="--", linewidth=0.5)
ax.legend(fontsize=12, loc="lower right", ncol=3)
ax.add_patch(plt.Rectangle((ZX0, ZY0), ZX1 - ZX0, ZY1 - ZY0, fill=False, ls="--", lw=0.8, ec="0.45"))
axi.set_xscale("log"); axi.set_xlim(ZX0, ZX1); axi.set_ylim(ZY0, ZY1); axi.set_title("P95-P100", fontsize=10)
axi.grid(True, which="both", linestyle="--", linewidth=0.4); axi.tick_params(labelsize=9)
fig.savefig(W / "fig08hbi_one_link_per_hbi.png", dpi=200); plt.close(fig)
print(pd.DataFrame(nums).to_string(index=False))
