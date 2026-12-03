"""
Section 6 as in the paper: the Fat-tree under "total PXN" and Dragonfly+ and HyperX under noit (s05a).
Fig. 11 shows the strict (no relay) worst-case increase.

  total PXN   any GPU may relay, as often as needed: every pair takes its shortest path in the full graph (GPUs are
              ordinary nodes), with and without the failure. For Dragonfly+ and HyperX this gives the same worst case
              as noit (check 3 below), so the paper applies it to the Fat-tree only.

  Fig. 11     Fat-tree, 128 GPUs, strict no relay (s05a rule maxnoit): worst-case hop-count increase per ordered pair
              over every failure unit; NaN (black) = disconnected by some unit              -> PNG + CSV
  Fig. 12(a)  Fat-tree, 128 GPUs, total PXN: worst-case increase per pair                  -> PNG + CSV
              (Figs. 12(b), 12(c) are s05c's fig12_dragonfly_plus_noit / fig12_hyperx_noit)
  Fig. 13     (a) 128 / (b) 1024 GPUs: change in hop count under a uniformly random single failure, Fat-tree total PXN,
              Dragonfly+ and HyperX noit; y = % of ordered GPU pairs; 'unreach.' = pairs the failure disconnects;
              the 0 bar is in the _with_zero CSV only (the paper plots the same values as fractions) -> PNG + TikZ + CSV
  Table 2     traffic share of the worst-case increase for the four 128-GPU matrices: Fat-tree column total PXN,
              Dragonfly+ / HyperX columns noit; cells truncated to three decimals                    -> CSV + .tex

Failure units and counting as s05a: Heatmaps.plot._failure_units(T, "all") (one unit per HBI cluster, whose 28 links
fail together; every other edge once); change = after - before over ordered pairs s != t, summed over units, divided by
units * n(n-1).

Built-in checks (a failed check stops the run):
  1. this step's unit list and counting, applied to the Section 6 engine's own noit distances, reproduce s05a's cached
     Fat-tree noit histogram at 128 GPUs exactly;
  2. the total-PXN worst case at 128 GPUs equals an independent implementation (networkx BFS, its own unit list);
  3. Dragonfly+ and HyperX, 128 GPUs: the total-PXN worst case equals the noit worst case of s05a.

Usage:  python -B s05d_sec6_total_pxn.py
Reads:  outputs/cache/sec6/<topology>_n<n>.npz (s05a), abstract_topology_analysis/transportation_matrices/ (Table 2)
Writes: outputs/work/sec6/  fig11_fat_tree_strict_delta.{png,csv}, fig12_fat_tree_total_pxn.{png,csv},
        fig13{a,b}_paper.{csv,tex,png} (+ _with_zero.csv), table2_paper.{csv,tex}, sec6_paper_numbers.csv
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import shortest_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
from paperlib.instances import sec6_topology  # noqa: E402
from Heatmaps.fast_distance import distance_matrix_fast  # noqa: E402
from Heatmaps.plot import _failure_units, _render  # noqa: E402
from Workload_Analysis.transport_hop_change import WORKLOADS, TM_DIR, load_traffic  # noqa: E402

OUT = P.work_dir("sec6")
CACHE = P.CACHE / "sec6"
LABELS = ("Fat-tree", "Dragonfly+", "HyperX")
CATS = ["unreach.", "-1", "+1", "+2", "+3"]          # the paper's Fig. 13 categories (both panels)
WL_LABEL = {"G13B_SP_tp8_pp2_128gpu_matrix.csv": "GPT 13B, $PP=2$", "G13B_tp8_pp4_128gpu_matrix.csv": "GPT 13B, $PP=4$",
            "G175B_tp8_pp8_128gpu_matrix.csv": "GPT 175B, $PP=8$", "L65B_tp8_pp4_128gpu_matrix.csv": "Llama 65B, $PP=4$"}
numbers = []


def note(item, value):
    numbers.append({"item": item, "value": value})
    print(f"{item}: {value}")


def cache(name, n):
    f = CACHE / f"{name}_n{n}.npz"
    if not f.exists():
        raise SystemExit(f"missing {f}: run s05a_sec6_compute.py {name} {n}")
    return np.load(f)


def setup(name, n):
    T = sec6_topology(name, n)
    assert sorted(T.servers) == list(range(n)), "server ids must be 0..n-1"
    for s in T.servers:
        assert T.nodes[s].meta_dict["cluster"] == s // 8, "HBI cluster c must be ids 8c..8c+7"
    nodes = sorted(T.graph.nodes)
    assert nodes[:n] == list(range(n)), "GPU ids must be 0..n-1"
    idx = {v: i for i, v in enumerate(nodes)}
    E = np.array([(idx[a], idx[b]) for a, b in T.graph.edges], dtype=np.int64)
    units = list(zip(*_failure_units(T, "all")))
    return T, len(nodes), idx, E, units


def unit_mask(E, idx, unit, n):
    """Edges kept when this failure unit fails: an 'intra' unit removes all 28 links of its HBI cluster."""
    (a, b), tag = unit
    keep = np.ones(len(E), dtype=bool)
    if tag == "intra":
        both = (E[:, 0] < n) & (E[:, 1] < n)
        keep &= ~(both & (E[:, 0] // 8 == a // 8) & (E[:, 1] // 8 == a // 8))
        assert keep.sum() == len(E) - 28
    else:
        ia, ib = idx[a], idx[b]
        keep &= ~(((E[:, 0] == ia) & (E[:, 1] == ib)) | ((E[:, 0] == ib) & (E[:, 1] == ia)))
        assert keep.sum() == len(E) - 1
    return keep


def dist(nV, E, keep, n):
    """GPU-to-GPU hop counts in the full graph (any node may relay); inf = disconnected."""
    e = E[keep]
    A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nV, nV))
    return shortest_path(A, method="D", directed=False, unweighted=True, indices=np.arange(n))[:, :n]


def total_pxn(name, n):
    """Histogram of changes (summed over units), unreachable count, and (n = 128) the worst case per pair."""
    t0 = time.time()
    T, nV, idx, E, units = setup(name, n)
    off = ~np.eye(n, dtype=bool)
    base = dist(nV, E, np.ones(len(E), dtype=bool), n)
    hist, unr = {}, 0
    worst, unrmask = np.zeros((n, n)), np.zeros((n, n), dtype=bool)
    for u in units:
        D = dist(nV, E, unit_mask(E, idx, u, n), n)
        d = (D - base)[off]
        inf = ~np.isfinite(d)
        unr += int(inf.sum())
        for v, c in zip(*np.unique(d[~inf].astype(int), return_counts=True)):
            hist[int(v)] = hist.get(int(v), 0) + int(c)
        if n == 128:
            unrmask |= ~np.isfinite(D)
            np.maximum(worst, np.where(np.isfinite(D), D - base, 0.0), out=worst)
    worst[unrmask] = np.nan
    print(f"total PXN {name} n={n}: {len(units)} units, {time.time() - t0:.0f}s, base hop counts "
          f"{dict(zip(*np.unique(base[off], return_counts=True)))}")
    return {"T": T, "units": units, "hist": hist, "unr": unr, "worst": worst if n == 128 else None}


def networkx_worst(name, n):
    """Independent check: worst-case increase with networkx BFS and its own unit list (each HBI cluster's 28 links
    as one unit, every other edge as one unit)."""
    G0 = nx.Graph(sec6_topology(name, n).graph)

    def D(G):
        M = np.full((n, n), np.nan)
        for s in range(n):
            for t, d in nx.single_source_shortest_path_length(G, s).items():
                if isinstance(t, (int, np.integer)) and t < n:
                    M[s, t] = d
        return M
    base = D(G0)
    hbi = [e for e in G0.edges if e[0] < n and e[1] < n]
    units = ([[e for e in hbi if e[0] // 8 == c] for c in range(n // 8)]
             + [[e] for e in G0.edges if not (e[0] < n and e[1] < n)])
    worst, unr = np.zeros((n, n)), np.zeros((n, n), dtype=bool)
    for u in units:
        G = G0.copy()
        G.remove_edges_from(u)
        M = D(G)
        unr |= np.isnan(M)
        worst = np.maximum(worst, np.nan_to_num(M - base, nan=0.0))
    worst[unr] = np.nan
    return worst, len(units)


def same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(np.nan_to_num(a), np.nan_to_num(b))


# ---------------- total PXN, Fat-tree ------------------------------------------------------------------------------
ft128 = total_pxn("fat_tree", 128)
ft1024 = total_pxn("fat_tree", 1024)

# check 1: this step's units and counting on the engine's noit distances = s05a's cached noit histogram (128)
z = cache("fat_tree", 128)
T, units = ft128["T"], ft128["units"]
assert len(units) == int(z["units"]), "unit count differs from s05a"
off = ~np.eye(128, dtype=bool)
nb = distance_matrix_fast(T, [], forbid_server_transit=2)          # s05a's noit baseline (level 2)
nh, nu = {}, 0
for edge, tag in units:
    M = distance_matrix_fast(T, [edge], forbid_server_transit=1 if tag == "s2t" else 2)
    d = (M - nb)[off]
    nan = np.isnan(d)
    nu += int(nan.sum())
    for v, c in zip(*np.unique(d[~nan].astype(int), return_counts=True)):
        nh[int(v)] = nh.get(int(v), 0) + int(c)
ref = {int(k): int(c) for k, c in zip(z["noit_hist_keys"], z["noit_hist_counts"])}
assert nh == ref and nu == int(z["noit_unreachable"]), f"check 1 failed: {nh}/{nu} vs s05a {ref}/{int(z['noit_unreachable'])}"
note("check 1: units and counting reproduce s05a's Fat-tree noit histogram at 128 GPUs", "identical")

# check 2: independent networkx implementation of the total-PXN worst case (128)
nxw, nxu = networkx_worst("fat_tree", 128)
assert nxu == len(units), f"check 2: networkx unit count {nxu} vs {len(units)}"
assert same(nxw, ft128["worst"]), "check 2 failed: total-PXN worst case differs from the networkx implementation"
note("check 2: Fat-tree total-PXN worst case at 128 GPUs equals the networkx implementation", "identical")

# check 3: Dragonfly+ and HyperX, total PXN = noit (worst case, 128)
for name in ("dragonfly_plus", "hyperx"):
    r = total_pxn(name, 128)
    zc = cache(name, 128)
    assert same(r["worst"], zc["noit_max"] - zc["noit_base"]), f"check 3 failed for {name}"
    note(f"check 3: {name} total-PXN worst case at 128 GPUs equals its noit worst case", "identical")

# ---------------- Fig. 11 (strict, no relay) and Fig. 12(a) (total PXN) ----------------------------------------------
d11 = z["maxnoit_max"] - z["maxnoit_base"]
pd.DataFrame(d11).to_csv(OUT / "fig11_fat_tree_strict_delta.csv", index=False)
_render(d11, OUT / "fig11_fat_tree_strict_delta.png", title="", cbar_label="hop count increase")
d12 = ft128["worst"]
pd.DataFrame(d12).to_csv(OUT / "fig12_fat_tree_total_pxn.csv", index=False)
_render(d12, OUT / "fig12_fat_tree_total_pxn.png", title="", cbar_label="hop count increase")
for lab, d in (("Fig 11 (strict)", d11), ("Fig 12(a) (total PXN)", d12)):
    v = d[off]
    note(f"{lab}: worst-case increase -> ordered pairs", str({int(k): int(c) for k, c in zip(*np.unique(v[~np.isnan(v)], return_counts=True))}))
    note(f"{lab}: ordered pairs disconnected by some single failure", int(np.isnan(v).sum()))

# ---------------- Fig. 13 (paper): Fat-tree total PXN, Dragonfly+ / HyperX noit ----------------------------------------


def pct_noit(name, n):
    zc = cache(name, n)
    denom = int(zc["units"]) * n * (n - 1)
    h = {int(k): 100.0 * c / denom for k, c in zip(zc["noit_hist_keys"], zc["noit_hist_counts"])}
    return h, 100.0 * int(zc["noit_unreachable"]) / denom


for n, sub, r in ((128, "a", ft128), (1024, "b", ft1024)):
    denom = len(r["units"]) * n * (n - 1)
    per = {"Fat-tree": ({k: 100.0 * c / denom for k, c in r["hist"].items()}, 100.0 * r["unr"] / denom),
           "Dragonfly+": pct_noit("dragonfly_plus", n), "HyperX": pct_noit("hyperx", n)}
    extra = sorted({k for h, _ in per.values() for k in h} - {-1, 0, 1, 2, 3})
    assert not extra, f"Fig. 13({sub}): categories outside the paper's axis: {extra}"
    rows = [{"change": "unreach.", **{lab: per[lab][1] for lab in LABELS}}]
    for k in (-1, 0, 1, 2, 3):
        rows.append({"change": f"{k:+d}" if k else "0", **{lab: per[lab][0].get(k, 0.0) for lab in LABELS}})
    tab = pd.DataFrame(rows)
    stem = f"fig13{sub}_paper"
    tab.to_csv(OUT / f"{stem}_with_zero.csv", index=False, float_format="%.10g")
    plot_tab = tab[tab.change != "0"].reset_index(drop=True)
    plot_tab.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.10g")
    for lab in LABELS:
        note(f"Fig 13({sub}) {lab}: % of pairs unchanged / unreachable / +1 / +2 / +3",
             " / ".join(f"{v:.6g}" for v in (per[lab][0].get(0, 0.0), per[lab][1], *(per[lab][0].get(k, 0.0) for k in (1, 2, 3)))))
    # PNG
    x = np.arange(len(CATS)); w = 0.8 / 3
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"Fat-tree": "#1f77b4", "Dragonfly+": "#d62728", "HyperX": "#a0785a"}
    for i, lab in enumerate(LABELS):
        ax.bar(x + (i - 1) * w, plot_tab[lab], w, label=lab, color=colors[lab], alpha=0.55, edgecolor=colors[lab])
    ax.set_xticks(x); ax.set_xticklabels(CATS)
    ax.set_xlabel("change in hop count"); ax.set_ylabel("percentage of node pairs (%)")
    ax.set_title(f"{n} GPUs, Fat-tree total PXN, Dragonfly+ / HyperX noit")
    ax.grid(axis="y", ls=":", lw=0.5); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / f"{stem}.png", dpi=200); plt.close(fig)
    # TikZ
    tex = pgf.header(f"Fig. 13({sub}) as in the paper - {n} GPUs: Fat-tree under total PXN, Dragonfly+ and HyperX\n"
                     "under noit. y = % of ordered GPU pairs, averaged over all single-link failures (the paper plots the\n"
                     f"same values as fractions); the 0 bar is dropped (see {stem}_with_zero.csv).")
    tex += pgf.grouped_bar(f"Plots/{stem}.csv", "change", CATS, [(lab, lab, pgf.FIG13_STYLE[lab]) for lab in LABELS],
                           xlabel="change in hop count", ylabel="percentage of node pairs (\\%)")
    (OUT / f"{stem}.tex").write_text(tex, encoding="utf-8")

# ---------------- Table 2 (paper): Fat-tree total PXN, Dragonfly+ / HyperX noit ----------------------------------------
W = {"Fat-tree": d12}
for name, lab in (("dragonfly_plus", "Dragonfly+"), ("hyperx", "HyperX")):
    zc = cache(name, 128)
    W[lab] = zc["noit_max"] - zc["noit_base"]
recs = []
for wl in WORKLOADS:
    S = load_traffic(TM_DIR / wl)
    tot = S.sum()
    for lab in LABELS:
        d = W[lab]
        rec = {"workload": wl, "topology": lab, "rule": "total PXN" if lab == "Fat-tree" else "noit",
               "unreachable": S[np.isnan(d)].sum() / tot}
        for k in (0, 1, 2, 3):
            rec[f"delta_{k}"] = S[d == k].sum() / tot
        assert abs(sum(rec[f"delta_{k}"] for k in (0, 1, 2, 3)) + rec["unreachable"] - 1.0) < 1e-9, (wl, lab)
        recs.append(rec)
t2 = pd.DataFrame(recs)
t2.to_csv(OUT / "table2_paper.csv", index=False, float_format="%.10g")
lines = [r"% Table 2 rows as in the paper: Fat-tree under total PXN, Dragonfly+ and HyperX under noit.",
         r"% Cell = traffic share at worst-case hop increase (1, 2, 3), truncated to three decimals.",
         r"\begin{tabular}{l|ccc}", r"\hline", r" & Fat-tree & Dragonfly+ & HyperX \\", r"\hline"]
for wl in WORKLOADS:
    cells = []
    for lab in LABELS:
        r = t2[(t2.workload == wl) & (t2.topology == lab)].iloc[0]
        assert r["unreachable"] == 0 and r["delta_0"] == 0, (wl, lab, "unexpected unreachable / zero share")
        cells.append("(" + ", ".join(f"{np.floor(r[f'delta_{k}'] * 1000) / 1000:g}" for k in (1, 2, 3)) + ")")
    lines.append(f"{WL_LABEL[wl]} & " + " & ".join(cells) + r" \\")
    note(f"Table 2 {WL_LABEL[wl]}", " | ".join(cells))
lines += [r"\hline", r"\end{tabular}"]
(OUT / "table2_paper.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

pd.DataFrame(numbers).to_csv(OUT / "sec6_paper_numbers.csv", index=False)
print(f"sec6 (paper's rules) -> {OUT}")
