"""
Section 6 figures and Table 2 for each single relay rule, from the cache of s05a_sec6_compute.py
(supplementary to the paper's Section 6 figures, which s05d_sec6_total_pxn.py makes).

  Fig. 11   worst single failure, Fat-tree, 128 GPUs, strict no-relay (maxnoit)              -> PNG (heatmap)
  Fig. 12   worst-case hop increase per pair, 3 topologies, 128 GPUs, per rule               -> PNG (heatmaps)
  Fig. 13   avg change in hop count under a uniformly random single failure, (a) 128 / (b) 1024 GPUs,
            per rule; y = % of ordered GPU pairs; separate "unreach." bar; the 0 bar is in the CSV only
            -> PNG + TikZ + CSV
  Table 2   traffic share of the worst-case hop increase (1, 2, 3, ...) for the four real 128-GPU matrices,
            per rule                                                                           -> CSV + .tex
Rules: noit (the paper's rule for Dragonfly+ and HyperX), pxn_noit (PXN + noit fallback), pxn (pure sender-side PXN).

Repo functions used: Heatmaps.plot._render (heatmap style of Figs. 11-12),
Workload_Analysis.transport_hop_change (WORKLOADS, TM_DIR, load_traffic).
Usage:  python -B s05c_sec6_render.py
Writes: outputs/work/sec6/  (figures, CSVs, tables, numbers.csv)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
from Heatmaps.plot import _render  # noqa: E402
from Workload_Analysis.transport_hop_change import WORKLOADS, TM_DIR, load_traffic  # noqa: E402

OUT = P.work_dir("sec6")
CACHE = P.CACHE / "sec6"
RULES = {"noit": "no GPU relay (noit)", "pxn_noit": "PXN + noit fallback", "pxn": "PXN (sender side)"}
TOPOS = [("fat_tree", "Fat-tree"), ("dragonfly_plus", "Dragonfly+"), ("hyperx", "HyperX")]
WL_LABEL = {"G13B_SP_tp8_pp2_128gpu_matrix.csv": "GPT 13B, $PP=2$", "G13B_tp8_pp4_128gpu_matrix.csv": "GPT 13B, $PP=4$",
            "G175B_tp8_pp8_128gpu_matrix.csv": "GPT 175B, $PP=8$", "L65B_tp8_pp4_128gpu_matrix.csv": "Llama 65B, $PP=4$"}
numbers = []


def load(name, n):
    f = CACHE / f"{name}_n{n}.npz"
    if not f.exists():
        raise SystemExit(f"missing {f}: run s05a_sec6_compute.py {name} {n}")
    return np.load(f)


# ---- Fig. 11: Fat-tree worst single failure, no relay at all --------------------------------------------
z = load(TOPOS[0][0], 128)
_render(z["maxnoit_max"], OUT / "fig11_fat_tree_maxfail_norelay.png", title="")
pd.DataFrame(z["maxnoit_max"]).to_csv(OUT / "fig11_fat_tree_maxfail_norelay.csv", index=False)
numbers.append({"item": "Fig 11: GPU pairs (ordered) disconnected by some single failure, no relay",
                "value": int(np.isnan(z["maxnoit_max"]).sum())})

# ---- Fig. 12: worst-case increase per pair, per rule -----------------------------------------------------
D = {}
for rule in RULES:
    for name, label in TOPOS:
        z = load(name, 128)
        d = z[f"{rule}_max"] - z[f"{rule}_base"]
        D[(rule, label)] = d
        _render(d, OUT / f"fig12_{name}_{rule}.png", title="", cbar_label="hop count increase")
        pd.DataFrame(d).to_csv(OUT / f"fig12_{name}_{rule}.csv", index=False)
        fin = d[np.isfinite(d)]
        numbers.append({"item": f"Fig 12 {label} {rule}: max worst-case increase", "value": float(fin.max()) if fin.size else None})
        numbers.append({"item": f"Fig 12 {label} {rule}: ordered pairs disconnected by some single failure",
                        "value": int(np.isnan(d).sum())})

# ---- Fig. 13: average change in hop count -----------------------------------------------------------------


def hist(name, n, rule):
    z = load(name, n)
    denom = int(z["units"]) * n * (n - 1)
    h = {int(k): 100.0 * c / denom for k, c in zip(z[f"{rule}_hist_keys"], z[f"{rule}_hist_counts"])}
    return h, 100.0 * int(z[f"{rule}_unreachable"]) / denom


for n, sub in ((128, "a"), (1024, "b")):
    for rule in RULES:
        per = {label: hist(name, n, rule) for name, label in TOPOS if (CACHE / f"{name}_n{n}.npz").exists()}
        if len(per) < 3:
            print(f"Fig 13({sub}) {rule}: cache incomplete, skipped"); continue
        keys = sorted({k for h, _ in per.values() for k in h})
        any_unr = any(u > 0 for _, u in per.values())
        rows = []
        if any_unr:
            rows.append({"change": "unreach.", **{lab: u for lab, (h, u) in per.items()}})
        for k in keys:
            rows.append({"change": (f"+{k}" if k > 0 else str(k)), **{lab: h.get(k, 0.0) for lab, (h, u) in per.items()}})
        tab = pd.DataFrame(rows)
        name = f"fig13{sub}_{rule}"
        tab.to_csv(OUT / f"{name}_with_zero.csv", index=False, float_format="%.10g")
        plot_tab = tab[tab.change != "0"].reset_index(drop=True)
        plot_tab.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
        for lab in per:
            numbers.append({"item": f"Fig 13({sub}) {lab} {rule}: % pairs unchanged / unreachable",
                            "value": f"{per[lab][0].get(0, 0.0):.4f} / {per[lab][1]:.4f}"})
        # PNG
        cats = list(plot_tab.change)
        x = np.arange(len(cats)); w = 0.8 / 3
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = {"Fat-tree": "#1f77b4", "Dragonfly+": "#d62728", "HyperX": "#a0785a"}
        for i, (lab, _) in enumerate([(l, 0) for _, l in TOPOS]):
            ax.bar(x + (i - 1) * w, plot_tab[lab], w, label=lab, color=colors[lab], alpha=0.55, edgecolor=colors[lab])
        ax.set_xticks(x); ax.set_xticklabels(cats)
        ax.set_xlabel("change in hop count"); ax.set_ylabel("percentage of node pairs (%)")
        ax.set_title(f"{n} GPUs, {RULES[rule]}")
        ax.grid(axis="y", ls=":", lw=0.5); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)
        # TikZ
        tex = pgf.header(f"Fig. 13({sub}) - {n} GPUs, rule: {RULES[rule]}.\n"
                         "y = % of ordered GPU pairs, averaged over all single-link failures; the 0 bar is dropped\n"
                         f"(see {name}_with_zero.csv); 'unreach.' = pairs disconnected by the failure.")
        tex += pgf.grouped_bar(f"Plots/{name}.csv", "change", cats,
                               [(lab, lab, pgf.FIG13_STYLE[lab]) for _, lab in TOPOS],
                               xlabel="change in hop count", ylabel="percentage of node pairs (\\%)")
        (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")

# ---- Table 2 -------------------------------------------------------------------------------------------------
for rule in RULES:
    recs = []
    for wl in WORKLOADS:
        T = load_traffic(TM_DIR / wl)
        tot = T.sum()
        for _, label in TOPOS:
            d = D[(rule, label)]
            rec = {"workload": wl, "topology": label, "unreachable": T[np.isnan(d)].sum() / tot}
            for k in sorted(set(np.unique(d[np.isfinite(d)]).astype(int)) | {1, 2, 3}):
                rec[f"delta_{k}"] = T[d == k].sum() / tot
            recs.append(rec)
    tab = pd.DataFrame(recs).fillna(0.0)
    tab.to_csv(OUT / f"table2_{rule}.csv", index=False, float_format="%.10g")
    lines = [r"% Table 2 rows, rule: " + RULES[rule] + ".",
             r"% Cell = traffic share at worst-case hop increase (1, 2, 3); extra categories are listed when nonzero.",
             r"\begin{tabular}{l|ccc}", r"\hline", r" & Fat-tree & Dragonfly+ & HyperX \\", r"\hline"]
    for wl in WORKLOADS:
        cells = []
        for _, label in TOPOS:
            r = tab[(tab.workload == wl) & (tab.topology == label)].iloc[0]
            trip = ", ".join(f"{np.floor(r[f'delta_{k}'] * 1000) / 1000:g}" for k in (1, 2, 3))
            extra = [f"{c.replace('delta_', '+')}: {np.floor(r[c] * 1000) / 1000:g}" for c in tab.columns
                     if c.startswith("delta_") and c not in ("delta_1", "delta_2", "delta_3") and r[c] > 0]
            if r["unreachable"] > 0:
                extra.append(f"unreach.: {np.floor(r['unreachable'] * 1000) / 1000:g}")
            cells.append(f"({trip})" + (f"; {', '.join(extra)}" if extra else ""))
        lines.append(f"{WL_LABEL[wl]} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / f"table2_{rule}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

pd.DataFrame(numbers).to_csv(OUT / "sec6_numbers.csv", index=False)
print(f"sec6 rendered -> {OUT}")
