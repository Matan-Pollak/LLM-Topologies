"""
Seed-averaging for the stochastic scenarios (random, concurrent_random).

A single random placement is one draw; its derived metrics are noisy. This runs each
stochastic scenario over N_SEEDS placements and averages every derived value, reporting
mean +/- std so sampling uncertainty is explicit. Deterministic scenarios are shown once
(no seed dependence) as reference.

Per topology, for each of {single, concurrent} it produces three figures for the
seed-averaged stochastic scenario (mean line + log-safe +/-1 std band + P95-100 tail
zoom inset), overlaid on the deterministic references:
  - <topo>_<group>_percentiles.png : edge-load percentiles (loaded links)
  - <topo>_<group>_cdf.png          : edge-load CDF (loaded links)
  - <topo>_<group>_delay.png        : per-pair delay percentiles

Plus seed_averaged_metrics.csv (mean+std of the summary metrics).

Note: latency heatmaps are placement-independent (topology-only), so they are not
seed-dependent and are not averaged.

Run:  python seed_average.py
Outputs: edge_load_comparisons/placement_study/seed_averaged/
"""
from __future__ import annotations

from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import placement as P
import run_placement_study as R
import run_placement_overhead as O
from assign_and_plot import (
    assign_od_to_edges_shortest,
    annotate_graph_with_loads,
    _single_source_shortest_path_length_no_gpu_transit,
)

N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
# If True, skip all routing and re-plot straight from seed_averaged_full.csv (instant).
# Set this when you only change plotting/styling, not the computation.
REPLOT_FROM_CSV = False
FULL_CSV_NAME = "seed_averaged_full.csv"
# Scalar (per-scenario) metrics stored in the full CSV alongside the percentile curves.
SCALARS = ("overhead", "max", "n_hot", "n_light", "n_loaded")
# Dense percentile grid, refined in the tail for the zoom inset.
PCTS = np.array([10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 90, 92, 94,
                 95, 96, 97, 98, 99, 99.5, 100], dtype=float)
SUMMARY_PCTS = [10, 25, 50, 75, 90, 95, 99, 100]   # kept in the CSV
HOT, LIGHT = 1e11, 1e8
BW = R.BANDWIDTH_BYTES_PER_SEC
OUT = R.OUT_ROOT / "seed_averaged"

HOPKEY = {"Fat Tree": "fat tree", "HyperX": "HyperX", "Dragonfly+": "DragonFly+"}
COLORS = {"near": "#1f77b4", "far": "#2ca02c", "dispersed": "#9467bd", "random": "#d62728",
          "concurrent_separate": "#1f77b4", "concurrent_interleaved": "#2ca02c",
          "concurrent_dispersed": "#9467bd", "concurrent_random": "#d62728"}
GROUPS = {
    "single": {"refs": ["near", "far", "dispersed"], "stoch": "random"},
    "concurrent": {"refs": ["concurrent_separate", "concurrent_interleaved",
                            "concurrent_dispersed"], "stoch": "concurrent_random"},
}


# --------------------------------------------------------------------------------------
# Per-placement derived quantities
# --------------------------------------------------------------------------------------

def _job_ods(kind, seed):
    """Return (embedded_OD, [(job_od, ids), ...])."""
    small = R._load_job_od(R.SMALL_JOB_WORKLOAD)
    if kind in ("near", "far", "dispersed", "random"):
        ids = P.make_placement(kind, R.SMALL_JOB_SIZE, R.FABRIC_SIZE, seed=seed)
        return P.embed_od(small, ids, R.FABRIC_SIZE), [(small, ids)]
    large = R._load_job_od(R.LARGE_JOB_WORKLOAD)
    ck = kind.replace("concurrent_", "")
    idsL, idsS = P.concurrent_placements(ck, R.LARGE_JOB_SIZE, R.SMALL_JOB_SIZE,
                                         R.FABRIC_SIZE, seed=seed)
    return P.combine_jobs([(large, idsL), (small, idsS)], R.FABRIC_SIZE), [(large, idsL), (small, idsS)]


def _route_loads(base, od):
    G = deepcopy(base)
    el = assign_od_to_edges_shortest(G, od, weight="weight", split_equal_shortest=True,
                                     num_endpoints=R.FABRIC_SIZE)
    annotate_graph_with_loads(G, el, capacity=None)
    return np.array([l for l in el.values() if l > 0], dtype=float)


def _pair_delays(base, od):
    """Per-(i->j) delay = bytes * hops / bandwidth (capacity=None => no contention)."""
    coo = od.tocoo()
    delays = []
    dist_cache = {}
    for i, j, b in zip(coo.row, coo.col, coo.data):
        if b <= 0 or i == j:
            continue
        i = int(i)
        if i not in dist_cache:
            dist_cache[i] = _single_source_shortest_path_length_no_gpu_transit(
                base, i, num_endpoints=R.FABRIC_SIZE)
        d = dist_cache[i].get(int(j))
        if d is not None:
            delays.append(float(b) * d / BW)
    return np.array(delays, dtype=float)


def _derived(base, od, jobs, hop):
    """All derived values for one placement on one topology."""
    L = _route_loads(base, od)
    D = _pair_delays(base, od)
    out = {"load_pct": np.percentile(L, PCTS),
           "delay_pct": np.percentile(D, PCTS) if D.size else np.full(PCTS.shape, np.nan),
           "overhead": float(sum(O.job_overhead(o, i, hop) for o, i in jobs)),
           "max": float(L.max()), "n_hot": int((L > HOT).sum()),
           "n_light": int((L < LIGHT).sum()), "n_loaded": int(L.size)}
    return out


def _aggregate(kind, base, hop):
    per = [_derived(base, *_job_ods(kind, s), hop) for s in SEEDS]
    keys_arr = ("load_pct", "delay_pct")
    keys_sca = ("overhead", "max", "n_hot", "n_light", "n_loaded")
    mean = {k: np.nanmean([d[k] for d in per], axis=0) for k in keys_arr}
    std = {k: np.nanstd([d[k] for d in per], axis=0) for k in keys_arr}
    for k in keys_sca:
        mean[k] = float(np.mean([d[k] for d in per]))
        std[k] = float(np.std([d[k] for d in per]))
    return mean, std


# --------------------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------------------

def _band(mu, sd):
    """Log-safe +/-1 std bounds: true sigma where positive, geometric fallback otherwise."""
    mu = np.asarray(mu, float); sd = np.asarray(sd, float)
    upper = mu + sd
    lower = np.where(mu - sd > 0, mu - sd, mu * mu / (mu + sd + 1e-30))
    return np.maximum(lower, 1e-30), upper


# Distinct filled marker shape per series (so curves are legible without relying on color).
MARKERS = {"near": "o", "far": "s", "dispersed": "^", "random": "D",
           "concurrent_separate": "o", "concurrent_interleaved": "s",
           "concurrent_dispersed": "^", "concurrent_random": "D"}
CDF_YTICKS = [0, 20, 40, 60, 80, 95, 100]
PCT_YTICKS = list(range(0, 101, 5))
MARKEVERY, MS = 2, 7


def _pct_plot(topo, gname, refs_det, mean, std, stoch, *, valkey, mult,
              xlabel, ylabel, yticks, fname, title):
    """Cumulative percentage (PCTS) on the Y-axis, metric value on the X-axis (log).
    Distinct marker shape per series, +/-1 std horizontal band on the stochastic mean,
    and a P95-100 top-tail zoom inset (outside the axes, right)."""
    def draw(a, tail=False):
        for r, m in refs_det.items():
            a.plot(m[valkey] * mult, PCTS, "-", marker=MARKERS[r], markevery=MARKEVERY, ms=MS,
                   color=COLORS[r], lw=1.6, markeredgecolor="white", markeredgewidth=0.5,
                   label=None if tail else r)
        lo, hi = _band(mean[valkey] * mult, std[valkey] * mult)
        a.fill_betweenx(PCTS, lo, hi, color=COLORS[stoch], alpha=0.22, label=None if tail else "std")
        a.plot(mean[valkey] * mult, PCTS, "-", marker=MARKERS[stoch], markevery=MARKEVERY, ms=MS,
               color=COLORS[stoch], lw=1.6, markeredgecolor="white", markeredgewidth=0.5,
               label=None if tail else f"{stoch} (mean)")
    fig, ax = plt.subplots(figsize=(10, 6))
    draw(ax)
    ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_ylim(-1, 101); ax.set_yticks(yticks)
    ax.set_title(title)
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.6)
    ax.legend(loc="lower right", fontsize=9)
    # P95-100 tail zoom, outside axes (right); diagonal x labels (narrow log window crowds).
    axin = ax.inset_axes([1.03, 0.55, 0.26, 0.40])
    draw(axin, tail=True)
    axin.set_ylim(95, 100.3); axin.set_xscale("log")
    tailx = np.concatenate([(m[valkey] * mult)[PCTS >= 95] for m in refs_det.values()]
                           + [(mean[valkey] * mult)[PCTS >= 95]])
    tailx = tailx[tailx > 0]
    if tailx.size:
        axin.set_xlim(tailx.min() * 0.7, tailx.max() * 1.5)
    axin.set_title("top tail (P95-100)", fontsize=8); axin.tick_params(labelsize=7)
    axin.tick_params(axis="x", which="both", labelrotation=40)
    axin.grid(True, which="both", ls="--", lw=0.3, alpha=0.5)
    ax.indicate_inset_zoom(axin, edgecolor="gray")
    fig.savefig(OUT / fname, dpi=180, bbox_inches="tight"); plt.close(fig)


def _plot_cdf(topo, gname, refs_det, mean, std, stoch):
    safe = topo.replace(" ", "_").replace("+", "plus")
    _pct_plot(topo, gname, refs_det, mean, std, stoch, valkey="load_pct", mult=1.0,
              xlabel="Edge load (bytes in matrix window)", ylabel="CDF (%)", yticks=CDF_YTICKS,
              fname=f"{safe}_{gname}_cdf.png",
              title=f"{topo} - {gname} edge-load CDF ({stoch} averaged)")


def _plot_delay(topo, gname, refs_det, mean, std, stoch):
    safe = topo.replace(" ", "_").replace("+", "plus")
    _pct_plot(topo, gname, refs_det, mean, std, stoch, valkey="delay_pct", mult=1000.0,
              xlabel="Delay (ms)", ylabel="CDF (%)", yticks=PCT_YTICKS,
              fname=f"{safe}_{gname}_delay.png",
              title=f"{topo} - {gname} delay percentiles ({stoch} averaged)")


# --------------------------------------------------------------------------------------

def compute_all():
    """Route/aggregate everything (the expensive part) -> {(topo,gname): payload}."""
    fabrics = R.build_fixed_fabrics()
    data = {}
    for topo, base in fabrics.items():
        hop = O.HOP_FUNCS[HOPKEY[topo]]
        for gname, g in GROUPS.items():
            refs_det = {r: _derived(base, *_job_ods(r, 0), hop) for r in g["refs"]}
            mean, std = _aggregate(g["stoch"], base, hop)
            data[(topo, gname)] = {"refs": refs_det, "mean": mean, "std": std,
                                   "stoch": g["stoch"]}
    return data


def save_full_csv(data):
    """Write EVERY derived value (dense load+delay percentiles mean/std, plus scalars)
    to one long-format CSV so plots can be regenerated without any recomputation."""
    recs = []
    for (topo, gname), d in data.items():
        entries = [(scen, m, {"load_pct": np.zeros_like(PCTS), "delay_pct": np.zeros_like(PCTS),
                              **{k: 0.0 for k in SCALARS}}, 1)
                   for scen, m in d["refs"].items()]
        entries.append((d["stoch"], d["mean"], d["std"], N_SEEDS))
        for scen, m, s, seeds in entries:
            for k, p in enumerate(PCTS):
                rec = {"topology": topo, "group": gname, "scenario": scen, "seeds": seeds,
                       "percentile": p,
                       "load_mean": float(m["load_pct"][k]), "load_std": float(s["load_pct"][k]),
                       "delay_mean": float(m["delay_pct"][k]), "delay_std": float(s["delay_pct"][k])}
                for sc in SCALARS:
                    rec[f"{sc}_mean"] = float(m[sc]); rec[f"{sc}_std"] = float(s[sc])
                recs.append(rec)
    path = OUT / FULL_CSV_NAME
    pd.DataFrame(recs).to_csv(path, index=False)
    print(f"Saved all derived values -> {path}  ({len(recs)} rows)")


def load_full_csv():
    """Reconstruct the plotting `data` dict from seed_averaged_full.csv (no routing)."""
    df = pd.read_csv(OUT / FULL_CSV_NAME)
    data = {}
    for (topo, gname), grp in df.groupby(["topology", "group"]):
        stoch = GROUPS[gname]["stoch"]
        refs, mean, std = {}, None, None
        for scen, sub in grp.groupby("scenario"):
            sub = sub.sort_values("percentile")   # PCTS is ascending, so this restores order
            m = {"load_pct": sub["load_mean"].to_numpy(), "delay_pct": sub["delay_mean"].to_numpy(),
                 **{sc: float(sub[f"{sc}_mean"].iloc[0]) for sc in SCALARS}}
            if scen == stoch:
                mean = m
                std = {"load_pct": sub["load_std"].to_numpy(), "delay_pct": sub["delay_std"].to_numpy(),
                       **{sc: float(sub[f"{sc}_std"].iloc[0]) for sc in SCALARS}}
            else:
                refs[scen] = m
        data[(topo, gname)] = {"refs": refs, "mean": mean, "std": std, "stoch": stoch}
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if REPLOT_FROM_CSV and (OUT / FULL_CSV_NAME).exists():
        print(f"Re-plotting from {OUT / FULL_CSV_NAME} (no routing).")
        data = load_full_csv()
    else:
        data = compute_all()
        save_full_csv(data)

    rows = []
    for (topo, gname), d in data.items():
        refs_det, mean, std, stoch = d["refs"], d["mean"], d["std"], d["stoch"]
        _plot_cdf(topo, gname, refs_det, mean, std, stoch)
        _plot_delay(topo, gname, refs_det, mean, std, stoch)

        # summary CSV rows (deterministic refs: std 0)
        def prow(scen, m, s, seeds):
            row = {"topology": topo, "scenario": scen, "seeds": seeds,
                   "overhead_mean": m["overhead"], "overhead_std": s["overhead"],
                   "max_mean": m["max"], "max_std": s["max"],
                   "n_hot_mean": m["n_hot"], "n_hot_std": s["n_hot"]}
            for p in SUMMARY_PCTS:
                idx = int(np.where(PCTS == (100 if p == 100 else p))[0][0]) if p in PCTS else None
                row[f"p{p}_mean"] = float(m["load_pct"][idx]) if idx is not None else np.nan
                row[f"p{p}_std"] = float(s["load_pct"][idx]) if idx is not None else 0.0
            return row
        for r, m in refs_det.items():
            zero = {k: 0.0 for k in ("overhead", "max", "n_hot")}
            zero["load_pct"] = np.zeros_like(PCTS)
            rows.append(prow(r, m, zero, 1))
        rows.append(prow(stoch, mean, std, N_SEEDS))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seed_averaged_metrics.csv", index=False)
    print(f"\nSeed-averaged stochastic scenarios (N={N_SEEDS}); mean +/- std:\n")
    topos = list(dict.fromkeys(t for (t, _gn) in data.keys()))
    for topo in topos:
        for stoch in ("random", "concurrent_random"):
            r = df[(df.topology == topo) & (df.scenario == stoch)].iloc[0]
            cv = 100 * r["max_std"] / r["max_mean"] if r["max_mean"] else 0
            print(f"{topo:11s} {stoch:17s} overhead={r['overhead_mean']:.3e}+/-{r['overhead_std']:.1e}  "
                  f"max={r['max_mean']:.3e}+/-{r['max_std']:.1e} (cv={cv:.0f}%)  "
                  f"n_hot={r['n_hot_mean']:.1f}+/-{r['n_hot_std']:.1f}")
    print(f"\nSaved 12 plots (cdf/delay x 3 topos x 2 groups) + CSV to {OUT}")


if __name__ == "__main__":
    main()
