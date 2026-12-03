"""
Tail-latency (P100 delay) grouped bar chart, straight from seed_averaged_full.csv.

X-axis = the four placement schemes; each scheme has one bar per topology (Fat Tree,
HyperX, Dragonfly+). Y-axis = P100 (max) per-pair delay in ms. The stochastic scheme
(random / concurrent_random) carries a +/-1 std error bar from the 20 seeds; deterministic
schemes have std 0 (no visible bar).

No routing - reads the cached full CSV. Run: python plot_tail_latency_bars.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "edge_load_comparisons" / "placement_study" / "seed_averaged"
TOPOS = ["Fat Tree", "HyperX", "Dragonfly+"]
TCOL = {"Fat Tree": "#1f77b4", "HyperX": "#ff7f0e", "Dragonfly+": "#2ca02c"}  # matches the refs
SCHEMES = {
    "single": ["near", "far", "dispersed", "random"],
    "concurrent": ["concurrent_separate", "concurrent_interleaved",
                   "concurrent_dispersed", "concurrent_random"],
}
TAIL_PCTL = 99  # tail percentile plotted (P99; the less-noisy tail metric vs P100/max)


def main():
    df = pd.read_csv(OUT / "seed_averaged_full.csv")
    sel = df[df["percentile"] == TAIL_PCTL]
    ms_col, std_col = f"p{TAIL_PCTL}_delay_ms", f"p{TAIL_PCTL}_delay_std_ms"

    for gname, schemes in SCHEMES.items():
        x = np.arange(len(schemes))
        w = 0.26
        fig, ax = plt.subplots(figsize=(11, 6))
        print(f"\n=== {gname}: P{TAIL_PCTL} delay (ms) ===")
        header = "scheme".ljust(14) + "".join(t.ljust(16) for t in TOPOS)
        print(header)
        records = []
        for i, topo in enumerate(TOPOS):
            means, errs = [], []
            for s in schemes:
                row = sel[(sel.topology == topo) & (sel.scenario == s)].iloc[0]
                m, e = row["delay_mean"] * 1000.0, row["delay_std"] * 1000.0  # s -> ms
                means.append(m)
                errs.append(e)
                records.append({"scheme": s.replace("concurrent_", ""), "topology": topo,
                                ms_col: round(m, 1), std_col: round(e, 1),
                                "hops": round(m / 1484.0, 2)})
            ax.bar(x + (i - 1) * w, means, w, yerr=errs, capsize=5, label=topo,
                   color=TCOL[topo], edgecolor="white",
                   error_kw=dict(ecolor="black", lw=1.2))
        # Save the values table (long form: scheme x topology, mean/std/hops).
        csv_path = OUT / f"tail_latency_bars_{gname}.csv"
        pd.DataFrame(records).to_csv(csv_path, index=False)
        print(f"values -> {csv_path}")
        # console table
        for s in schemes:
            label = s.replace("concurrent_", "")
            cells = ""
            for topo in TOPOS:
                row = sel[(sel.topology == topo) & (sel.scenario == s)].iloc[0]
                m, e = row["delay_mean"] * 1000, row["delay_std"] * 1000
                cells += (f"{m:.0f}+/-{e:.0f}" if e > 0 else f"{m:.0f}").ljust(16)
            print(label.ljust(14) + cells)

        ax.set_xticks(x)
        # X labels with uppercase first letter (Near, Far, Dispersed, ...).
        ax.set_xticklabels([s.replace("concurrent_", "").capitalize() for s in schemes])
        ax.set_ylabel(f"P{TAIL_PCTL} delay (ms)")
        ax.set_ylim(0, 8000)
        ax.set_xlabel("Placement scheme")
        ax.set_title(f"Tail latency (P{TAIL_PCTL} delay) by placement and topology - {gname} job")
        ax.grid(True, axis="y", ls="--", lw=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        # Concurrent chart: legend forced to the top-left corner; single: auto-placed.
        ax.legend(title="Topology", loc=("upper left" if gname == "concurrent" else "best"))
        fig.savefig(OUT / f"tail_latency_bars_{gname}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"saved -> {OUT / f'tail_latency_bars_{gname}.png'}")


if __name__ == "__main__":
    main()
