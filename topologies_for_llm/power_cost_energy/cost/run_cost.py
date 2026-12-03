"""
Network cost of the Table 1 instances + sensitivity to the transceiver/port price ratio.
Run (from power_cost_energy/):   python cost/run_cost.py          Outputs: outputs/cost/

    cost = price_port * ports + price_xcvr * transceivers          (Rail-only eq. 4)

Instances: Table 1 of the paper; baseline: Rail-only at the same n (cost ratio = 1).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import paths, counts as C  # noqa: E402
from common import plotting as PL  # noqa: E402
from common.plotting import plt  # noqa: E402

P = paths.load_params()
OUT = paths.out_dir("cost")
NS = P["table1"]["n_values"]
ALL = [C.BASELINE] + C.TOPOLOGIES


def main():
    # ------------------------------------------------------------------ table
    rows = []
    for n in NS:
        base = C.table_instance(C.BASELINE, n, P)
        base1 = C.rail_only(n, P["rail_only_baseline"]["num_rails"], max_radix=10**9)
        for topo in ALL:
            c = C.table_instance(topo, n, P)
            r = {"topology": topo, "n": n, "config": c.config, "switches": c.switches,
                 "max_radix_needed": c.max_radix_needed, "links_gpu_switch": c.links_gpu_sw,
                 "links_switch_switch": c.links_sw_sw, "links_total": c.links,
                 "ports_used": c.ports_used, "ports_rounded": c.ports("rounded", P),
                 "transceivers": c.transceivers(P)}
            for mode in ("used", "rounded"):
                r[f"cost_usd_{mode}"] = C.cost_usd(c, P, mode)
                r[f"cost_rel_rail_only_{mode}"] = C.cost_usd(c, P, mode) / C.cost_usd(base, P, mode)
            # variant baseline: one (arbitrarily large) switch per rail, no radix cap
            r["cost_rel_rail_only_single_switch_rails"] = C.cost_usd(c, P, "used") / C.cost_usd(base1, P, "used")
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_table1_long.csv", index=False, float_format=PL.FMT)

    wide_abs = df.pivot(index="topology", columns="n", values="cost_usd_used").loc[ALL]
    wide_rel = df.pivot(index="topology", columns="n", values="cost_rel_rail_only_used").loc[ALL]
    wide_abs.to_csv(OUT / "cost_table1_absolute_usd.csv", float_format=PL.FMT)
    wide_rel.to_csv(OUT / "cost_table1_relative_to_rail_only.csv", float_format=PL.FMT)
    wide_var = df.pivot(index="topology", columns="n", values="cost_rel_rail_only_single_switch_rails").loc[ALL]
    wide_var.to_csv(OUT / "cost_table1_relative_to_rail_only_VARIANT_single_switch_rails.csv", float_format=PL.FMT)

    # LaTeX rows to paste under each topology block of Table 1
    lines = ["% Network cost rows for Table 1 (Rail-only eq. 4, $694/port, $199/transceiver,",
             "% used ports, 2 transceivers per network link). Columns: n = " + ", ".join(map(str, NS)), ""]
    for topo in ALL:
        a = " & ".join(f"{wide_abs.loc[topo, n] / 1e3:,.0f}" for n in NS)
        b = " & ".join(f"{wide_rel.loc[topo, n]:.2f}" for n in NS)
        v = " & ".join(f"{wide_var.loc[topo, n]:.2f}" for n in NS)
        if topo == C.BASELINE:
            nr = P["rail_only_baseline"]["num_rails"]
            a1 = " & ".join(format(C.cost_usd(C.rail_only(n, nr, max_radix=10**9), P) / 1e3, ",.0f") for n in NS)
            lines += ["% --- Rail-only baseline A: built from radix-128 switches (2-tier rails above 1024 GPUs)",
                      rf"Cost (k\$) & {a} \\",
                      "% --- Rail-only baseline B: one switch per rail (no radix cap)",
                      rf"Cost (k\$) & {a1} \\", ""]
            continue
        lines += [f"% --- {topo}", rf"Cost (k\$) & {a} \\",
                  rf"Cost / Rail-only (radix-128 switches) & {b} \\",
                  rf"Cost / Rail-only (one switch per rail) & {v} \\", ""]
    (OUT / "table1_cost_rows.tex").write_text("\n".join(lines), encoding="utf-8")
    print(wide_rel.round(2).to_string())

    # ------------------------------------------------------------------ fig 1: price-ratio band
    lo, hi = P["sensitivity"]["price_ratio_low"], P["sensitivity"]["price_ratio_high"]
    mid = P["cost"]["price_per_transceiver_usd"] / P["cost"]["price_per_switch_port_usd"]

    RO = P["rail_only_baseline"]
    BASES = {"": lambda n: C.table_instance(C.BASELINE, n, P),
             "_VARIANT_single_switch_rails": lambda n: C.rail_only(n, RO["num_rails"], max_radix=10**9)}

    def rel(topo, n, ratio, mode="used", base=BASES[""]):
        return (C.cost_usd(C.table_instance(topo, n, P), P, mode, ratio)
                / C.cost_usd(base(n), P, mode, ratio))

    for suffix, base in BASES.items():
        stem = "fig_cost_price_ratio_band" + suffix
        what = (f"Rail-only built from radix-{RO['max_radix']} switches (2-tier rails above 1024 GPUs)"
                if not suffix else "VARIANT: Rail-only with one switch per rail (no radix cap)")
        band = pd.DataFrame({"n": NS})
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for topo in C.TOPOLOGIES:
            k = PL.col(topo)
            band[f"{k}_mid"] = [rel(topo, n, mid, base=base) for n in NS]
            band[f"{k}_ratio_low"] = [rel(topo, n, lo, base=base) for n in NS]
            band[f"{k}_ratio_high"] = [rel(topo, n, hi, base=base) for n in NS]
            ax.fill_between(NS, band[f"{k}_ratio_low"], band[f"{k}_ratio_high"], color=PL.COLORS[topo], alpha=0.2, lw=0)
            ax.plot(NS, band[f"{k}_mid"], color=PL.COLORS[topo], marker=PL.MARKERS[topo], lw=2, label=topo)
        ax.axhline(1, color=PL.COLORS["Rail-only"], ls="--", lw=1, label="Rail-only (= 1)")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(NS); ax.set_xticklabels(NS)
        yt = [0.75, 1, 1.5, 2, 3, 5, 8, 12, 16]; ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}x" for v in yt]); ax.minorticks_off()
        ax.set_xlabel("Number of GPUs (Table 1 instances)"); ax.set_ylabel("Network cost relative to Rail-only")
        ax.grid(True, ls="--", lw=0.4); ax.legend(frameon=False)
        ax.set_title(f"Line: Rail-only prices (transceiver/port = {mid:.2f}); band: ratio {lo:g} to {hi:g}\n{what}",
                     fontsize=8.5)
        tex = "\n".join([
            r"\begin{tikzpicture}",
            r"\begin{axis}[width=12cm, height=6.5cm, xmode=log, log basis x=2, ymode=log,",
            r"  xtick={64,128,256,512,1024,2048,4096}, xticklabels={64,128,256,512,1024,2048,4096},",
            r"  ytick={0.75,1,1.5,2,3,5,8,12,16}, yticklabels={0.75,1,1.5,2,3,5,8,12,16},",
            r"  xlabel={Number of GPUs}, ylabel={Network cost relative to Rail-only},",
            r"  grid=both, grid style={dashed, line width=0.25pt}, legend pos=north west, legend cell align=left]",
        ]) + "\n"
        for topo in C.TOPOLOGIES:
            k, c, f = PL.col(topo), PL.TIKZ_COLORS[topo], stem + ".csv"
            tex += "\n".join([
                rf"\addplot[name path={k}lo, draw=none, forget plot] table[col sep=comma, x=n, y={k}_ratio_low] {{{f}}};",
                rf"\addplot[name path={k}hi, draw=none, forget plot] table[col sep=comma, x=n, y={k}_ratio_high] {{{f}}};",
                rf"\addplot[{c}, opacity=0.2, forget plot] fill between[of={k}lo and {k}hi];",
                rf"\addplot[{c}, thick, mark={PL.TIKZ_MARKS[topo]}] table[col sep=comma, x=n, y={k}_mid] {{{f}}};",
                rf"\addlegendentry{{{topo}}}",
            ]) + "\n"
        tex += "\n".join([r"\addplot[mplgray, dashed, domain=64:4096] {1}; \addlegendentry{Rail-only}",
                          r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
        PL.save(fig, band, OUT, stem, tex)

    # ------------------------------------------------------------------ fig 2: port-charging mode
    mode_df = pd.DataFrame({"n": NS})
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for topo in C.TOPOLOGIES:
        k = PL.col(topo)
        sub = df[df.topology == topo].set_index("n")
        mode_df[f"{k}_used"] = sub.loc[NS, "cost_rel_rail_only_used"].to_numpy()
        mode_df[f"{k}_rounded"] = sub.loc[NS, "cost_rel_rail_only_rounded"].to_numpy()
        ax.plot(NS, mode_df[f"{k}_used"], color=PL.COLORS[topo], marker=PL.MARKERS[topo], lw=2, label=f"{topo} (used ports)")
        ax.plot(NS, mode_df[f"{k}_rounded"], color=PL.COLORS[topo], marker=PL.MARKERS[topo], lw=1.5, ls=":",
                mfc="white", label=f"{topo} (standard radix)")
    ax.axhline(1, color=PL.COLORS["Rail-only"], ls="--", lw=1)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels(NS)
    yt = [1, 1.5, 2, 3, 5, 8, 12, 20]; ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}x" for v in yt]); ax.minorticks_off()
    ax.set_xlabel("Number of GPUs (Table 1 instances)"); ax.set_ylabel("Network cost relative to Rail-only")
    ax.grid(True, ls="--", lw=0.4); ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Charging used ports vs. rounding every switch up to a standard radix "
                 f"{P['switch_pricing']['standard_radices']}", fontsize=9)
    PL.save(fig, mode_df, OUT, "fig_cost_port_charging_mode")

    # ------------------------------------------------------------------ sensitivity summary numbers
    sens = []
    for n in NS:
        for ratio in sorted({lo, round(mid, 4), 0.5, hi}):
            r = {"n": n, "price_ratio": ratio}
            vals = {t: rel(t, n, ratio) for t in C.TOPOLOGIES}
            r.update({PL.col(t): v for t, v in vals.items()})
            r["ranking_cheapest_first"] = " < ".join(sorted(vals, key=vals.get))
            sens.append(r)
    pd.DataFrame(sens).to_csv(OUT / "cost_sensitivity_ranking.csv", index=False, float_format=PL.FMT)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
