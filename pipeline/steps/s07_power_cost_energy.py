"""
Network cost, static power and traffic energy (Appendix B), plotted as absolute values.

Stage "run": the power_cost_energy scripts (topologies_for_llm/power_cost_energy), with their outputs and routing
cache redirected to outputs/work/power_cost_energy/raw/ (common.paths.OUT_DIR / CACHE_DIR; this module's top level
re-runs in the spawned routing workers, so the redirection holds there too). The Fat-tree is the paper's
(params.json -> table1.fat_tree; s00 checks it equals the other two code bases' Fat-tree).
  common.route_workloads (fast ECMP router, 55 workloads, 8 workers), cost/run_cost.py,
  static_power/run_static_power.py, dynamic_energy/run_dynamic_energy.py, run_energy_by_tp.py,
  run_energy_per_bit_cases.py.
Stage "plot": absolute-value figures (PNG + TikZ + CSV) and table rows from those outputs:
  fig_cost_vs_n           cost (USD) vs n, band = transceiver/port price ratio 0..1, line = default 199/694
  fig_cost_port_charging  cost (USD) vs n, ports as used vs rounded to a standard radix
  fig_static_power_vs_n   static network power (kW) vs n
  fig_traffic_energy      traffic energy per matrix window (J), mean with min-max over the 55 workloads
  fig_energy_static_vs_traffic(_by_tp)  mean static + traffic energy (MJ), stacked, (per TP size)
  fig_energy_per_bit_cases              same, for the two energy-per-bit values
  fig_energy_scatter      per-workload static vs traffic energy (J)
  table_cost_rows.tex, table_static_power_rows.tex, table_energy_summary.tex
Usage:  python -B s07_power_cost_energy.py run|plot
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as FP  # noqa: E402

if str(FP.PCE) not in sys.path:
    sys.path.insert(0, str(FP.PCE))
import common.paths as RP  # noqa: E402

ROOT = FP.WORK / "power_cost_energy"
RP.OUT_DIR = ROOT / "raw"
RP.CACHE_DIR = RP.OUT_DIR / "cache"


def run():
    RP.OUT_DIR.mkdir(parents=True, exist_ok=True)
    import common.route_workloads as RW
    sys.argv = ["route_workloads", "--workers", "8", "--force"]
    RW.main()
    for s in ("cost/run_cost.py", "static_power/run_static_power.py", "dynamic_energy/run_dynamic_energy.py",
              "dynamic_energy/run_energy_by_tp.py", "dynamic_energy/run_energy_per_bit_cases.py"):
        print(f"--- {s}", flush=True)
        runpy.run_path(str(FP.PCE / s), run_name="__main__")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from paperlib import pgf

    src = RP.OUT_DIR
    out = ROOT
    P = RP.load_params()
    TOP = ["Fat-tree", "Dragonfly+", "HyperX"]
    COL = {"Fat-tree": "#1f77b4", "HyperX": "#ff7f0e", "Dragonfly+": "#2ca02c"}
    PG = {t: pgf.TOPO_STYLE[t] for t in TOP}
    key = {"Fat-tree": "Fattree", "Dragonfly+": "DragonflyPlus", "HyperX": "HyperX"}
    p_port, p_xcvr = float(P["cost"]["price_per_switch_port_usd"]), float(P["cost"]["price_per_transceiver_usd"])
    cost = pd.read_csv(src / "cost" / "cost_table1_long.csv")
    cost = cost[cost.topology.isin(TOP)]
    assert np.allclose(cost.cost_usd_used, p_port * cost.ports_used + p_xcvr * cost.transceivers)
    ns = sorted(cost.n.unique())

    # ---- cost vs n with the price-ratio band -------------------------------------------------------------
    rows = []
    for t in TOP:
        c = cost[cost.topology == t].set_index("n").loc[ns]
        rows.append(pd.DataFrame({"n": ns, f"{key[t]}_usd": c.cost_usd_used.values,
                                  f"{key[t]}_ratio0_usd": p_port * c.ports_used.values,
                                  f"{key[t]}_ratio1_usd": p_port * (c.ports_used.values + c.transceivers.values),
                                  f"{key[t]}_rounded_usd": c.cost_usd_rounded.values}).set_index("n"))
    tab = pd.concat(rows, axis=1).reset_index()
    tab.to_csv(out / "fig_cost_vs_n.csv", index=False, float_format="%.10g")
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in TOP:
        ax.fill_between(tab.n, tab[f"{key[t]}_ratio0_usd"], tab[f"{key[t]}_ratio1_usd"], color=COL[t], alpha=0.18)
        ax.plot(tab.n, tab[f"{key[t]}_usd"], "-o", color=COL[t], label=t)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_xlabel("Number of GPUs"); ax.set_ylabel("Network cost (USD)"); ax.grid(True, which="both", ls="--", lw=0.4)
    ax.set_title("Network cost (band: transceiver/port price ratio 0-1)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_cost_vs_n.png", dpi=200); plt.close(fig)
    plots = []
    for t in TOP:
        c, mk = PG[t]; k = key[t]
        plots.append(rf"\addplot[name path={k}lo, draw=none, forget plot] table[col sep=comma, x=n, y={k}_ratio0_usd] {{Plots/fig_cost_vs_n.csv}};" + "\n"
                     rf"\addplot[name path={k}hi, draw=none, forget plot] table[col sep=comma, x=n, y={k}_ratio1_usd] {{Plots/fig_cost_vs_n.csv}};" + "\n"
                     rf"\addplot[{c}, fill opacity=0.18, draw=none, forget plot] fill between[of={k}lo and {k}hi];" + "\n"
                     rf"\addplot[{c}, thick, mark={mk}] table[col sep=comma, x=n, y={k}_usd] {{Plots/fig_cost_vs_n.csv}}; \addlegendentry{{{t}}}")
    tex = pgf.header(f"Network cost vs GPUs, used ports; line = default prices (${p_port:g}/port, ${p_xcvr:g}/transceiver),\n"
                     f"band = transceiver/port price ratio from 0 to 1.")
    tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=11cm, height=6.5cm, xmode=log, log basis x=2, ymode=log, xtick={{{",".join(map(str, ns))}}},
  xticklabels={{{",".join(map(str, ns))}}}, xlabel={{Number of GPUs}}, ylabel={{Network cost (USD)}},
  grid=both, grid style={{dashed, line width=0.25pt}}, legend pos=north west, legend cell align=left]
{chr(10).join(plots)}
\end{{axis}}
\end{{tikzpicture}}
"""
    (out / "fig_cost_vs_n.tex").write_text(tex, encoding="utf-8")

    # ---- cost: used vs rounded ports ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in TOP:
        ax.plot(tab.n, tab[f"{key[t]}_usd"], "-o", color=COL[t], label=f"{t}, ports used")
        ax.plot(tab.n, tab[f"{key[t]}_rounded_usd"], "--s", color=COL[t], mfc="white", label=f"{t}, rounded to radix")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_xlabel("Number of GPUs"); ax.set_ylabel("Network cost (USD)"); ax.grid(True, which="both", ls="--", lw=0.4)
    ax.set_title("Port charging: used vs rounded to standard radix"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_cost_port_charging.png", dpi=200); plt.close(fig)
    plots = []
    for t in TOP:
        c, mk = PG[t]; k = key[t]
        plots.append(rf"\addplot[{c}, thick, mark={mk}] table[col sep=comma, x=n, y={k}_usd] {{Plots/fig_cost_vs_n.csv}}; \addlegendentry{{{t}, used}}" + "\n"
                     rf"\addplot[{c}, thick, dashed, mark={mk}, mark options={{solid, fill=white}}] table[col sep=comma, x=n, y={k}_rounded_usd] {{Plots/fig_cost_vs_n.csv}}; \addlegendentry{{{t}, rounded}}")
    tex = pgf.header("Network cost vs GPUs: ports as used (solid) vs rounded to a standard radix (dashed).")
    tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=11cm, height=6.5cm, xmode=log, log basis x=2, ymode=log, xtick={{{",".join(map(str, ns))}}},
  xticklabels={{{",".join(map(str, ns))}}}, xlabel={{Number of GPUs}}, ylabel={{Network cost (USD)}},
  grid=both, grid style={{dashed, line width=0.25pt}}, legend pos=north west, legend cell align=left, legend style={{font=\scriptsize}}]
{chr(10).join(plots)}
\end{{axis}}
\end{{tikzpicture}}
"""
    (out / "fig_cost_port_charging.tex").write_text(tex, encoding="utf-8")

    # ---- static power vs n ------------------------------------------------------------------------------------
    sp = pd.read_csv(src / "static_power" / "static_power_table1_long.csv")
    sp = sp[sp.topology.isin(TOP)]
    tabp = pd.DataFrame({"n": ns, **{f"{key[t]}_kw": sp[sp.topology == t].set_index("n").loc[ns].static_power_w.values / 1000 for t in TOP},
                         **{f"{key[t]}_rounded_kw": sp[sp.topology == t].set_index("n").loc[ns].static_power_w_rounded_radix.values / 1000 for t in TOP}})
    tabp.to_csv(out / "fig_static_power_vs_n.csv", index=False, float_format="%.10g")
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in TOP:
        ax.plot(tabp.n, tabp[f"{key[t]}_kw"], "-o", color=COL[t], label=t)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_xlabel("Number of GPUs"); ax.set_ylabel("Static network power (kW)"); ax.grid(True, which="both", ls="--", lw=0.4)
    ax.set_title("Static network power"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_static_power_vs_n.png", dpi=200); plt.close(fig)
    plots = "\n".join(rf"\addplot[{PG[t][0]}, thick, mark={PG[t][1]}] table[col sep=comma, x=n, y={key[t]}_kw] {{Plots/fig_static_power_vs_n.csv}}; \addlegendentry{{{t}}}" for t in TOP)
    tex = pgf.header("Static network power (18 W per switch port + 9 W per transceiver; HBI not counted).")
    tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=11cm, height=6.5cm, xmode=log, log basis x=2, ymode=log, xtick={{{",".join(map(str, ns))}}},
  xticklabels={{{",".join(map(str, ns))}}}, xlabel={{Number of GPUs}}, ylabel={{Static network power (kW)}},
  grid=both, grid style={{dashed, line width=0.25pt}}, legend pos=north west, legend cell align=left]
{plots}
\end{{axis}}
\end{{tikzpicture}}
"""
    (out / "fig_static_power_vs_n.tex").write_text(tex, encoding="utf-8")

    # ---- traffic energy per workload (absolute) -----------------------------------------------------------------
    te = pd.read_csv(src / "static_power" / "traffic_energy_per_workload_long.csv")
    te = te[te.topology.isin(TOP)]
    g = te.groupby("topology").traffic_energy_j
    tabt = pd.DataFrame({"topology": TOP, "mean_kj": [g.mean()[t] / 1e3 for t in TOP], "min_kj": [g.min()[t] / 1e3 for t in TOP],
                         "max_kj": [g.max()[t] / 1e3 for t in TOP], "median_kj": [g.median()[t] / 1e3 for t in TOP]})
    tabt["err_minus"] = tabt.mean_kj - tabt.min_kj
    tabt["err_plus"] = tabt.max_kj - tabt.mean_kj
    tabt.to_csv(out / "fig_traffic_energy.csv", index=False, float_format="%.10g")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, t in enumerate(TOP):
        r = tabt[tabt.topology == t].iloc[0]
        ax.errorbar([i], [r.mean_kj], yerr=[[r.err_minus], [r.err_plus]], fmt="o", capsize=8, color=COL[t], ms=7)
    ax.set_xticks(range(len(TOP))); ax.set_xticklabels(TOP); ax.set_xlim(-0.6, len(TOP) - 0.4)
    ax.set_yscale("log"); ax.set_ylabel("Traffic energy per matrix window (kJ)")
    ax.set_title("Traffic energy, 55 workloads (mean, min-max)", fontsize=10)
    ax.grid(axis="y", which="both", ls="--", lw=0.4); fig.tight_layout()
    fig.savefig(out / "fig_traffic_energy.png", dpi=200); plt.close(fig)
    coords = ",".join(TOP)
    tex = pgf.header("Traffic energy per matrix window (e_bit x 8 x sum of ECMP link loads), mean over 55 workloads,\n"
                     "error bars = min..max.")
    tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=8cm, height=6cm, symbolic x coords={{{coords}}}, xtick=data,
  enlarge x limits=0.25, ymode=log, ylabel={{Traffic energy per matrix window (kJ)}},
  ymajorgrids, grid style={{dashed, line width=0.25pt, gray!40}}]
\addplot[only marks, mark=*, mplblue, error bars/.cd, y dir=both, y explicit, error mark options={{rotate=90, mark size=4pt}}]
  table[col sep=comma, x=topology, y=mean_kj, y error plus=err_plus, y error minus=err_minus] {{Plots/fig_traffic_energy.csv}};
\end{{axis}}
\end{{tikzpicture}}
"""
    (out / "fig_traffic_energy.tex").write_text(tex, encoding="utf-8")

    # ---- static vs traffic energy (mean, stacked), overall / by TP / per-bit cases ---------------------------------
    def stacked(csvname, df, xcol, ticklabels, static_col, traffic_col, fname, title, cats):
        df = df.copy()
        df["static_mj"], df["traffic_mj"] = df[static_col] / 1e6, df[traffic_col] / 1e6
        df[[xcol, "static_mj", "traffic_mj"] + [c for c in df.columns if c in ("topology", "group")]].to_csv(out / csvname, index=False, float_format="%.10g")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(df))
        ax.bar(x, df.static_mj, color=[COL.get(t, "#777") for t in df.topology], label="static")
        ax.bar(x, df.traffic_mj, bottom=df.static_mj, color="#bbbbbb", label="traffic")
        ax.set_xticks(x); ax.set_xticklabels(ticklabels, rotation=40 if len(df) > 4 else 0, ha="right" if len(df) > 4 else "center", fontsize=8)
        ax.set_ylabel("Energy (MJ)"); ax.set_title(title, fontsize=10); ax.legend()
        ax.grid(axis="y", ls="--", lw=0.4); fig.tight_layout(); fig.savefig(out / f"{fname}.png", dpi=200); plt.close(fig)
        tex = pgf.header(title + "\nStatic energy = static power x completion time; traffic energy = e_bit x 8 x sum of link loads.")
        rot = r", rotate=40, anchor=north east" if len(df) > 4 else ""
        tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=10cm, height=6cm, ybar stacked, bar width=14pt, symbolic x coords={{{",".join(cats)}}}, xtick=data,
  xticklabels={{{",".join(ticklabels)}}},
  x tick label style={{font=\scriptsize{rot}}}, enlarge x limits=0.1, ymin=0, ylabel={{Energy (MJ)}},
  ymajorgrids, grid style={{dashed, line width=0.25pt, gray!40}}, legend pos=north east, legend cell align=left]
\addplot[fill=mplblue!60, draw=white] table[col sep=comma, x={xcol}, y=static_mj] {{Plots/{csvname}}}; \addlegendentry{{static}}
\addplot[fill=gray!40, draw=white] table[col sep=comma, x={xcol}, y=traffic_mj] {{Plots/{csvname}}}; \addlegendentry{{traffic}}
\end{{axis}}
\end{{tikzpicture}}
"""
        (out / f"{fname}.tex").write_text(tex, encoding="utf-8")

    s6 = src / "dynamic_energy"
    e = pd.read_csv(s6 / "fig_energy_static_vs_traffic.csv")
    e = e[e.topology.isin(TOP)].reset_index(drop=True)
    safe = lambda t: t.replace("+", "p").replace("-", "")
    e["label"] = e.topology.map(safe)
    stacked("fig_energy_static_vs_traffic.csv", e, "label", list(e.topology), "mean_static_energy_j", "mean_traffic_energy_j",
            "fig_energy_static_vs_traffic", "Mean energy per workload, 1024 GPUs", list(e.label))
    b = pd.read_csv(s6 / "fig_energy_static_vs_traffic_by_tp_grouped_by_tp.csv")
    b = b[b.topology.isin(TOP)].reset_index(drop=True)
    b["label"] = b.group.str.replace("=", "") + b.topology.map(safe)
    stacked("fig_energy_static_vs_traffic_by_tp.csv", b, "label", list(b.group + " " + b.topology),
            "mean_static_energy_j", "mean_traffic_energy_j",
            "fig_energy_static_vs_traffic_by_tp", "Mean energy per workload by TP size", list(b.label))
    c = pd.read_csv(s6 / "fig_energy_per_bit_cases.csv")
    c = c[c.topology.isin(TOP)].reset_index(drop=True)
    rows = []
    for _, r in c.iterrows():
        for case, col in (("135pJ", "mean_traffic_energy_j_Railonlyderived"), ("89pJ", "mean_traffic_energy_j_Sirius")):
            rows.append({"label": f"{safe(r.topology)}{case}", "tick": f"{r.topology} {case.replace('pJ', ' pJ/bit')}",
                         "topology": r.topology, "mean_static_energy_j": r.mean_static_energy_j, "mean_traffic_energy_j": r[col]})
    cc = pd.DataFrame(rows)
    stacked("fig_energy_per_bit_cases.csv", cc, "label", list(cc.tick), "mean_static_energy_j", "mean_traffic_energy_j",
            "fig_energy_per_bit_cases", "Mean energy per workload for two energy-per-bit values", list(cc.label))

    sc = pd.read_csv(s6 / "fig_energy_scatter_per_workload.csv")
    sc.to_csv(out / "fig_energy_scatter.csv", index=False, float_format="%.10g")
    fig, ax = plt.subplots(figsize=(7, 5))
    for t in TOP:
        ax.scatter(sc[f"{key[t]}_static_j"], sc[f"{key[t]}_traffic_j"], s=18, color=COL[t], label=t)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Static energy per workload (J)")
    ax.set_ylabel("Traffic energy per workload (J)"); ax.grid(True, which="both", ls="--", lw=0.4); ax.legend()
    ax.set_title("Per-workload energy, 55 workloads"); fig.tight_layout()
    fig.savefig(out / "fig_energy_scatter.png", dpi=200); plt.close(fig)
    plots = "\n".join(rf"\addplot[only marks, mark={PG[t][1]}, {PG[t][0]}, mark size=1.5pt] table[col sep=comma, x={key[t]}_static_j, y={key[t]}_traffic_j] {{Plots/fig_energy_scatter.csv}}; \addlegendentry{{{t}}}" for t in TOP)
    tex = pgf.header("Per-workload static vs traffic energy, 1024 GPUs, 55 workloads.")
    tex += rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=9cm, height=6.5cm, xmode=log, ymode=log, xlabel={{Static energy per workload (J)}},
  ylabel={{Traffic energy per workload (J)}}, grid=both, grid style={{dashed, line width=0.25pt}},
  legend pos=north west, legend cell align=left]
{plots}
\end{{axis}}
\end{{tikzpicture}}
"""
    (out / "fig_energy_scatter.tex").write_text(tex, encoding="utf-8")

    # ---- tables ------------------------------------------------------------------------------------------------
    def table(df_val, fmt, title, fname):
        L = [f"% {title}", r"\begin{tabular}{l|" + "r" * len(ns) + "}", r"\hline",
             r"$n$ & " + " & ".join(map(str, ns)) + r" \\", r"\hline"]
        for t, vals in df_val:
            L.append(f"{t} & " + " & ".join(fmt(v) for v in vals) + r" \\")
        L += [r"\hline", r"\end{tabular}"]
        (out / fname).write_text("\n".join(L) + "\n", encoding="utf-8")

    table([(f"{t} (USD)", tab[f"{key[t]}_usd"]) for t in TOP], lambda v: f"{v:,.0f}".replace(",", "{,}"),
          "Network cost, ports as used (USD).", "table_cost_rows.tex")
    table([(f"{t} (kW)", tabp[f"{key[t]}_kw"]) for t in TOP], lambda v: f"{v:.1f}",
          "Static network power (kW).", "table_static_power_rows.tex")
    es = pd.read_csv(s6 / "energy_summary_by_topology.csv")
    es = es[es.topology.isin(TOP)]
    es.to_csv(out / "energy_summary_by_topology.csv", index=False)
    L = ["% Mean over the 55 workloads at 1024 GPUs.", r"\begin{tabular}{l|rrrrrr}", r"\hline",
         r" & $P_\mathrm{static}$ (kW) & $T$ (s) & $E_\mathrm{static}$ (MJ) & $E_\mathrm{traffic}$ (MJ) & $E_\mathrm{total}$ (MJ) & traffic share \\", r"\hline"]
    for _, r in es.iterrows():
        L.append(f"{r.topology} & {r.mean_static_power_w / 1e3:.1f} & {r.mean_completion_time_s:.1f} & {r.mean_static_energy_j / 1e6:.2f} & "
                 f"{r.mean_traffic_energy_j / 1e6:.2f} & {r.mean_total_energy_j / 1e6:.2f} & {100 * r.mean_traffic_share:.1f}\\% \\\\")
    L += [r"\hline", r"\end{tabular}"]
    (out / "table_energy_summary.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"plots written to {out}")


if __name__ == "__main__":
    stage = sys.argv[1]
    run() if stage == "run" else plot()
