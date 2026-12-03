"""
pgfplots-ready CSVs + .tex for the 14 placement-study figures (12 seed-averaged CDF / delay-percentile
plots and 2 tail-latency bar charts), from the seed-averaged table written by seed_average.py:

  topologies_for_llm/graph_overloading/edge_load_comparisons/placement_study/seed_averaged/seed_averaged_full.csv

File names follow the figure names of seed_average.py / plot_tail_latency_bars.py.

Writes  placement_study/tikz/<FigureName>.csv and <FigureName>.tex   (14 + 14)
        placement_study/source_tables/  copies of the stored tables
Run:    python -B export_placement_for_tikz.py

line_tikz() / bar_tikz() return the tikzpicture code with configurable CSV path, title and size;
line_figure() / bar_figure() write one figure's CSV and .tex (used by pipeline/steps/s06b_appendix_render.py).
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "topologies_for_llm" / "graph_overloading" / "edge_load_comparisons" / "placement_study" / "seed_averaged"
OUT = HERE / "tikz"
FMT = "%.17g"

# --- constants of seed_average.py / plot_tail_latency_bars.py ---
GROUPS = {"single": {"refs": ["near", "far", "dispersed"], "stoch": "random"},
          "concurrent": {"refs": ["concurrent_separate", "concurrent_interleaved", "concurrent_dispersed"],
                         "stoch": "concurrent_random"}}
COLOR = {"near": "mplblue", "far": "mplgreen", "dispersed": "mplpurple", "random": "mplred",
         "concurrent_separate": "mplblue", "concurrent_interleaved": "mplgreen",
         "concurrent_dispersed": "mplpurple", "concurrent_random": "mplred"}
MARK = {"near": "*", "far": "square*", "dispersed": "triangle*", "random": "diamond*",
        "concurrent_separate": "*", "concurrent_interleaved": "square*",
        "concurrent_dispersed": "triangle*", "concurrent_random": "diamond*"}
CDF_YTICKS = "0,20,40,60,80,95,100"
PCT_YTICKS = ",".join(str(v) for v in range(0, 101, 10))
TOPOS = ["Fat Tree", "HyperX", "Dragonfly+"]
SHORT = {"Fat Tree": "FatTree", "HyperX": "HyperX", "Dragonfly+": "DragonflyPlus"}
TCOL = {"Fat Tree": "mplblue", "HyperX": "mplorange", "Dragonfly+": "mplgreen"}
SCHEMES = {"single": ["near", "far", "dispersed", "random"],
           "concurrent": ["concurrent_separate", "concurrent_interleaved", "concurrent_dispersed",
                          "concurrent_random"]}
TAIL_PCTL = 99

PREAMBLE = r"""% Needs in the preamble:
%   \usepackage{pgfplots} \pgfplotsset{compat=1.18} \usepgfplotslibrary{fillbetween}
%   \definecolor{mplblue}{HTML}{1F77B4}\definecolor{mplorange}{HTML}{FF7F0E}\definecolor{mplgreen}{HTML}{2CA02C}
%   \definecolor{mplred}{HTML}{D62728}\definecolor{mplpurple}{HTML}{9467BD}
% CSVs are expected in Plots/.
"""

tex_escape = lambda s: s.replace("_", r"\_").replace("%", r"\%")


def band(mu, sd):
    """seed_average._band: log-safe +/-1 std bounds (true sigma where positive, geometric fallback)."""
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    upper = mu + sd
    lower = np.where(mu - sd > 0, mu - sd, mu * mu / (mu + sd + 1e-30))
    return np.maximum(lower, 1e-30), upper


def fig_name(topo, gname, kind):
    return f"{topo.replace(' ', '_').replace('+', 'plus')}_{gname}_{kind}"


def line_table(df, topo, gname, kind):
    """The plotted values of one line figure, in plotted units (bytes or ms)."""
    g = GROUPS[gname]; stoch = g["stoch"]
    valcol, stdcol, mult = ("load_mean", "load_std", 1.0) if kind == "cdf" else ("delay_mean", "delay_std", 1000.0)
    sub = df[(df.topology == topo) & (df.group == gname)]
    refs = sorted(g["refs"])                       # legend order of seed_average.py (alphabetical)
    pcts = np.sort(sub.percentile.unique())
    table = {"percentile": pcts}
    for r in refs:
        table[r] = sub[sub.scenario == r].sort_values("percentile")[valcol].to_numpy() * mult
    s = sub[sub.scenario == stoch].sort_values("percentile")
    mu, sd = s[valcol].to_numpy() * mult, s[stdcol].to_numpy() * mult
    lo, hi = band(mu, sd)
    table[f"{stoch}_mean"], table[f"{stoch}_std"], table["band_lower"], table["band_upper"] = mu, sd, lo, hi
    return pd.DataFrame(table), refs, stoch


def _len(v, unit, fmt):
    return f"{v}{unit}" if fmt is None else f"{v:{fmt}}{unit}"


def line_tikz(df, topo, gname, kind, *, csv_prefix="Plots/", title=True, W=11.0, H=6.6, unit="cm",
              compact=False):
    """tikzpicture for one line figure. W, H = main axis box; the inset is placed as in matplotlib
    (axes fraction [1.03, 0.55, 0.26, 0.40]), except x = 1.09 so its y tick labels clear the main axis.
    compact=True uses small fonts for scaled-down figures."""
    t, refs, stoch = line_table(df, topo, gname, kind)
    name = fig_name(topo, gname, kind)
    csv = f"{csv_prefix}{name}.csv"
    pcts = t.percentile.to_numpy(); mu = t[f"{stoch}_mean"].to_numpy()
    tail = pcts >= 95                              # inset x-range exactly as seed_average._pct_plot
    tailx = np.concatenate([t[r].to_numpy()[tail] for r in refs] + [mu[tail]]); tailx = tailx[tailx > 0]
    ix0, ix1 = tailx.min() * 0.7, tailx.max() * 1.5
    if kind == "cdf":
        ttl = f"{topo} - {gname} edge-load CDF ({stoch} averaged)"
        xlabel, yticks = "Edge load (bytes in matrix window)", CDF_YTICKS
    else:
        ttl = f"{topo} - {gname} delay percentiles ({stoch} averaged)"
        xlabel, yticks = "Delay (ms)", PCT_YTICKS
    ms, lw = ("1.6pt", "0.8pt") if compact else ("2.4pt", "1.2pt")

    def series(legend=True):
        out = []
        sfx = "" if legend else "i"
        for r in refs:
            out.append(rf"\addplot[{COLOR[r]}, line width={lw}, mark={MARK[r]}, mark repeat=2, mark size={ms}, "
                       rf"mark options={{solid, draw=white, line width=0.3pt, fill={COLOR[r]}}}"
                       rf"{'' if legend else ', forget plot'}] table[col sep=comma, x={r}, y=percentile] {{{csv}}};"
                       + (rf" \addlegendentry{{{tex_escape(r)}}}" if legend else ""))
        c = COLOR[stoch]
        out.append(rf"\addplot[draw=none, name path=lo{sfx}, forget plot] table[col sep=comma, x=band_lower, y=percentile] {{{csv}}};")
        out.append(rf"\addplot[draw=none, name path=hi{sfx}, forget plot] table[col sep=comma, x=band_upper, y=percentile] {{{csv}}};")
        out.append(rf"\addplot[fill={c}, fill opacity=0.22, draw=none{'' if legend else ', forget plot'}] fill between[of=lo{sfx} and hi{sfx}];"
                   + (r" \addlegendentry{std}" if legend else ""))
        out.append(rf"\addplot[{c}, line width={lw}, mark={MARK[stoch]}, mark repeat=2, mark size={ms}, "
                   rf"mark options={{solid, draw=white, line width=0.3pt, fill={c}}}"
                   rf"{'' if legend else ', forget plot'}] table[col sep=comma, x={stoch}_mean, y=percentile] {{{csv}}};"
                   + (rf" \addlegendentry{{{tex_escape(stoch)} (mean)}}" if legend else ""))
        return "\n".join(out)

    big = unit == "cm"
    wmain = _len(W, unit, None if big else ".4f"); hmain = _len(H, unit, None if big else ".4f")
    f3 = ".3f" if big else ".4f"
    title_line = f"  title={{{tex_escape(ttl)}}},\n" if title else ""
    fonts_main = (r"  tick label style={font=\scriptsize}, label style={font=\scriptsize}," + "\n") if compact else ""
    legend_font = r"\tiny" if compact else r"\footnotesize"
    inset_title_font = r"\tiny" if compact else r"\scriptsize"
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=main, scale only axis, width={wmain}, height={hmain},
  xmode=log, ymin=-1, ymax=101, ytick={{{yticks}}},
  xlabel={{{xlabel}}}, ylabel={{CDF (\%)}},
{title_line}{fonts_main}  grid=both, grid style={{dashed, line width=0.25pt, gray!40}},
  legend cell align=left, legend style={{font={legend_font}, at={{(1.02,0.32)}}, anchor=north west}},
]
{series(True)}
\draw[gray] (axis cs:{ix0:.6g},95) rectangle (axis cs:{ix1:.6g},100.3);
\end{{axis}}
\begin{{axis}}[
  name=inset, scale only axis, width={_len(0.26 * W, unit, f3)}, height={_len(0.40 * H, unit, f3)},
  at={{(main.south east)}}, anchor=south west, xshift={_len(0.09 * W, unit, f3)}, yshift={_len(0.55 * H, unit, f3)},
  xmode=log, xmin={ix0:.6g}, xmax={ix1:.6g}, ymin=95, ymax=100.3,
  title={{top tail (P95-100)}}, title style={{font={inset_title_font}}},
  tick label style={{font=\tiny}}, x tick label style={{rotate=40, anchor=north east}},
  grid=both, grid style={{dashed, line width=0.2pt, gray!40}},
]
{series(False)}
\end{{axis}}
\end{{tikzpicture}}
"""


def bar_table(df, gname):
    sel = df[df.percentile == TAIL_PCTL]
    rows = []
    for s in SCHEMES[gname]:
        row = {"scheme": s.replace("concurrent_", "").capitalize()}
        for t in TOPOS:
            r = sel[(sel.topology == t) & (sel.scenario == s)].iloc[0]
            row[SHORT[t]] = r.delay_mean * 1000.0
            row[f"{SHORT[t]}_std"] = r.delay_std * 1000.0
        rows.append(row)
    return pd.DataFrame(rows)


def bar_ymax(tab, gname):
    """single: fixed 8000 (plot_tail_latency_bars.py); concurrent: 1.05 x the highest bar top incl. std."""
    top = max((tab[SHORT[t]] + tab[f"{SHORT[t]}_std"]).max() for t in TOPOS)
    return (1.05 * top, top) if gname == "concurrent" else (8000.0, top)


ENLARGE_X = 0.15     # enlarge x limits; 4 categories at x = 0..3
BAR_W_UNITS = 0.26   # plot_tail_latency_bars.py: w = 0.26 (in category steps), bars side by side


def bar_tikz(df, gname, *, csv_prefix="Plots/", title=True, size=None, compact=False):
    """size=None: axis box 13cm x 7.02cm; else (W, H, unit) of the axis box.
    Bar width and per-topology offset are given as absolute lengths derived from the axis width, so the
    chart does not depend on the document's pgfplots compat level (a unitless 'bar width' is read as pt
    under some compat settings, which collapses the bars)."""
    tab = bar_table(df, gname)
    name = f"tail_latency_bars_{gname}"
    ymax, _ = bar_ymax(tab, gname)
    syms = ",".join(tab.scheme)
    W, H, unit = size if size is not None else (13.0, 13.0 * 0.54, "cm")
    span = (len(tab) - 1) * (1 + 2 * ENLARGE_X)               # x-axis length in category steps
    bw = BAR_W_UNITS / span * W                              # one bar, as a length
    # Each topology's bars sit at their real x (category index + offset) instead of using 'bar shift':
    # error bars are drawn at the data x and did not follow bar shift.
    xexpr = {0: r"\coordindex-%g" % BAR_W_UNITS, 1: r"\coordindex", 2: r"\coordindex+%g" % BAR_W_UNITS}
    plots = "\n".join(
        rf"\addplot[ybar, bar width={bw:.4f}{unit}, fill={TCOL[t]}, draw=white, "
        rf"error bars/.cd, y dir=both, y explicit, error bar style={{black, line width=0.9pt}}, "
        rf"error mark options={{rotate=90, mark size={'2pt' if compact else '3pt'}, black, line width=0.9pt}}] "
        rf"table[col sep=comma, x expr={xexpr[i]}, y={SHORT[t]}, y error={SHORT[t]}_std] {{{csv_prefix}{name}.csv}}; \addlegendentry{{{t}}}"
        for i, t in enumerate(TOPOS))
    pad = ENLARGE_X * (len(tab) - 1)
    xmin, xmax = -pad, (len(tab) - 1) + pad
    ticks = ",".join(str(i) for i in range(len(tab)))
    dims = f"scale only axis, width={W:.4f}{unit}, height={H:.4f}{unit}"
    title_line = f"  title={{Tail latency (P{TAIL_PCTL} delay) by placement and topology - {gname} job}},\n" if title else ""
    fonts = (r"  tick label style={font=\scriptsize}, label style={font=\scriptsize}," + "\n") if compact else ""
    legend_font = r"\tiny" if compact else r"\small"
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  {dims},
  xmin={xmin:g}, xmax={xmax:g}, xtick={{{ticks}}}, xticklabels={{{syms}}},
  ymin=0, ymax={ymax:.6g}, y tick label style={{/pgf/number format/1000 sep={{}}}},
  xlabel={{Placement scheme}}, ylabel={{P{TAIL_PCTL} delay (ms)}},
{title_line}{fonts}  ymajorgrids, grid style={{dashed, line width=0.25pt, gray!40}},
  legend style={{at={{(0.02,0.98)}}, anchor=north west, font={legend_font}}}, legend cell align=left,
  legend image code/.code={{\draw[#1] (0cm,-0.1cm) rectangle (0.4cm,0.1cm);}},
]
{plots}
\end{{axis}}
\end{{tikzpicture}}
"""


def line_figure(df, topo, gname, kind):
    t, refs, stoch = line_table(df, topo, gname, kind)
    name = fig_name(topo, gname, kind)
    t.to_csv(OUT / f"{name}.csv", index=False, float_format=FMT)
    header = (PREAMBLE + rf"""% {name} (seed_average.py). Columns: percentile, one column per
% reference placement, {stoch}_mean / {stoch}_std (20 seeds), band_lower / band_upper (+/-1 std, as plotted).
% {"Units: bytes." if kind == "cdf" else "Units: ms (delay = bytes x hops / 50 GB/s, x1000)."}
% The zoom inset is marked by a grey source box.
""")
    (OUT / f"{name}.tex").write_text(header + line_tikz(df, topo, gname, kind), encoding="utf-8")
    return name


def bar_figure(df, gname):
    tab = bar_table(df, gname)
    name = f"tail_latency_bars_{gname}"
    tab.to_csv(OUT / f"{name}.csv", index=False, float_format=FMT)
    ymax, top = bar_ymax(tab, gname)
    if gname == "concurrent":
        note = f"% y-axis: 0 to 1.05 x max(mean+std) = {1.05 * top:.1f}."
    else:
        note = "% y-axis: fixed 0-8000 (plot_tail_latency_bars.py)."
    header = PREAMBLE + rf"""% {name} (plot_tail_latency_bars.py).
% Columns: scheme, then per topology the mean P{TAIL_PCTL} delay over the GPU pairs (ms) and its std over 20 seeds
% (std is 0 for the deterministic schemes). Delay = bytes x hops / 50 GB/s, x1000.
{note}
"""
    (OUT / f"{name}.tex").write_text(header + bar_tikz(df, gname), encoding="utf-8")
    return name


def load_table():
    return pd.read_csv(SRC / "seed_averaged_full.csv", float_precision="round_trip")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    st = HERE / "source_tables"; st.mkdir(exist_ok=True)
    for f in ["seed_averaged_full.csv", "seed_averaged_metrics.csv",
              "tail_latency_bars_single.csv", "tail_latency_bars_concurrent.csv"]:
        shutil.copy(SRC / f, st / f)
    df = load_table()
    names = [line_figure(df, t, g, k) for t in TOPOS for g in GROUPS for k in ("cdf", "delay")]
    names += [bar_figure(df, g) for g in ("concurrent", "single")]
    print(len(names), "figures:", ", ".join(names))
