"""pgfplots writers shared by every figure. Each figure is one \\input-able .tex (a tikzpicture only) whose
data come from CSVs under Plots/ (comma-separated, header row). Preamble lines are in PREAMBLE."""
from __future__ import annotations

PREAMBLE = r"""\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{fillbetween}
\definecolor{mplblue}{HTML}{1F77B4}\definecolor{mplorange}{HTML}{FF7F0E}\definecolor{mplgreen}{HTML}{2CA02C}
\definecolor{mplred}{HTML}{D62728}\definecolor{mplpurple}{HTML}{9467BD}
"""

TOPO_STYLE = {      # (pgfplots colour, mark) per topology, as in the matplotlib figures
    "Fat-tree": ("mplblue", "*"), "HyperX": ("mplorange", "square*"), "Dragonfly+": ("mplgreen", "triangle*"),
}
FIG13_STYLE = {     # the paper's Fig. 13 colours (pgfplots blue / red / brown, light fill)
    "Fat-tree": "draw=blue, fill=blue!30", "Dragonfly+": "draw=red, fill=red!30", "HyperX": "draw=brown, fill=brown!30",
}


def header(note: str) -> str:
    lines = "".join(f"% {l}\n" for l in note.strip().splitlines())
    return lines + "% Preamble: see overleaf/README.md (pgfplots, compat=1.18, fillbetween, mpl* colours).\n"


def grouped_bar(csv: str, xcol: str, categories: list[str], series: list[tuple[str, str, str]], *,
                xlabel: str, ylabel: str, width="7cm", height="5cm", legend="above",
                ymin=0, ymax=None, bar_width="6pt", ylog=False) -> str:
    """series: (csv column, legend label, pgfplots style). categories: x labels (strings in column xcol).
    legend="above" puts a one-row legend above the axis (never over the bars); otherwise a legend pos."""
    coords = ",".join(categories)
    ymax_s = f", ymax={ymax:g}" if ymax is not None else ""
    ymode = ", ymode=log" if ylog else ""
    leg = (r"legend style={at={(0.5,1.03)}, anchor=south, legend columns=-1, font=\scriptsize, /tikz/every even column/.append style={column sep=6pt}}"
           if legend == "above" else rf"legend style={{font=\scriptsize}}, legend pos={legend}")
    plots = "\n".join(
        rf"\addplot[ybar, {style}] table[col sep=comma, x={xcol}, y={col}] {{{csv}}}; \addlegendentry{{{label}}}"
        for col, label, style in series)
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  width={width}, height={height}, ybar, bar width={bar_width},
  symbolic x coords={{{coords}}}, xtick=data, enlarge x limits=0.15,
  ymin={ymin}{ymax_s}{ymode}, xlabel={{{xlabel}}}, ylabel={{{ylabel}}},
  ymajorgrids, grid style={{dashed, line width=0.25pt, gray!40}},
  scaled y ticks=false, y tick label style={{/pgf/number format/fixed}},
  {leg}, legend cell align=left,
]
{plots}
\end{{axis}}
\end{{tikzpicture}}
"""
