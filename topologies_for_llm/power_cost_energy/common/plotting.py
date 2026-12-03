"""Plot helpers. Every figure is saved as PNG + a pgfplots-ready CSV (comma separated, header
row, one column per curve) + a small example .tex."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# the colours / markers of the paper's other figures (Fat Tree, HyperX, Dragonfly+)
COLORS = {"Fat-tree": "#1F77B4", "HyperX": "#FF7F0E", "Dragonfly+": "#2CA02C", "Rail-only": "#7F7F7F"}
MARKERS = {"Fat-tree": "o", "HyperX": "s", "Dragonfly+": "^", "Rail-only": "D"}
TIKZ_MARKS = {"Fat-tree": "*", "HyperX": "square*", "Dragonfly+": "triangle*", "Rail-only": "diamond*"}
TIKZ_COLORS = {"Fat-tree": "mplblue", "HyperX": "mplorange", "Dragonfly+": "mplgreen", "Rail-only": "mplgray"}
TIKZ_PREAMBLE = (r"% Needs \usepackage{pgfplots} \pgfplotsset{compat=1.18} \usepgfplotslibrary{fillbetween}" "\n"
                 r"\definecolor{mplblue}{HTML}{1F77B4}\definecolor{mplorange}{HTML}{FF7F0E}"
                 r"\definecolor{mplgreen}{HTML}{2CA02C}\definecolor{mplgray}{HTML}{7F7F7F}" "\n")
FMT = "%.10g"


def col(name: str) -> str:
    """CSV/pgfplots-safe column name."""
    return name.replace("-", "").replace("+", "Plus").replace(" ", "")


def save(fig, df: pd.DataFrame, out_dir: Path, stem: str, tex: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    df.to_csv(out_dir / f"{stem}.csv", index=False, float_format=FMT)
    if tex:
        (out_dir / f"{stem}_example.tex").write_text(TIKZ_PREAMBLE + tex, encoding="utf-8")
    print(f"  saved {out_dir.name}/{stem}.png + .csv" + (" + _example.tex" if tex else ""))
