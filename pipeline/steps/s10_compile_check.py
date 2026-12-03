"""
Compile every outputs/overleaf/figures/*.tex with pdflatex in a scratch copy of the package (standalone
wrapper + paperlib.pgf.PREAMBLE), the way Overleaf will see it (Plots/ next to the main file).
Works with TeX Live or MiKTeX (MiKTeX runs with --disable-installer: no package downloads).
Writes outputs/work/compile_check.csv and keeps the PDFs in <scratch>/compile/ for inspection.
Usage:  python -B s10_compile_check.py <scratch_dir>
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402

S = Path(sys.argv[1]).resolve() / "compile"
VERSION = subprocess.run(["pdflatex", "--version"], capture_output=True, text=True, errors="replace").stdout
ENGINE = VERSION.splitlines()[0].strip() if VERSION else "pdflatex"
MIKTEX = "MiKTeX" in VERSION
FLAGS = ["-interaction=nonstopmode", "-halt-on-error"] + (["--disable-installer"] if MIKTEX else [])
O = P.OVERLEAF
if S.exists():
    shutil.rmtree(S)
shutil.copytree(O / "Plots", S / "Plots")
shutil.copytree(O / "figures", S / "figures")
rows = []
for f in sorted((S / "figures").glob("*.tex")):
    w = S / f"w_{f.stem}.tex"
    w.write_text("\\documentclass[border=4pt]{standalone}\n" + pgf.PREAMBLE + "\\begin{document}\n"
                 f"\\input{{figures/{f.name}}}\n\\end{{document}}\n", encoding="utf-8")
    r = subprocess.run(["pdflatex", *FLAGS, w.name],
                       cwd=S, capture_output=True, text=True, errors="replace")
    ok = r.returncode == 0 and (S / f"w_{f.stem}.pdf").exists()
    err = "" if ok else next((l for l in r.stdout.splitlines() if l.startswith("!")), "unknown error")
    rows.append({"figure": f.name, "ok": ok, "error": err, "engine": ENGINE})
df = pd.DataFrame(rows)
df.to_csv(O.parent / "work" / "compile_check.csv", index=False)
print(f"{int(df.ok.sum())}/{len(df)} compile")
if not df.ok.all():
    print(df[~df.ok].to_string(index=False))
