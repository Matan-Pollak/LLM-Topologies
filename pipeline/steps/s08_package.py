"""
Assemble outputs/overleaf/ from outputs/work/: copy-paste-ready for Overleaf.

  overleaf/figures/   one \\input-able .tex (tikzpicture only) per figure; every data path is Plots/<file>.csv
  overleaf/Plots/     the CSVs those .tex files read (nothing else)
  overleaf/png/       every figure as PNG (heatmaps only as PNG)
  overleaf/tables/    LaTeX tabular snippets
  overleaf/data/      the CSV behind every PNG-only figure and the numbers quoted in the text
  overleaf/MANIFEST.csv  paper figure/table -> files ("Section 6, other relay rules": supplementary)
Checks: every Plots/ path named in a .tex exists; no CSV in Plots/ is unused.
Usage:  python -B s08_package.py
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402

W = P.WORK
O = P.OVERLEAF
if O.exists():
    shutil.rmtree(O)
for d in ("figures", "Plots", "png", "tables", "data"):
    (O / d).mkdir(parents=True)
man = []


def put(src: Path, sub: str, paper: str, what: str, name: str | None = None):
    if not src.exists():
        raise SystemExit(f"missing {src}")
    dst = O / sub / (name or src.name)
    shutil.copy2(src, dst)
    man.append({"paper": paper, "content": what, "file": f"{sub}/{dst.name}"})


def tex_with_data(texfile: Path, paper: str, what: str):
    put(texfile, "figures", paper, what)
    for csv in re.findall(r"\{Plots/([^}]+\.csv)\}", texfile.read_text(encoding="utf-8")):
        if not (O / "Plots" / csv).exists():
            put(texfile.parent / csv, "Plots", paper, "pgfplots data")


RULES = {"noit": "no GPU relay (noit)", "pxn_noit": "PXN + noit fallback", "pxn": "PXN, sender side"}

# Table 1
put(W / "table1" / "table1.tex", "tables", "Table 1", "link counts and configurations")
put(W / "table1" / "table1.csv", "data", "Table 1", "values")
# Figs 4-5
for t in ("fat_tree", "dragonflyplus", "hyperx"):
    put(W / "fig04_05" / f"fig04_{t}_heatmap.png", "png", "Fig. 4", f"hop-distance heatmap, 128 GPUs ({t})")
    put(W / "fig04_05" / f"fig04_{t}_heatmap.csv", "data", "Fig. 4", f"heatmap values ({t})")
tex_with_data(W / "fig04_05" / "fig05_hop_distribution.tex", "Fig. 5", "hop-count distribution, 128 GPUs")
put(W / "fig04_05" / "fig05_hop_distribution.png", "png", "Fig. 5", "PNG")
# Fig 7
tex_with_data(W / "fig07" / "fig07_hops.tex", "Fig. 7", "effective hop counts, 1024 GPUs")
put(W / "fig07" / "fig07_hops.png", "png", "Fig. 7", "PNG")
put(W / "fig07" / "fig07_hops_by_bytes.csv", "data", "Fig. 7", "same, share by bytes")
# Figs 8-9
for stem, what in (("fig08hbi_one_link_per_hbi", "edge-load CDF, network links + one link per HBI, mean of the 55 per-workload CDFs, P95-P100 inset"),
                   ("fig09_delay_percentiles", "per-pair delay percentiles (seconds)")):
    paper = "Fig. 9" if stem.startswith("fig09") else "Fig. 8"
    tex_with_data(W / "fig08_09" / f"{stem}.tex", paper, what)
    put(W / "fig08_09" / f"{stem}.png", "png", paper, "PNG")
put(W / "fig08_09" / "fig08hbi_numbers.csv", "data", "Fig. 8", "numbers quoted in the text")
put(W / "fig08_09" / "fig09_numbers.csv", "data", "Fig. 9", "numbers quoted in the text")
# Section 6 (s05d): Fig. 11 strict no relay; Fat-tree under total PXN, Dragonfly+ / HyperX under noit
put(W / "sec6" / "fig11_fat_tree_strict_delta.png", "png", "Fig. 11",
    "worst-case hop increase, Fat-tree, 128 GPUs, strict no relay (black: disconnected)")
put(W / "sec6" / "fig11_fat_tree_strict_delta.csv", "data", "Fig. 11", "matrix")
put(W / "sec6" / "fig12_fat_tree_total_pxn.png", "png", "Fig. 12(a)", "worst-case hop increase, Fat-tree, total PXN (any GPU may relay)")
put(W / "sec6" / "fig12_fat_tree_total_pxn.csv", "data", "Fig. 12(a)", "matrix")
for t, sub in (("dragonfly_plus", "b"), ("hyperx", "c")):
    put(W / "sec6" / f"fig12_{t}_noit.png", "png", f"Fig. 12({sub})", f"worst-case hop increase, {t}, noit")
    put(W / "sec6" / f"fig12_{t}_noit.csv", "data", f"Fig. 12({sub})", f"matrix, {t}, noit")
for sub, n in (("a", 128), ("b", 1024)):
    tex_with_data(W / "sec6" / f"fig13{sub}_paper.tex", f"Fig. 13({sub})",
                  f"avg change in hops, {n} GPUs, Fat-tree total PXN, Dragonfly+ / HyperX noit")
    put(W / "sec6" / f"fig13{sub}_paper.png", "png", f"Fig. 13({sub})", "PNG")
    put(W / "sec6" / f"fig13{sub}_paper_with_zero.csv", "data", f"Fig. 13({sub})", "incl. the 0 bar")
put(W / "sec6" / "table2_paper.tex", "tables", "Table 2",
    "traffic share of worst-case hop increase, Fat-tree total PXN, Dragonfly+ / HyperX noit")
put(W / "sec6" / "table2_paper.csv", "data", "Table 2", "values")
put(W / "sec6" / "sec6_paper_numbers.csv", "data", "Section 6", "numbers quoted in the text, and the checks of s05d")
# Section 6 per single relay rule (s05c; supplementary; the two noit panels are packaged above as Figs. 12(b)-(c))
SUPP = "Section 6, other relay rules"
put(W / "sec6" / "fig11_fat_tree_maxfail_norelay.png", "png", SUPP,
    "as Fig. 11: worst-case hop count (not its increase), Fat-tree, strict no relay")
put(W / "sec6" / "fig11_fat_tree_maxfail_norelay.csv", "data", SUPP, "matrix")
for rule, rname in RULES.items():
    for t in ("fat_tree", "dragonfly_plus", "hyperx"):
        if rule == "noit" and t != "fat_tree":
            continue                                            # packaged above as Figs. 12(b)-(c)
        put(W / "sec6" / f"fig12_{t}_{rule}.png", "png", SUPP, f"as Fig. 12: worst-case hop increase, {t}, {rname}")
        put(W / "sec6" / f"fig12_{t}_{rule}.csv", "data", SUPP, f"matrix, {t}, {rname}")
    for sub, n in (("a", 128), ("b", 1024)):
        f = W / "sec6" / f"fig13{sub}_{rule}.tex"
        if f.exists():
            tex_with_data(f, SUPP, f"as Fig. 13({sub}): avg change in hops, {n} GPUs, {rname}")
            put(W / "sec6" / f"fig13{sub}_{rule}.png", "png", SUPP, "PNG")
            put(W / "sec6" / f"fig13{sub}_{rule}_with_zero.csv", "data", SUPP, "incl. the 0 bar")
        else:
            print(f"WARNING: {f.name} missing")
    put(W / "sec6" / f"table2_{rule}.tex", "tables", SUPP, f"as Table 2: traffic share of worst-case hop increase, {rname}")
    put(W / "sec6" / f"table2_{rule}.csv", "data", SUPP, f"values, {rname}")
put(W / "sec6" / "sec6_numbers.csv", "data", SUPP, "numbers per relay rule")
# Appendix A: placement study, Figs. 14-27 (per job group: Fat-tree, Dragonfly+, HyperX; delay, then CDF)
fig = 14
for g in ("single", "concurrent"):
    for t, tname in (("Fat_Tree", "Fat-tree"), ("Dragonflyplus", "Dragonfly+"), ("HyperX", "HyperX")):
        for k, kname in (("delay", "per-pair delay percentiles"), ("cdf", "edge-load CDF")):
            stem = f"{t}_{g}_{k}"
            tex_with_data(W / "appendix" / f"{stem}.tex", f"Fig. {fig}", f"Appendix A, {tname}, {g} job, {kname}")
            put(W / "appendix" / f"{stem}.png", "png", f"Fig. {fig}", "PNG")
            fig += 1
for g in ("single", "concurrent"):
    tex_with_data(W / "appendix" / f"tail_latency_bars_{g}.tex", f"Fig. {fig}", f"Appendix A, P99 delay bars, {g} job")
    put(W / "appendix" / f"tail_latency_bars_{g}.png", "png", f"Fig. {fig}", "PNG")
    fig += 1
assert fig == 28, fig
put(W / "appendix" / "seed_averaged_full.csv", "data", "Figs. 14-27", "the table every Appendix A figure is drawn from")
# Appendix B: network cost, static power, energy, Figs. 28-35 and Tables 3-5
pce = W / "power_cost_energy"
for stem, what in (
        ("fig_cost_vs_n", "network cost vs n, ports as used (band: transceiver/port price ratio)"),
        ("fig_cost_port_charging", "network cost, ports as used vs rounded to a standard radix"),
        ("fig_static_power_vs_n", "static network power vs n"),
        ("fig_traffic_energy", "traffic energy per workload"),
        ("fig_energy_static_vs_traffic", "mean static + traffic energy"),
        ("fig_energy_static_vs_traffic_by_tp", "mean static + traffic energy by TP size"),
        ("fig_energy_per_bit_cases", "mean static + traffic energy, two energy-per-bit values"),
        ("fig_energy_scatter", "per-workload static vs traffic energy")):
    tex_with_data(pce / f"{stem}.tex", f"Fig. {fig}", f"Appendix B, {what}")
    put(pce / f"{stem}.png", "png", f"Fig. {fig}", "PNG")
    fig += 1
assert fig == 36, fig
for t, paper, what in (("table_cost_rows", "Table 3", "network cost per n (USD)"),
                       ("table_static_power_rows", "Table 4", "static network power per n (kW)"),
                       ("table_energy_summary", "Table 5", "mean energy per workload at 1024 GPUs")):
    put(pce / f"{t}.tex", "tables", paper, f"Appendix B, {what}")
put(pce / "energy_summary_by_topology.csv", "data", "Table 5", "energy summary")

# consistency checks
used = set()
for f in (O / "figures").glob("*.tex"):
    for csv in re.findall(r"\{Plots/([^}]+\.csv)\}", f.read_text(encoding="utf-8")):
        assert (O / "Plots" / csv).exists(), (f.name, csv)
        used.add(csv)
unused = {p.name for p in (O / "Plots").glob("*.csv")} - used
assert not unused, f"unused CSVs in Plots/: {unused}"
pd.DataFrame(man).to_csv(O / "MANIFEST.csv", index=False)
print(f"overleaf: {len(list((O / 'figures').glob('*.tex')))} figure .tex, {len(used)} CSVs, "
      f"{len(list((O / 'png').glob('*.png')))} PNGs, {len(list((O / 'tables').glob('*.tex')))} tables")
