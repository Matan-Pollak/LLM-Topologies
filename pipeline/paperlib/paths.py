"""Paths and import wiring. Importing this module makes the model code importable:

  topologies_for_llm/graph_overloading/   builders, ECMP routing, delay model, placement study
  topologies_for_llm/                     (so `power_cost_energy.common.*` resolves)
  abstract_topology_analysis/             Section 6 code: Topology_Gen, Heatmaps, Shortest_Path, Workload_Analysis
  numerical_outputs/placement_study/      the Appendix A TikZ exporter

The model code resolves its own relative paths (e.g. graph_overloading's ../../simai/final_output/matrices)
inside this repo and is only read by the pipeline. Every output goes under outputs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                 # repo root
PIPE = ROOT / "pipeline"
TFL = ROOT / "topologies_for_llm"
GO = TFL / "graph_overloading"
PCE = TFL / "power_cost_energy"
SEC6 = ROOT / "abstract_topology_analysis"
NUMOUT = ROOT / "numerical_outputs"
MATRICES = ROOT / "simai" / "final_output" / "matrices"
WORKLOADS_TXT = NUMOUT / "common" / "workloads.txt"        # the 55 workloads of Figs 7-9

OUT = ROOT / "outputs"
WORK = OUT / "work"                                         # every intermediate output, checks, logs
OVERLEAF = OUT / "overleaf"                                 # copy-paste-ready package
CACHE = OUT / "cache"                                       # Section 6 and Appendix A aggregates

for _p in (str(NUMOUT / "placement_study"), str(SEC6), str(TFL), str(GO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def work_dir(*parts: str) -> Path:
    """outputs/work/<parts...>, created on demand."""
    d = WORK.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def workloads() -> list[str]:
    return [l.strip() for l in WORKLOADS_TXT.read_text().splitlines() if l.strip()]
