"""Paths + import wiring. Importing this module makes the graph_overloading modules importable."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]                 # .../topologies_for_llm/power_cost_energy
REPO_DIR = PKG_DIR.parents[1]
GRAPH_DIR = PKG_DIR.parent / "graph_overloading"
SIMAI_OUT = REPO_DIR / "simai" / "final_output"
MATRICES_DIR = SIMAI_OUT / "matrices"
PHASE_DIRS = {"TP": SIMAI_OUT / "only_tp", "DP": SIMAI_OUT / "only_dp", "PP": SIMAI_OUT / "only_pp"}

OUT_DIR = PKG_DIR / "outputs"
CACHE_DIR = OUT_DIR / "cache"

for _p in (str(PKG_DIR), str(GRAPH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_params() -> dict:
    return json.loads((PKG_DIR / "params.json").read_text(encoding="utf-8"))


def out_dir(name: str) -> Path:
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def workload_names(params: dict | None = None) -> list[str]:
    """The 55 dense 1024-GPU workloads, selected exactly like graph_overload_analyzer.main()."""
    p = params or load_params()
    ws = p["simulation"]["world_size"]
    excl = p["simulation"]["exclude_name_substrings"]
    names = []
    for f in sorted(MATRICES_DIR.glob("*.csv")):
        if f"world_size{ws}-" in f.name and not any(s in f.name for s in excl):
            names.append(f.stem)
    return names
