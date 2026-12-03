"""
Placement-aware topology study (Pipeline 1 / hop-weighted overhead side).

Reproduces the analytic hop models from ``Topologies Runtime.py`` (Fat_Tree_latency,
Rail_Only_latency, dragonFlyP_latency, HyperX_latency_8_nodes_under_switch) but
parameterized by:
  - a fixed fabric geometry (FABRIC_GPUS) used for topology geometry, and
  - a placement array mapping job rank -> physical fabric node.

Overhead of a job = sum over nonzero OD[i,j] of  hops(place[i], place[j]) * OD[i,j].
For the concurrent scenario, overhead is additive across the two jobs (Pipeline 1 is
hop-weighted bytes; it has no link-contention term — contention appears only in the
Pipeline 2 edge-load curves, see run_placement_study.py).

The hop formulas are kept byte-for-byte faithful to ``Topologies Runtime.py``; the only
change is the placement indirection and using FABRIC_GPUS for HyperX dimensions.

Run:  python run_placement_overhead.py
"""
from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

import placement as P

# --------------------------------------------------------------------------------------
# Geometry constants (mirror Topologies Runtime.py)
# --------------------------------------------------------------------------------------
FABRIC_GPUS = 1024
N_HBI = 8                       # GPUs per HBI / compute node
SWITCH_DOWN_LINKS = 64          # nodes per Fat Tree block (rail-domain)
DRAGONFLY_PLUS_GROUP_LEAF_COUNT = 4

THIS_DIR = Path(__file__).resolve().parent
MATRICES_DIR = (THIS_DIR / ".." / ".." / "simai" / "final_output" / "matrices").resolve()

SMALL_JOB_WORKLOAD = (
    "gpt_13B-world_size128-tp2-pp4-ep1-gbs4096-mbs2-seq2048-MOE-False-GEMM-False-flash_attn-False"
)
SMALL_JOB_SIZE = 128
LARGE_JOB_WORKLOAD = (
    "gpt_13B-world_size512-tp8-pp8-ep1-gbs1024-mbs1-seq4096-MOE-False-GEMM-False-flash_attn-False"
)
LARGE_JOB_SIZE = 512
RANDOM_SEED = 0
N_SEEDS = 20          # random / concurrent_random are averaged over this many seeds


# --------------------------------------------------------------------------------------
# Physical location + hop models (faithful to Topologies Runtime.py)
# A physical node id p maps to (HBI = p // N_HBI, gpu = p % N_HBI).
# --------------------------------------------------------------------------------------

def _loc(p: int) -> Tuple[int, int]:
    return p // N_HBI, p % N_HBI


def fat_tree_hops(pi: int, pj: int) -> int:
    if pi == pj:
        return 0
    hi, gi = _loc(pi)
    hj, gj = _loc(pj)
    if hi == hj:
        return 1                                  # same HBI
    same_block = hi // SWITCH_DOWN_LINKS == hj // SWITCH_DOWN_LINKS
    if gi == gj and same_block:
        return 2                                  # same rail
    if gi != gj and same_block:
        return 4                                  # rail -> spine -> rail
    return 6                                      # cross-block via super-spine


def rail_only_hops(pi: int, pj: int) -> Optional[int]:
    hi, gi = _loc(pi)
    hj, gj = _loc(pj)
    if hi != hj and gi != gj:
        return None                               # unreachable on rail-only
    return fat_tree_hops(pi, pj)


def dragonfly_plus_hops(pi: int, pj: int) -> int:
    if pi == pj:
        return 0
    hi, _ = _loc(pi)
    hj, _ = _loc(pj)
    if hi == hj:
        return 1                                  # same HBI
    if hi // DRAGONFLY_PLUS_GROUP_LEAF_COUNT == hj // DRAGONFLY_PLUS_GROUP_LEAF_COUNT:
        return 4                                  # same group, different HBI
    return 5                                       # different groups


def _minimal_balanced_3d_dims(num_gpus: int, gpus_per_hbi: int = 8) -> Tuple[int, int, int]:
    """Copied from Topologies Runtime.py (minimal-volume, most-balanced 3D router grid)."""
    R = ceil(num_gpus / gpus_per_hbi)
    if R <= 1:
        return (1, 1, 1)
    best = None
    max_sz = ceil(R ** (1 / 3)) + 2
    for Sz in range(1, max_sz + 1):
        max_sy = ceil((R / Sz) ** 0.5) + 2
        for Sy in range(Sz, max_sy + 1):
            Sx = ceil(R / (Sy * Sz))
            if Sx < Sy:
                Sx = Sy
            V = Sx * Sy * Sz
            if V < R:
                continue
            dims = (Sx, Sy, Sz)
            imbalance = Sx - Sz
            spread = (Sx - Sy) ** 2 + (Sy - Sz) ** 2 + (Sx - Sz) ** 2
            cand = (V, imbalance, spread, dims)
            if best is None or cand < best:
                best = cand
    return best[3]


_HYPERX_DIMS = _minimal_balanced_3d_dims(FABRIC_GPUS)


def _router_coords(hbi_idx: int) -> Tuple[int, int, int]:
    sx, sy, sz = _HYPERX_DIMS
    x = hbi_idx // (sy * sz)
    rem = hbi_idx % (sy * sz)
    return x, rem // sz, rem % sz


def hyperx_hops(pi: int, pj: int) -> int:
    if pi == pj:
        return 0
    hi, _ = _loc(pi)
    hj, _ = _loc(pj)
    if hi == hj:
        return 1                                  # same HBI/router
    ix, iy, iz = _router_coords(hi)
    jx, jy, jz = _router_coords(hj)
    return int(ix != jx) + int(iy != jy) + int(iz != jz) + 2


HOP_FUNCS: dict[str, Callable[[int, int], Optional[int]]] = {
    "fat tree": fat_tree_hops,
    "rail only": rail_only_hops,
    "DragonFly+": dragonfly_plus_hops,
    "HyperX": hyperx_hops,
}


# --------------------------------------------------------------------------------------
# Overhead computation
# --------------------------------------------------------------------------------------

def job_overhead(od_csr, node_ids, hop_func) -> Optional[float]:
    """
    Sum hops(place[i], place[j]) * bytes over nonzero OD entries.
    Returns None if any demanded pair is unreachable (rail-only case).
    """
    coo = od_csr.tocoo()
    node_ids = np.asarray(node_ids, dtype=np.int64)
    total = 0.0
    for i, j, b in zip(coo.row, coo.col, coo.data):
        if b == 0 or i == j:
            continue
        h = hop_func(int(node_ids[i]), int(node_ids[j]))
        if h is None:
            return None
        total += h * float(b)
    return total


def _load_job_od(workload_name: str):
    from graph_overload_analyzer import load_csv_to_csr
    p = MATRICES_DIR / f"{workload_name}.csv"
    if not p.is_file():
        raise FileNotFoundError(f"Transport CSV not found: {p}")
    return load_csv_to_csr(p)


def build_scenarios():
    """
    {scenario: [replicate, ...]} where each replicate is a list of (job_od, node_ids)
    jobs. Deterministic scenarios have 1 replicate; the stochastic scenarios (random,
    concurrent_random) have N_SEEDS replicates with different seeds, averaged downstream.
    """
    small = _load_job_od(SMALL_JOB_WORKLOAD)
    scen = {}
    for kind in ("near", "far", "dispersed"):
        ids = P.make_placement(kind, SMALL_JOB_SIZE, FABRIC_GPUS, seed=RANDOM_SEED)
        scen[kind] = [[(small, ids)]]
    scen["random"] = [
        [(small, P.make_placement("random", SMALL_JOB_SIZE, FABRIC_GPUS, seed=s))]
        for s in range(N_SEEDS)
    ]
    large = _load_job_od(LARGE_JOB_WORKLOAD)
    for ckind in ("separate", "interleaved", "dispersed"):
        ids_large, ids_small = P.concurrent_placements(
            ckind, LARGE_JOB_SIZE, SMALL_JOB_SIZE, FABRIC_GPUS, seed=RANDOM_SEED
        )
        scen[f"concurrent_{ckind}"] = [[(large, ids_large), (small, ids_small)]]
    reps = []
    for s in range(N_SEEDS):
        ids_large, ids_small = P.concurrent_placements(
            "random", LARGE_JOB_SIZE, SMALL_JOB_SIZE, FABRIC_GPUS, seed=s
        )
        reps.append([(large, ids_large), (small, ids_small)])
    scen["concurrent_random"] = reps
    return scen


def _replicate_overhead(replicate, hop):
    """Sum hop-weighted overhead over the jobs in one replicate (None if unreachable)."""
    total = 0.0
    for od, ids in replicate:
        o = job_overhead(od, ids, hop)
        if o is None:
            return np.nan
        total += o
    return total


def main() -> None:
    scenarios = build_scenarios()
    rows = []
    std_rows = []
    for scen, replicates in scenarios.items():
        row = {"placement": scen, "seeds": len(replicates)}
        srow = {"placement": scen}
        for topo, hop in HOP_FUNCS.items():
            vals = np.array([_replicate_overhead(rep, hop) for rep in replicates], dtype=float)
            vals = vals[~np.isnan(vals)]          # drop unreachable (e.g. rail only + scatter)
            row[topo] = float(np.mean(vals)) if vals.size else np.nan   # mean over seeds
            srow[topo] = float(np.std(vals)) if vals.size else np.nan
        rows.append(row)
        std_rows.append(srow)

    df = pd.DataFrame(rows).set_index("placement")
    std_df = pd.DataFrame(std_rows).set_index("placement")
    pd.set_option("display.float_format", lambda v: f"{v:.3e}")
    print(f"\nHop-weighted overhead (bytes x hops), fabric = {FABRIC_GPUS} GPUs")
    print(f"(random & concurrent_random averaged over {N_SEEDS} seeds)\n")
    print(df)
    print("\nStd across seeds (0 for deterministic scenarios):")
    for stoch in ("random", "concurrent_random"):
        s = std_df.loc[stoch]
        m = df.loc[stoch]
        print(f"  {stoch:17s} " + "  ".join(
            f"{t}: {m[t]:.3e}+/-{s[t]:.1e} ({100*s[t]/m[t]:.1f}%)" for t in HOP_FUNCS))

    # Sanity: 'near' (packed) is the floor - it must be <= every other single-job
    # placement on every topology. NOTE: 'far' is an even stride-N_HBI scatter (one GPU
    # per HBI, all on slot 0), which RAIL-ALIGNS the job; on rail-based topologies
    # (Fat Tree / rail only) that can beat a random scatter, so far >= random is NOT a
    # universal invariant - only near-is-minimum is.
    print("\nSanity check (near is the floor: near <= far AND near <= random):")
    for topo in HOP_FUNCS:
        n, r, f = df.loc["near", topo], df.loc["random", topo], df.loc["far", topo]
        if np.isnan([n, r, f]).any():
            print(f"  {topo:11s}: n/a (unreachable pairs under this placement)")
            continue
        ok = n <= r and n <= f
        order = "far>random" if f >= r else "random>far (rail-aligned far)"
        print(f"  {topo:11s}: near={n:.3e}  far={f:.3e}  random={r:.3e}  "
              f"[{order}]  ->  {'OK' if ok else 'VIOLATED'}")

    out = THIS_DIR / "edge_load_comparisons" / "placement_study" / "overhead_by_placement.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"\n💾 Saved {out}")


if __name__ == "__main__":
    main()
