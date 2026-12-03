"""
Placement-aware topology study (Pipeline 2 / edge-load side).

Models a fixed FABRIC_SIZE-GPU datacenter and asks how *where* a job's GPUs sit
(near / far / random) and *co-scheduling a second job* (concurrent) change the
per-topology edge-load, percentile and delay curves.

Every job is embedded (via ``placement.embed_od``) into a FABRIC_SIZE x FABRIC_SIZE OD
so all three topologies (Fat Tree, Dragonfly+, HyperX) are analyzed uniformly at
FABRIC_SIZE. The three physical fabrics are built once and reused across scenarios.

Run:  python run_placement_study.py
Outputs under: edge_load_comparisons/placement_study/
"""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import numpy as np

from assign_and_plot import (
    annotate_graph_with_loads,
    assign_od_to_edges_shortest,
    compute_gpu_to_gpu_delay_df,
    get_edge_load_stats,
    load_and_compare_delay_percentiles,
    plot_delay_percentiles_from_csv,
    plot_edge_load_cdf_multiple,
    plot_edge_load_percentiles_multiple,
    plot_shortest_path_heatmap,
)
from topologies.dragonfly_plus import DragonflyPlus
from topologies.fat_tree import FatTree
from topologies.hyperx import HyperX

import placement as P

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

FABRIC_SIZE = 1024
THIS_DIR = Path(__file__).resolve().parent
# Resolve the matrices dir relative to the repo (portable; the analyzer hardcodes a
# collaborator's macOS path).
MATRICES_DIR = (THIS_DIR / ".." / ".." / "simai" / "final_output" / "matrices").resolve()

# HyperX fabric is Megatron-derived; build the fixed datacenter layout from a 1024
# reference workload. This reference *is* the datacenter's HyperX router grid.
HYPERX_REFERENCE_WORKLOAD = (
    "gpt_13B-world_size1024-tp16-pp2-ep1-gbs2048-mbs1-seq4096-MOE-False-GEMM-False-flash_attn-False"
)

# The small job whose placement we vary (only real world_size128 matrix available).
SMALL_JOB_WORKLOAD = (
    "gpt_13B-world_size128-tp2-pp4-ep1-gbs4096-mbs2-seq2048-MOE-False-GEMM-False-flash_attn-False"
)
SMALL_JOB_SIZE = 128

# Second job for the concurrent scenario (a 512-GPU job co-scheduled with the 128 job).
LARGE_JOB_WORKLOAD = (
    "gpt_13B-world_size512-tp8-pp8-ep1-gbs1024-mbs1-seq4096-MOE-False-GEMM-False-flash_attn-False"
)
LARGE_JOB_SIZE = 512

ROUTER_PORTS = 256
BANDWIDTH_BYTES_PER_SEC = 50e9
RANDOM_SEED = 0

OUT_ROOT = THIS_DIR / "edge_load_comparisons" / "placement_study"

# Toggle the expensive per-pair delay + heatmap passes if you only want load curves.
COMPUTE_DELAY = True
COMPUTE_HEATMAPS = True


def _csv_path(workload_name: str) -> str:
    p = MATRICES_DIR / f"{workload_name}.csv"
    if not p.is_file():
        raise FileNotFoundError(f"Transport CSV not found: {p}")
    return str(p)


def _load_job_od(workload_name: str):
    """Load a job's transport matrix as a CSR OD (uses the analyzer's robust loader)."""
    from graph_overload_analyzer import load_csv_to_csr  # reuse existing loader

    return load_csv_to_csr(Path(_csv_path(workload_name)))


# --------------------------------------------------------------------------------------
# Fabric construction (once)
# --------------------------------------------------------------------------------------

def build_fixed_fabrics():
    """Build the three FABRIC_SIZE-GPU physical fabrics once (the 'datacenter')."""
    print(f"🏗️  Building fixed {FABRIC_SIZE}-GPU fabrics ...")
    fat_tree = FatTree(
        num_nodes=FABRIC_SIZE, switch_ports=128, node_size=8,
        link_capacity=1.0, link_weight=1.0,
    ).convert_to_networkx()

    dragonfly = DragonflyPlus(
        num_nodes=FABRIC_SIZE, router_ports=ROUTER_PORTS, gpus_per_leaf=8,
        inter_group_variant="medium", link_capacity=1.0, link_weight=1.0,
    ).convert_to_networkx()

    hyperx = HyperX(
        num_nodes=FABRIC_SIZE, router_ports=ROUTER_PORTS, endpoints_per_router=8,
        aggregate_tp_groups=False,
        transport_csv_path=_csv_path(HYPERX_REFERENCE_WORKLOAD),
        link_capacity=1.0, link_weight=1.0,
    ).convert_to_networkx()

    return {"Fat Tree": fat_tree, "HyperX": hyperx, "Dragonfly+": dragonfly}


# --------------------------------------------------------------------------------------
# Scenario OD construction
# --------------------------------------------------------------------------------------

def build_scenarios():
    """
    Return {scenario_name: (embedded_OD_csr, node_sets)} where node_sets is a list of
    physical node-id lists (one per job) used for verification.
    """
    small = _load_job_od(SMALL_JOB_WORKLOAD)
    assert small.shape[0] == SMALL_JOB_SIZE, small.shape

    scenarios = {}

    for kind in ("near", "far", "dispersed", "random"):
        ids = P.make_placement(kind, SMALL_JOB_SIZE, FABRIC_SIZE, seed=RANDOM_SEED)
        od = P.embed_od(small, ids, FABRIC_SIZE)
        P.verify_embedding(small, od, ids)
        scenarios[kind] = (od, [ids])

    # Concurrent: a large 512-GPU job co-scheduled with the 128-GPU job, three ways.
    large = _load_job_od(LARGE_JOB_WORKLOAD)
    assert large.shape[0] == LARGE_JOB_SIZE, large.shape
    for ckind in ("separate", "interleaved", "dispersed", "random"):
        ids_large, ids_small = P.concurrent_placements(
            ckind, LARGE_JOB_SIZE, SMALL_JOB_SIZE, FABRIC_SIZE, seed=RANDOM_SEED
        )
        comb = P.combine_jobs([(large, ids_large), (small, ids_small)], FABRIC_SIZE)
        P.verify_disjoint_blocks(comb, [ids_large, ids_small], [float(large.sum()), float(small.sum())])
        scenarios[f"concurrent_{ckind}"] = (comb, [ids_large, ids_small])

    print(f"📦 Built {len(scenarios)} scenarios: {list(scenarios)}")
    return scenarios


# --------------------------------------------------------------------------------------
# Routing + analysis
# --------------------------------------------------------------------------------------

def route_all(fabrics, scenarios):
    """
    Return graphs[scenario][topology] = routed+annotated graph copy.
    Uses ECMP-style equal spread (matches the analyzer's 'equal_spread' variant).
    """
    graphs: dict[str, dict[str, object]] = {}
    for scen, (od, _node_sets) in scenarios.items():
        graphs[scen] = {}
        for topo, base in fabrics.items():
            G = deepcopy(base)
            edge_load = assign_od_to_edges_shortest(
                G, od, weight="weight", split_equal_shortest=True, num_endpoints=FABRIC_SIZE
            )
            annotate_graph_with_loads(G, edge_load, capacity=None)
            stats = get_edge_load_stats(G)
            print(f"   {scen:11s} {topo:11s} max_load={stats['max']:.3e} "
                  f"nonzero_edges={stats['num_nonzero']}")
            graphs[scen][topo] = G
    return graphs


# --------------------------------------------------------------------------------------
# Plot groupings
# --------------------------------------------------------------------------------------

def plot_by_topology(graphs, out_dir: Path):
    """
    Per topology, curves = placements. Single-job (128 GPUs) and concurrent (640 GPUs)
    are DIFFERENT workloads, so they get separate figures - never co-plotted (comparing
    across a 5x traffic difference would rank job size, not placement).
    """
    scenarios = list(graphs.keys())
    groups = {
        "single": [s for s in scenarios if not s.startswith("concurrent")],
        "concurrent": [s for s in scenarios if s.startswith("concurrent")],
    }
    topos = next(iter(graphs.values())).keys()
    d = out_dir / "by_topology"
    d.mkdir(parents=True, exist_ok=True)
    for topo in topos:
        safe = topo.replace(" ", "_").replace("+", "plus")
        for gname, scens in groups.items():
            by_scen = {scen: graphs[scen][topo] for scen in scens}
            plot_edge_load_cdf_multiple(
                by_scen,
                title=f"{topo} edge-load CDF - {gname}-job placements (loaded links only)",
                use_log_x=True, include_zeros=False, save_dir=str(d),
                filename=f"cdf_{safe}_{gname}.png",
            )
            plot_edge_load_percentiles_multiple(
                by_scen,
                title=f"{topo} edge-load percentiles - {gname}-job placements (loaded links only)",
                use_log_y=True, include_zeros=False, save_dir=str(d),
                filename=f"percentiles_{safe}_{gname}.png",
            )


def plot_by_placement(graphs, out_dir: Path):
    """One figure per placement; curves = topologies (the existing comparison style)."""
    for scen, by_topo in graphs.items():
        d = out_dir / "by_placement"
        d.mkdir(parents=True, exist_ok=True)
        plot_edge_load_cdf_multiple(
            by_topo, title=f"Edge-load CDF - {scen} placement (loaded links only)",
            use_log_x=True, include_zeros=False, save_dir=str(d),
            filename=f"cdf_{scen}_by_topology.png",
        )
        plot_edge_load_percentiles_multiple(
            by_topo, title=f"Edge-load percentiles - {scen} placement (loaded links only)",
            use_log_y=True, include_zeros=False, save_dir=str(d),
            filename=f"percentiles_{scen}_by_topology.png",
        )


def compute_delay_and_heatmaps(graphs, scenarios, out_dir: Path):
    for scen, by_topo in graphs.items():
        od, _ = scenarios[scen]
        delay_dir = out_dir / scen / "delay"
        heat_dir = out_dir / scen / "heatmaps"
        if COMPUTE_DELAY:
            delay_dir.mkdir(parents=True, exist_ok=True)
            for topo, G in by_topo.items():
                compute_gpu_to_gpu_delay_df(
                    G, od, num_endpoints=FABRIC_SIZE, split_equal_shortest=False,
                    bandwidth_bytes_per_sec=BANDWIDTH_BYTES_PER_SEC, alpha_per_hop_sec=0.0,
                    save_dir=str(delay_dir),
                    filename=f"{topo.replace(' ', '_')}_{scen}_delay.csv",
                )
            pct = load_and_compare_delay_percentiles(str(delay_dir), workload_name=scen)
            pct_path = delay_dir / f"percentiles_{scen}.csv"
            pct.to_csv(pct_path)
            plot_delay_percentiles_from_csv(
                str(pct_path), title=f"Delay percentiles - {scen}",
                save_dir=str(delay_dir), filename=f"delay_percentiles_{scen}.png",
            )
        if COMPUTE_HEATMAPS:
            heat_dir.mkdir(parents=True, exist_ok=True)
            for topo, G in by_topo.items():
                plot_shortest_path_heatmap(
                    G, num_endpoints=FABRIC_SIZE,
                    title=f"{topo} latency heatmap - {scen}",
                    x_label="Target GPU", y_label="Source GPU",
                    save_dir=str(heat_dir), filename=f"{topo.replace(' ', '_')}_{scen}.png",
                )


# --------------------------------------------------------------------------------------

def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fabrics = build_fixed_fabrics()
    scenarios = build_scenarios()
    print("🚦 Routing scenarios onto fabrics ...")
    graphs = route_all(fabrics, scenarios)
    print("📊 Plotting (by topology / by placement) ...")
    plot_by_topology(graphs, OUT_ROOT)
    plot_by_placement(graphs, OUT_ROOT)
    if COMPUTE_DELAY or COMPUTE_HEATMAPS:
        print("📈 Delay percentiles + heatmaps ...")
        compute_delay_and_heatmaps(graphs, scenarios, OUT_ROOT)
    print(f"✅ Done. Outputs under {OUT_ROOT}")


if __name__ == "__main__":
    main()
