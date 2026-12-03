"""
Figs. 8-9 (1024 GPUs, 55 workloads): ECMP edge loads and per-pair delay.

Graphs: Fat-tree paperlib.instances.go_fat_tree(1024); HyperX built per workload; Dragonfly+.
The three topologies of a workload are routed together because the delay model uses one capacity per workload,
max(3.5e13, 1.5 x heaviest link of all three topologies).

Repo functions used (graph_overloading/assign_and_plot.py): assign_od_to_edges_shortest,
annotate_graph_with_loads, get_edge_load_stats, compute_gpu_to_gpu_delay_df,
load_and_compare_delay_percentiles, plot_edge_load_cdf_multiple; graph_overload_analyzer.load_csv_to_csr;
topologies.hyperx.HyperX; topologies.dragonfly_plus.DragonflyPlus.

Usage:  python -B s04a_fig08_09_run.py <scratch_dir> [n_procs]
Writes: outputs/work/fig08_09/per_workload_delay_summary/delay_summary_<w>.csv
        outputs/work/fig08_09/per_workload_cdf/cdf_<w>.csv
        outputs/work/fig08_09/per_workload_links/<topology>__<w>.npz   (per-link loads, for Fig. 8 with one link per HBI)
        outputs/work/fig08_09/run_log.txt
The large per-pair delay matrices go to <scratch_dir> and are deleted after each workload.
"""
import shutil
import sys
import time
from copy import deepcopy
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib.instances import go_fat_tree  # noqa: E402

from assign_and_plot import (  # noqa: E402
    annotate_graph_with_loads, assign_od_to_edges_shortest, compute_gpu_to_gpu_delay_df,
    get_edge_load_stats, load_and_compare_delay_percentiles, plot_edge_load_cdf_multiple,
)
from graph_overload_analyzer import load_csv_to_csr  # noqa: E402
from topologies.dragonfly_plus import DragonflyPlus  # noqa: E402
from topologies.hyperx import HyperX  # noqa: E402

N = 1024
SCRATCH = Path(sys.argv[1]).resolve() / "fig08_09"
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 5
WORK = P.work_dir("fig08_09")
SUMMARY = WORK / "per_workload_delay_summary"
CDF = WORK / "per_workload_cdf"
LINKS = WORK / "per_workload_links"


def save_links(G, topo: str, w: str) -> None:
    """Per-link ECMP loads of one workload and topology (read by s04d for Fig. 8 with one link per HBI):
    load of every directed link, and the HBI it belongs to (GPU-GPU link inside HBI c -> c; any other link -> -1).
    GPUs are the integer nodes 0..N-1. Does not modify G."""
    gpu = lambda x: isinstance(x, (int, np.integer)) and 0 <= x < N
    rows = [(a, b, d["load"]) for a, b, d in G.edges(data=True)]
    hbi_id = np.array([a // 8 if (gpu(a) and gpu(b)) else -1 for a, b, _ in rows], dtype=np.int32)
    assert all(a // 8 == b // 8 for a, b, _ in rows if gpu(a) and gpu(b)), "GPU-GPU link across HBIs"
    assert int((hbi_id >= 0).sum()) == 7 * N, "expected one 28-link (56 directed) mesh per 8-GPU HBI"
    load = np.array([l for _, _, l in rows], dtype=np.float64)
    np.savez_compressed(LINKS / f"{topo.replace(' ', '_').replace('+', 'plus')}__{w}.npz", load=load, hbi_id=hbi_id)


def run_one(w: str) -> str:
    t0 = time.time()
    csv = str(P.MATRICES / f"{w}.csv")
    OD = load_csv_to_csr(Path(csv))
    assert OD.shape[0] == N, (w, OD.shape)
    wdir, cdir = SCRATCH / w, SCRATCH / "cdf"
    if wdir.exists():                       # leftovers of an interrupted run: load_and_compare_delay_percentiles globs wdir
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)
    cdir.mkdir(parents=True, exist_ok=True)
    base = {
        "Fat Tree": go_fat_tree(N),
        "HyperX": HyperX(num_nodes=N, router_ports=256, endpoints_per_router=8, aggregate_tp_groups=False,
                         transport_csv_path=csv, link_capacity=1.0, link_weight=1.0).convert_to_networkx(),
        "Dragonfly+": DragonflyPlus(num_nodes=N, router_ports=256, gpus_per_leaf=8, inter_group_variant="medium",
                                    link_capacity=1.0, link_weight=1.0).convert_to_networkx(),
    }
    graphs, loads, maxes = {}, {}, {}
    cap = 3.5e13
    for topo, G0 in base.items():
        G = deepcopy(G0)
        el = assign_od_to_edges_shortest(G, OD, weight="weight", split_equal_shortest=True, num_endpoints=N)
        annotate_graph_with_loads(G, el, capacity=None)
        save_links(G, topo, w)
        maxes[topo] = get_edge_load_stats(G)["max"]
        cap = max(cap, maxes[topo] * 1.5)
        graphs[topo], loads[topo] = G, el
    for topo, G in graphs.items():
        annotate_graph_with_loads(G, loads[topo], capacity=cap)
        compute_gpu_to_gpu_delay_df(G, OD, num_endpoints=N, split_equal_shortest=False,
                                    bandwidth_bytes_per_sec=50e9, alpha_per_hop_sec=0.0,
                                    save_dir=str(wdir), filename=f"{topo.replace(' ', '_')}_{w}_delay.csv")
    plot_edge_load_cdf_multiple(graphs, title=f"Edge-load CDF - {w} (equal_spread)", use_log_x=True,
                                save_dir=str(cdir), include_zeros=True, filename=str(cdir / f"cdf_{w}.png"))
    load_and_compare_delay_percentiles(str(wdir), workload_name=w)
    shutil.copy2(wdir / f"delay_summary_{w}.csv", SUMMARY / f"delay_summary_{w}.csv")
    shutil.copy2(cdir / f"cdf_{w}.csv", CDF / f"cdf_{w}.csv")
    shutil.rmtree(wdir)
    mx = "  ".join(f"max[{k}]={v:.4e}" for k, v in maxes.items())
    return f"{w}  capacity={cap:.4e}  {mx}  {time.time() - t0:.0f}s"


if __name__ == "__main__":
    SUMMARY.mkdir(parents=True, exist_ok=True)
    CDF.mkdir(parents=True, exist_ok=True)
    LINKS.mkdir(parents=True, exist_ok=True)
    names = P.workloads()
    with open(WORK / "run_log.txt", "w", encoding="utf-8") as log, Pool(NPROC) as pool:
        log.write(f"{len(names)} workloads, {NPROC} processes\n")
        for i, msg in enumerate(pool.imap_unordered(run_one, names), 1):
            log.write(f"[{i}/{len(names)}] {msg}\n"); log.flush()
        log.write("DONE\n")
    print("DONE")
