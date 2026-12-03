"""Graph construction for the simulated (1024-GPU) instances.

    Fat-tree   : common/fat_tree_table.py with the paper's configuration (params.json -> table1.fat_tree)
    Dragonfly+ : graph_overloading builder (equals the Table 1 instance: a=4)
    HyperX     : graph_overloading builder, dimensions (TP/8, PP, DP) derived per workload
"""
from __future__ import annotations

from . import paths
from .fat_tree_table import FatTreeTable, table_fat_tree_config
from topologies.dragonfly_plus import DragonflyPlus
from topologies.hyperx import HyperX

SIM_TOPOLOGIES = ["Fat-tree", "Dragonfly+", "HyperX"]


def build_fat_tree(n: int, params: dict):
    return FatTreeTable(n, **table_fat_tree_config(n, params)).convert_to_networkx()


def build_dragonfly(n: int, params: dict):
    a = params["table1"]["dragonfly_leaves_per_group"]
    return DragonflyPlus(num_nodes=n, router_ports=256, gpus_per_leaf=8, group_size=2 * a,
                         inter_group_variant="medium").convert_to_networkx()


def build_hyperx_for_workload(n: int, workload_name: str):
    """graph_overloading's Megatron-aware builder; only the file *name* is parsed (tp/pp/world_size)."""
    return HyperX(num_nodes=n, router_ports=256, endpoints_per_router=8, aggregate_tp_groups=False,
                  transport_csv_path=str(paths.MATRICES_DIR / f"{workload_name}.csv")).convert_to_networkx()


def build_hyperx_dims(n: int, dims):
    """HyperX with explicit dims (S1,S2,S3) through the graph_overloading builder, by synthesising a
    file name with tp=8*S1, pp=S2 (=> dp=S3). Used only for count checks."""
    s1, s2, s3 = dims
    fake = f"x-world_size{n}-tp{8 * s1}-pp{s2}-ep1.csv"
    return HyperX(num_nodes=n, router_ports=256, endpoints_per_router=8,
                  transport_csv_path=fake).convert_to_networkx()
