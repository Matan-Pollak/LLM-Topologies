"""
Component counts (switches, ports, links, transceivers) and the Rail-only cost / power
formulas (Wang et al., HOTI 2024, eq. 4-5):

    cost  = price_port * ports + price_xcvr * transceivers
    power = watt_port  * ports + watt_xcvr  * transceivers

A topology is described by its *switch classes*: (name, how many switches, ports used per
switch). HBI links are identical in every topology and are never charged.

Two port-charging modes:
    "used"    - every switch is charged for the ports it actually uses (main rows)
    "rounded" - every switch is charged as the next standard radix (Rail-only charges the
                full radix of each switch; this is the like-for-like variant)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, comb, prod
from typing import List, Tuple

TOPOLOGIES = ["Fat-tree", "Dragonfly+", "HyperX"]
BASELINE = "Rail-only"


@dataclass
class Components:
    topology: str
    n: int
    config: str
    classes: List[Tuple[str, int, int]] = field(default_factory=list)  # (name, count, used ports)
    links_gpu_sw: int = 0
    links_sw_sw: int = 0

    @property
    def switches(self) -> int:
        return sum(c for _, c, _ in self.classes)

    @property
    def ports_used(self) -> int:
        return sum(c * d for _, c, d in self.classes)

    @property
    def max_radix_needed(self) -> int:
        return max(d for _, _, d in self.classes)

    @property
    def links(self) -> int:
        return self.links_gpu_sw + self.links_sw_sw

    def ports_rounded(self, radices: List[int]) -> int:
        tot = 0
        for name, c, d in self.classes:
            fit = [r for r in sorted(radices) if r >= d]
            if not fit:
                raise ValueError(f"{self.topology} n={self.n}: {name} needs {d} ports > largest standard radix")
            tot += c * fit[0]
        return tot

    def ports(self, mode: str, params: dict) -> int:
        if mode == "used":
            return self.ports_used
        if mode == "rounded":
            return self.ports_rounded(params["switch_pricing"]["standard_radices"])
        raise ValueError(mode)

    def transceivers(self, params: dict) -> int:
        t = params["transceivers_per_link"]
        return t["gpu_switch"] * self.links_gpu_sw + t["switch_switch"] * self.links_sw_sw

    def check(self) -> None:
        # every GPU-switch link uses 1 switch port, every switch-switch link uses 2
        assert self.ports_used == self.links_gpu_sw + 2 * self.links_sw_sw, (self.topology, self.n)


# ----------------------------------------------------------------------------- closed forms
def fat_tree(n: int, p: int, r: int, s: int, u: int) -> Components:
    c = Components("Fat-tree", n, f"p={p}, r={r}, (s,u)=({s},{u})")
    c.classes = [("rail", p * r, n // (p * r) + s), ("spine", p * s, r + u), ("super-spine", u, s * p)]
    c.links_gpu_sw, c.links_sw_sw = n, (r * s + s * u) * p
    c.check()
    return c


def dragonfly_plus(n: int, a: int, gpus_per_leaf: int = 8) -> Components:
    g = n // (a * gpus_per_leaf)
    c = Components("Dragonfly+", n, f"g={g}, a={a}")
    c.classes = [("leaf", a * g, gpus_per_leaf + a), ("spine", a * g, a + (g - 1))]
    c.links_gpu_sw, c.links_sw_sw = n, a * a * g + a * comb(g, 2)
    c.check()
    return c


def hyperx(n: int, dims: Tuple[int, ...], gpus_per_switch: int = 8) -> Components:
    R = prod(dims)
    if R * gpus_per_switch != n:
        raise ValueError(f"HyperX dims {dims} x {gpus_per_switch} != n={n}")
    c = Components("HyperX", n, "x".join(str(d) for d in dims))
    c.classes = [("switch", R, gpus_per_switch + sum(d - 1 for d in dims))]
    c.links_gpu_sw = n
    c.links_sw_sw = sum((R // d) * comb(d, 2) for d in dims)
    c.check()
    return c


def rail_only(n: int, num_rails: int = 8, max_radix: int = 128) -> Components:
    """K rails, each a full-bisection network over the n/K GPUs of that rail (Rail-only Sec. IV-A).
    One switch if it fits in max_radix, otherwise a 2-tier Clos (leaf: half down / half up)."""
    m = n // num_rails
    c = Components(BASELINE, n, "")
    if m <= max_radix:
        c.config = f"{num_rails} rails x 1 switch"
        c.classes = [("rail", num_rails, m)]
        c.links_gpu_sw = n
    else:
        down = max_radix // 2
        leaves = ceil(m / down)
        uplinks = m                                   # full bisection: uplinks = downlinks
        spines = ceil(uplinks / max_radix)
        if leaves > max_radix:
            raise ValueError("rail needs more than 2 tiers; extend rail_only()")
        c.config = f"{num_rails} rails x ({leaves} leaf + {spines} spine)"
        c.classes = [("rail-leaf", num_rails * leaves, ceil(m / leaves) + ceil(uplinks / leaves)),
                     ("rail-spine", num_rails * spines, ceil(uplinks / spines))]
        c.links_gpu_sw, c.links_sw_sw = n, num_rails * uplinks
    c.check()
    return c


def table_instance(topology: str, n: int, params: dict) -> Components:
    """The Table 1 instance of `topology` at n GPUs (or the Rail-only baseline)."""
    t1 = params["table1"]
    if topology == "Fat-tree":
        from .fat_tree_table import table_fat_tree_config
        return fat_tree(n, **table_fat_tree_config(n, params))
    if topology == "Dragonfly+":
        return dragonfly_plus(n, t1["dragonfly_leaves_per_group"])
    if topology == "HyperX":
        return hyperx(n, tuple(t1["hyperx_dims"][str(n)]))
    if topology == BASELINE:
        ro = params["rail_only_baseline"]
        return rail_only(n, ro["num_rails"], ro["max_radix"])
    raise ValueError(topology)


# ----------------------------------------------------------------------------- from a built graph
def from_graph(G, n: int, topology: str, config: str = "") -> Components:
    """Count components directly on a built graph (GPUs are nodes 0..n-1). Switches with the
    same port count are grouped into one class."""
    und = {(min(a, b), max(a, b)) for a, b in G.edges() if a != b}
    deg: dict = {}
    c = Components(topology, n, config)
    for a, b in und:
        if b < n:                                      # GPU-GPU (HBI): not charged
            continue
        if a < n:
            c.links_gpu_sw += 1
            deg[b] = deg.get(b, 0) + 1
        else:
            c.links_sw_sw += 1
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
    by_deg: dict = {}
    for d in deg.values():
        by_deg[d] = by_deg.get(d, 0) + 1
    c.classes = [(f"deg{d}", k, d) for d, k in sorted(by_deg.items())]
    c.check()
    return c


# ----------------------------------------------------------------------------- formulas
def cost_usd(c: Components, params: dict, mode: str = "used", price_ratio: float | None = None) -> float:
    pp = params["cost"]["price_per_switch_port_usd"]
    pt = params["cost"]["price_per_transceiver_usd"] if price_ratio is None else price_ratio * pp
    return pp * c.ports(mode, params) + pt * c.transceivers(params)


def static_power_w(c: Components, params: dict, mode: str = "used") -> float:
    pw = params["power"]
    return pw["watts_per_switch_port"] * c.ports(mode, params) + pw["watts_per_transceiver"] * c.transceivers(params)
