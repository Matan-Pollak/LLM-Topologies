"""Load the cached routing summaries (outputs/cache/summary/*.json) as one long DataFrame:
one row per (workload, topology), energies and powers already evaluated with params.json."""
from __future__ import annotations

import json
import re

import pandas as pd

from . import paths, counts as C

SIM_NOTE = ("Fat-tree: the paper's instance (512-GPU partitions, 8 rails and 1 spine each, 1 super-spine); "
            "HyperX uses per-workload dims (TP/8, PP, DP).")


def load(params: dict | None = None) -> pd.DataFrame:
    P = params or paths.load_params()
    files = sorted((paths.CACHE_DIR / "summary").glob("*.json"))
    if not files:
        raise SystemExit("No cached routing results. Run:  python -m common.route_workloads")
    te, pw = P["traffic_energy"], P["power"]
    e_net, e_hbi = te["energy_per_bit_per_network_hop_joule"], te["energy_per_bit_per_hbi_hop_joule"]
    n = P["simulation"]["world_size"]
    ro = C.table_instance(C.BASELINE, n, P)
    rows = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        name = d["workload"]
        m = re.search(r"^(.*?)-world_size(\d+)-tp(\d+)-pp(\d+)", name)
        model, ws, tp, pp = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        common = {"workload": name, "model": model, "tp": tp, "pp": pp, "dp": ws // (tp * pp)}
        for topo, t in d["topologies"].items():
            p_static = pw["watts_per_switch_port"] * t["ports_used"] + pw["watts_per_transceiver"] * t["transceivers"]
            r = dict(common, topology=topo, config=t["config"], switches=t["switches"],
                     ports_used=t["ports_used"], transceivers=t["transceivers"],
                     max_radix_needed=t["max_radix_needed"], static_power_w=p_static,
                     network_byte_hops=t["network_byte_hops"], hbi_byte_hops=t["hbi_byte_hops"],
                     traffic_energy_j=8 * (e_net * t["network_byte_hops"] + e_hbi * t["hbi_byte_hops"]),
                     max_link_load_bytes=t["max_link_load"])
            r.update({f"delay_{k}_s": v for k, v in t["delay_pcts_s"].items()})
            for ph, x in t["phases"].items():
                if ph != "Total":
                    r[f"traffic_energy_{ph}_j"] = 8 * (e_net * x["network_byte_hops"] + e_hbi * x["hbi_byte_hops"])
            rows.append(r)
        # Rail-only, analytic (cannot be routed by the ECMP router, which forbids the GPU/HBI
        # forwarding Rail-only relies on): every pair outside its HBI domain crosses exactly one
        # rail switch = 2 network hops (cross-rail pairs additionally forward inside an HBI domain).
        tot = d["topologies"]["Fat-tree"]["phases"]["Total"]
        net = 2.0 * (tot["bytes"] - tot["hbi_byte_hops"])
        rows.append(dict(common, topology=C.BASELINE, config=ro.config, switches=ro.switches,
                         ports_used=ro.ports_used, transceivers=ro.transceivers(P),
                         max_radix_needed=ro.max_radix_needed, static_power_w=C.static_power_w(ro, P),
                         network_byte_hops=net, hbi_byte_hops=float("nan"),
                         traffic_energy_j=8 * e_net * net))
    return pd.DataFrame(rows)
