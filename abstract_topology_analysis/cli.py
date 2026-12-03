"""CLI entry point.

Usage:
  python cli.py list
  python cli.py build      <topology> [--k K | --g G --a A | --L 4x4 | --n N]
  python cli.py csv        <topology> [...sizing as above...] [--overwrite] [--noit]
  python cli.py heatmap    <topology> [...sizing...] [--fail u-v ... | --maxfail [all|s2s]] [--noit]
  python cli.py bar        <topology> [...sizing...] [--fail u-v ... | --maxfail [all|s2s] | --avgfail [all|s2s] | --avgfail-by-type [all|s2s] | --delta-avgfail [all|s2s]] [--noit] [--log]
  python cli.py barcompare --hx-L 4x4x4 --hx-fail u-v
                           --ftd-n N --ftd-p P --ftd-fail u-v
                           --dfp-g G --dfp-a A --dfp-fail u-v [--noit] [--log]
  python cli.py baravgcompare --hx-L 4x4x4 --ftd-n N --ftd-p P --dfp-g G --dfp-a A
                              [--scope all|s2s] [--noit] [--log]
  python cli.py bardeltaavgcompare --hx-L 4x4x4 --ftd-n N --ftd-p P --dfp-g G --dfp-a A
                                   [--scope all|s2s] [--noit] [--log]
  python cli.py idx        <topology> [...sizing...]
  python cli.py table      --n 64 128 256 512 1024 2048
"""

from __future__ import annotations

import argparse
import sys

from Topology_Gen import get, available
from Topology_Gen.constructs import SERVERS_PER_TOR, Topology
from Shortest_Path.compute import build_csv, csv_path_for
from Heatmaps.plot import plot, plot_maxfail, plot_deltamaxfail, plot_deltafail
from Heatmaps.bar import (
    bar_deltafail, bar_deltamaxfail, bar_compare, TopoSpec,
    bar_avgfail, bar_avgfail_by_type, bar_compare_avgfail, AvgSpec,
    bar_delta_avgfail, bar_compare_delta_avgfail,
)


# ---------------------------------------------------------------------------
# Edge-count table: per-topology config presets keyed by total server count.
# Add or change rows here to extend the `table` command; each entry must be a
# config that produces exactly that n.
# ---------------------------------------------------------------------------

FAT_TREE_DIRECT_CFG: dict[int, dict] = {
    64:   {"n": 64,   "p": 1},
    128:  {"n": 128,  "p": 1},
    256:  {"n": 256,  "p": 2},
    512:  {"n": 512,  "p": 4},
    1024: {"n": 1024, "p": 8},
    2048: {"n": 2048, "p": 16},
    4096: {"n": 4096, "p": 32},
}

FAT_TREE_V1_CFG: dict[int, dict] = {
    64:   {"g": 2, "a": 4},
    128:  {"g": 4, "a": 4},
    256:  {"g": 4, "a": 8},
    512:  {"g": 8, "a": 8},
    1024: {"g": 8, "a": 16},
    2048: {"g": 16, "a": 16},
}

DRAGONFLY_PLUS_CFG: dict[int, dict] = {
    64:   {"g": 2, "a": 4},
    128:  {"g": 4, "a": 4},
    256:  {"g": 8, "a": 4},
    512:  {"g": 16, "a": 4},
    1024: {"g": 32, "a": 4},
    2048: {"g": 64, "a": 4},
    4096: {"g": 128, "a": 4},
}

HYPERX_3D_CFG: dict[int, dict] = {
    64:   {"L": (2, 2, 2)},
    128:  {"L": (2, 2, 4)},
    256:  {"L": (2, 4, 4)},
    512:  {"L": (4, 4, 4)},
    1024: {"L": (4, 4, 8)},
    2048: {"L": (4, 8, 8)},
    4096: {"L": (8, 8, 8)},
}

TABLE_TOPOLOGIES = [
    ("fat_tree_direct", FAT_TREE_DIRECT_CFG, lambda c: f"p={c['p']} i={c['n']//(SERVERS_PER_TOR*c['p'])}"),
    ("dragonfly_plus",  DRAGONFLY_PLUS_CFG,  lambda c: f"g={c['g']} a={c['a']}"),
    ("hyperx (3D)",     HYPERX_3D_CFG,       lambda c: "x".join(str(x) for x in c["L"])),
    # ("fat_tree_v1",     FAT_TREE_V1_CFG,     lambda c: f"g={c['g']} a={c['a']}"),
]


def _count_edges(topology: Topology) -> tuple[int, int]:
    """Split a topology's edges into (intra-cluster, inter-cluster)."""
    intra = 0
    for e in topology.iter_edges():
        a, b = e.endpoints
        na, nb = topology.nodes[a], topology.nodes[b]
        if (na.kind == "server" and nb.kind == "server"
                and na.meta_dict["cluster"] == nb.meta_dict["cluster"]):
            intra += 1
    return intra, len(topology.edges) - intra


def edge_count_table(server_counts: list[int]) -> str:
    """Build the edges-by-topology table for the given n values.

    Layout: the first data row is intra-cluster edges (identical across
    topologies for any given n, since every cluster is a fully-meshed K_8).
    Subsequent rows are each topology's *inter-cluster* edge count plus the
    config used to realize that n.
    """
    rows: list[list[str]] = []
    intra_row = ["intra-cluster (all topologies)"]
    topology_rows: list[list[str]] = []
    config_rows: list[list[str]] = []

    for name, cfg_map, fmt in TABLE_TOPOLOGIES:
        topology_rows.append([name])
        config_rows.append([f"  cfg ({name})"])

    for n in server_counts:
        intra_value: int | None = None
        for (name, cfg_map, fmt), trow, crow in zip(TABLE_TOPOLOGIES, topology_rows, config_rows):
            if n not in cfg_map:
                trow.append("-")
                crow.append("no preset")
                continue
            cfg = cfg_map[n]
            cls = get(name.split()[0])  # strip the "(3D)" annotation
            t = cls.from_params(**cfg)
            if t.n != n:
                raise SystemExit(f"preset {name}[{n}] produced n={t.n}, not {n}")
            intra, inter = _count_edges(t)
            if intra_value is None:
                intra_value = intra // 28
                # Changed to div by 28 the num of intra edges
                # All servers in an HBI are considered connected same edge
            elif intra_value != intra // 28:
                raise SystemExit(
                    f"intra mismatch at n={n}: {intra_value} vs {intra} ({name})"
                )
            trow.append(str(inter))
            crow.append(fmt(cfg))
        intra_row.append("-" if intra_value is None else str(intra_value))

    rows.append(intra_row)
    for trow, crow in zip(topology_rows, config_rows):
        rows.append(trow)
        rows.append(crow)

    header = ["topology / n"] + [str(n) for n in server_counts]
    return _format_table(header, rows)


# Two bright blue hues used to alternate row colors; reset clears formatting.
# 256-color ANSI: 39 = vivid azure, 81 = bright cyan-blue.
_ROW_HUE_A = "\033[38;5;81m"
_ROW_HUE_B = "\033[38;5;39m"
_ANSI_RESET = "\033[0m"


def _format_table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    sep = "  "

    def line(cells):
        return sep.join(c.ljust(w) for c, w in zip(cells, widths))

    use_color = sys.stdout.isatty()
    hues = (_ROW_HUE_A, _ROW_HUE_B)

    out = [line(header), sep.join("-" * w for w in widths)]
    for i, r in enumerate(rows):
        text = line(r)
        if use_color:
            text = f"{hues[i % 2]}{text}{_ANSI_RESET}"
        out.append(text)
    return "\n".join(out)


def _compact_ranges(ids: list[int]) -> str:
    """Collapse a sorted id list into ``a-b`` runs, e.g. [0,1,2,5] -> '0-2, 5'."""
    if not ids:
        return ""
    ids = sorted(ids)
    runs: list[str] = []
    start = prev = ids[0]
    for x in ids[1:]:
        if x == prev + 1:
            prev = x
            continue
        runs.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = x
    runs.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ", ".join(runs)


def node_index_table(topology: Topology) -> str:
    """Group node ids by (kind, layer) and render index ranges as a table."""
    groups: dict[tuple[str, str], list[int]] = {}
    for node in topology.nodes.values():
        layer = node.meta_dict.get("layer", "")
        groups.setdefault((node.kind, layer), []).append(node.id)

    # Servers first, then switches ordered by min id (rail -> spine -> superspine etc.).
    def sort_key(item):
        (kind, _layer), ids = item
        return (0 if kind == "server" else 1, min(ids))

    rows: list[list[str]] = []
    for (kind, layer), ids in sorted(groups.items(), key=sort_key):
        role = kind if not layer else f"{kind} / {layer}"
        rows.append([role, str(len(ids)), _compact_ranges(ids)])

    header = ["role", "count", "indices"]
    return _format_table(header, rows)


def _parse_failed(items: list[str]) -> list[tuple[int, int]]:
    out = []
    for tok in items or []:
        a, b = tok.split("-")
        out.append((int(a), int(b)))
    return out


def _instantiate(name: str, ns: argparse.Namespace) -> Topology:
    cls = get(name)
    # If full param set was provided, use from_params; else fall back to from_n.
    kw = {}
    if ns.n is not None:
        kw["n"] = ns.n
    if ns.p is not None:
        kw["p"] = ns.p
    if ns.g is not None:
        kw["g"] = ns.g
    if ns.a is not None:
        kw["a"] = ns.a
    if ns.L is not None:
        kw["L"] = tuple(int(x) for x in ns.L.split("x"))

    try:
        return cls.from_params(**kw)
    except TypeError:
        # Missing a required param: fall back to from_n if n was given.
        if ns.n is None:
            raise SystemExit(f"missing sizing flags for {name}; got {kw!r}")
        n = kw.pop("n")
        return cls.from_n(n, **kw)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    sp_tbl = sub.add_parser("table",
                            help="print intra/inter cluster edge counts per topology")
    sp_tbl.add_argument("--n", type=int, nargs="+", required=True,
                        help="server counts to include (must match a preset in cli.py)")

    for cmd in ("build", "csv", "heatmap", "idx", "bar"):
        sp = sub.add_parser(cmd)
        sp.add_argument("topology")
        sp.add_argument("--n", type=int, default=None, help="total servers")
        sp.add_argument("--p", type=int, default=None, help="fat_tree_direct: pods")
        sp.add_argument("--g", type=int, default=None,
                        help="dragonfly_plus / fat_tree_v1: number of groups")
        sp.add_argument("--a", type=int, default=None,
                        help="dragonfly_plus / fat_tree_v1: ToRs (leaves) per group")
        sp.add_argument("--L", type=str, default=None, help="hyperx: e.g. 4x4 or 3x3x3")
        if cmd == "csv":
            sp.add_argument("--overwrite", action="store_true")
            sp.add_argument("--noit", action="store_true",
                            dest="no_server_transit",
                            help="forbid servers from acting as interior transit "
                                 "nodes; the rule is relaxed only for pairs "
                                 "where one endpoint is a server whose direct "
                                 "uplink to its rail/ToR failed, and only "
                                 "through that server's own HBI cluster peers. "
                                 "Writes a separate _nostransit CSV")
            sp.add_argument("--maxnoit", action="store_true",
                            dest="max_no_server_transit",
                            help="strict variant of --noit: same intra-cluster "
                                 "cascade behavior, but no fallback through HBI "
                                 "cluster peers — servers whose direct uplink "
                                 "to their rail/ToR fails remain disconnected. "
                                 "Shares the _nostransit CSV (baselines are "
                                 "identical). Takes priority over --noit if both"
                                 " are passed")
        if cmd in ("heatmap", "bar"):
            sp.add_argument("--noit", action="store_true",
                            dest="no_server_transit",
                            help="forbid servers from acting as interior transit "
                                 "nodes; the rule is relaxed only for pairs "
                                 "where one endpoint is a server whose direct "
                                 "uplink to its rail/ToR failed, and only "
                                 "through that server's own HBI cluster peers "
                                 "(uses/builds the _nostransit CSV)")
            sp.add_argument("--maxnoit", action="store_true",
                            dest="max_no_server_transit",
                            help="strict variant of --noit: cascade is preserved"
                                 " but the disconnected-server fallback is "
                                 "disabled — servers whose uplink fails stay "
                                 "disconnected. Shares the _nostransit CSV. "
                                 "Takes priority over --noit if both are passed")
            mx = sp.add_mutually_exclusive_group()
            mx.add_argument("--fail", nargs="*", default=[],
                            help="failed edges as u-v tokens, e.g. 12-37")
            mx.add_argument("--maxfail", nargs="?", choices=["all", "s2s"],
                            const="all", default=None,
                            help="render max-over-single-edge-failures view; "
                                 "scope is 'all' edges (default) or 's2s' only")
            if cmd == "bar":
                mx.add_argument("--avgfail", nargs="?", choices=["all", "s2s"],
                                const="all", default=None,
                                help="render avg-over-single-edge-failures PMF "
                                     "(fraction of pairs at each min-hop "
                                     "distance, averaged over which edge fails)")
                mx.add_argument("--avgfail-by-type", dest="avgfail_by_type",
                                nargs="?", choices=["all", "s2s"],
                                const="all", default=None,
                                help="per-edge-type breakdown of --avgfail: one "
                                     "bar per edge type (intra/s2t/inter) at "
                                     "each min-hop distance")
                mx.add_argument("--delta-avgfail", dest="delta_avgfail",
                                nargs="?", choices=["all", "s2s"],
                                const="all", default=None,
                                help="signed delta: avgfail PMF minus the no-fail "
                                     "baseline PMF, per distance bucket")
        if cmd == "bar":
            sp.add_argument("--log", action="store_true",
                            help="logarithmic y-axis for cell counts")
            sp.add_argument("--no-zero", action="store_true", dest="drop_zero",
                            help="drop the delta=0 bar so the rest are visible")

    sp_cmp = sub.add_parser("barcompare",
                            help="grouped bar chart comparing the delta hop-count "
                                 "distribution across hyperx, fat_tree_direct, "
                                 "and dragonfly_plus for a single failure each")
    sp_cmp.add_argument("--noit", action="store_true", dest="no_server_transit",
                        help="forbid servers from acting as interior transit "
                             "nodes; the rule is relaxed only for pairs where "
                             "one endpoint is a server whose direct uplink to "
                             "its rail/ToR failed, and only through that "
                             "server's own HBI cluster peers")
    sp_cmp.add_argument("--maxnoit", action="store_true",
                        dest="max_no_server_transit",
                        help="strict variant of --noit: cascade preserved but "
                             "fallback disabled — disconnected servers stay "
                             "disconnected. Wins over --noit if both passed")
    sp_cmp.add_argument("--log", action="store_true",
                        help="logarithmic y-axis for cell counts")
    sp_cmp.add_argument("--no-zero", action="store_true", dest="drop_zero",
                        help="drop the delta=0 bar so the rest are visible")
    sp_cmp.add_argument("--hx-L", dest="hx_L", required=True,
                        help="hyperx dimensions, e.g. 4x4 or 3x3x3")
    sp_cmp.add_argument("--hx-fail", dest="hx_fail", required=True,
                        help="hyperx failed edge as u-v")
    sp_cmp.add_argument("--ftd-n", dest="ftd_n", type=int, required=True,
                        help="fat_tree_direct total servers")
    sp_cmp.add_argument("--ftd-p", dest="ftd_p", type=int, required=True,
                        help="fat_tree_direct pods")
    sp_cmp.add_argument("--ftd-fail", dest="ftd_fail", required=True,
                        help="fat_tree_direct failed edge as u-v")
    sp_cmp.add_argument("--dfp-g", dest="dfp_g", type=int, required=True,
                        help="dragonfly_plus number of groups")
    sp_cmp.add_argument("--dfp-a", dest="dfp_a", type=int, required=True,
                        help="dragonfly_plus ToRs per group")
    sp_cmp.add_argument("--dfp-fail", dest="dfp_fail", required=True,
                        help="dragonfly_plus failed edge as u-v")

    sp_avg = sub.add_parser("baravgcompare",
                            help="grouped bar chart of the avg-over-single-edge-"
                                 "failure min-hop PMF across hyperx, "
                                 "fat_tree_direct, and dragonfly_plus")
    sp_avg.add_argument("--noit", action="store_true", dest="no_server_transit",
                        help="forbid servers from acting as interior transit "
                             "nodes; the rule is relaxed only for pairs where "
                             "one endpoint is a server whose direct uplink to "
                             "its rail/ToR failed, and only through that "
                             "server's own HBI cluster peers")
    sp_avg.add_argument("--maxnoit", action="store_true",
                        dest="max_no_server_transit",
                        help="strict variant of --noit: cascade preserved but "
                             "fallback disabled — disconnected servers stay "
                             "disconnected. Wins over --noit if both passed")
    sp_avg.add_argument("--scope", choices=["all", "s2s"], default="all",
                        help="edge scope for averaging (default: all)")
    sp_avg.add_argument("--log", action="store_true",
                        help="logarithmic y-axis")
    sp_avg.add_argument("--no-zero", action="store_true", dest="drop_zero",
                        help="drop the d=0 bar so the rest are visible")
    sp_avg.add_argument("--hx-L", dest="hx_L", required=True,
                        help="hyperx dimensions, e.g. 4x4 or 3x3x3")
    sp_avg.add_argument("--ftd-n", dest="ftd_n", type=int, required=True,
                        help="fat_tree_direct total servers")
    sp_avg.add_argument("--ftd-p", dest="ftd_p", type=int, required=True,
                        help="fat_tree_direct pods")
    sp_avg.add_argument("--dfp-g", dest="dfp_g", type=int, required=True,
                        help="dragonfly_plus number of groups")
    sp_avg.add_argument("--dfp-a", dest="dfp_a", type=int, required=True,
                        help="dragonfly_plus ToRs per group")

    sp_davg = sub.add_parser("bardeltaavgcompare",
                             help="grouped bar chart of (avgfail PMF − nofail PMF) "
                                  "across hyperx, fat_tree_direct, dragonfly_plus")
    sp_davg.add_argument("--noit", action="store_true", dest="no_server_transit",
                         help="forbid servers from acting as interior transit "
                              "nodes; the rule is relaxed only for pairs where "
                              "one endpoint is a server whose direct uplink to "
                              "its rail/ToR failed, and only through that "
                              "server's own HBI cluster peers")
    sp_davg.add_argument("--maxnoit", action="store_true",
                         dest="max_no_server_transit",
                         help="strict variant of --noit: cascade preserved but "
                              "fallback disabled — disconnected servers stay "
                              "disconnected. Wins over --noit if both passed")
    sp_davg.add_argument("--scope", choices=["all", "s2s"], default="all",
                         help="edge scope for averaging (default: all)")
    sp_davg.add_argument("--log", action="store_true",
                         help="logarithmic y-axis")
    sp_davg.add_argument("--no-zero", action="store_true", dest="drop_zero",
                         help="drop the d=0 bar")
    sp_davg.add_argument("--hx-L", dest="hx_L", required=True,
                         help="hyperx dimensions, e.g. 4x4 or 3x3x3")
    sp_davg.add_argument("--ftd-n", dest="ftd_n", type=int, required=True,
                         help="fat_tree_direct total servers")
    sp_davg.add_argument("--ftd-p", dest="ftd_p", type=int, required=True,
                         help="fat_tree_direct pods")
    sp_davg.add_argument("--dfp-g", dest="dfp_g", type=int, required=True,
                         help="dragonfly_plus number of groups")
    sp_davg.add_argument("--dfp-a", dest="dfp_a", type=int, required=True,
                         help="dragonfly_plus ToRs per group")

    args = p.parse_args(argv)

    if args.cmd == "list":
        for name in available():
            print(name)
        return 0

    if args.cmd == "table":
        print(edge_count_table(args.n))
        return 0

    nost_level = (2 if getattr(args, "max_no_server_transit", False)
                  else (1 if getattr(args, "no_server_transit", False) else 0))

    if args.cmd == "barcompare":
        hx_L = tuple(int(x) for x in args.hx_L.split("x"))
        hx  = get("hyperx").from_params(L=hx_L)
        ftd = get("fat_tree_direct").from_params(n=args.ftd_n, p=args.ftd_p)
        dfp = get("dragonfly_plus").from_params(g=args.dfp_g, a=args.dfp_a)
        for label, topo in (("hyperx", hx),
                            ("fat_tree_direct", ftd),
                            ("dragonfly_plus", dfp)):
            print(f"built {label}: {topo.instance_key()}  n={topo.n}  "
                  f"switches={len(topo.switches)}  edges={len(topo.edges)}")
        specs = [
            TopoSpec(hx,  _parse_failed([args.hx_fail]),  "hyperx"),
            TopoSpec(ftd, _parse_failed([args.ftd_fail]), "fat_tree_direct"),
            TopoSpec(dfp, _parse_failed([args.dfp_fail]), "dragonfly+"),
        ]
        out = bar_compare(specs, log_y=args.log, drop_zero=args.drop_zero,
                          forbid_server_transit=nost_level)
        print(f"compare bar -> {out}")
        return 0

    if args.cmd == "baravgcompare":
        hx_L = tuple(int(x) for x in args.hx_L.split("x"))
        hx  = get("hyperx").from_params(L=hx_L)
        ftd = get("fat_tree_direct").from_params(n=args.ftd_n, p=args.ftd_p)
        dfp = get("dragonfly_plus").from_params(g=args.dfp_g, a=args.dfp_a)
        for label, topo in (("hyperx", hx),
                            ("fat_tree_direct", ftd),
                            ("dragonfly_plus", dfp)):
            print(f"built {label}: {topo.instance_key()}  n={topo.n}  "
                  f"switches={len(topo.switches)}  edges={len(topo.edges)}")
        specs = [
            AvgSpec(hx,  "hyperx",          scope=args.scope),
            AvgSpec(ftd, "fat_tree_direct", scope=args.scope),
            AvgSpec(dfp, "dragonfly+",      scope=args.scope),
        ]
        out = bar_compare_avgfail(specs, log_y=args.log,
                                  drop_zero=args.drop_zero,
                                  forbid_server_transit=nost_level)
        print(f"avg-compare bar -> {out}")
        return 0

    if args.cmd == "bardeltaavgcompare":
        hx_L = tuple(int(x) for x in args.hx_L.split("x"))
        hx  = get("hyperx").from_params(L=hx_L)
        ftd = get("fat_tree_direct").from_params(n=args.ftd_n, p=args.ftd_p)
        dfp = get("dragonfly_plus").from_params(g=args.dfp_g, a=args.dfp_a)
        for label, topo in (("hyperx", hx),
                            ("fat_tree_direct", ftd),
                            ("dragonfly_plus", dfp)):
            print(f"built {label}: {topo.instance_key()}  n={topo.n}  "
                  f"switches={len(topo.switches)}  edges={len(topo.edges)}")
        specs = [
            AvgSpec(hx,  "hyperx",          scope=args.scope),
            AvgSpec(ftd, "fat_tree_direct", scope=args.scope),
            AvgSpec(dfp, "dragonfly+",      scope=args.scope),
        ]
        out, csv_out = bar_compare_delta_avgfail(
            specs, log_y=args.log, drop_zero=args.drop_zero,
            forbid_server_transit=nost_level)
        print(f"delta-avg-compare bar -> {out}")
        print(f"delta-avg-compare csv -> {csv_out}")
        return 0

    t = _instantiate(args.topology, args)
    print(f"built {t.instance_key()}  n={t.n}  switches={len(t.switches)}  edges={len(t.edges)}")

    if args.cmd == "build":
        out = csv_path_for(t).with_suffix(".edges.csv")
        t.save_edges(out)
        print(f"edges -> {out}")
    elif args.cmd == "csv":
        out = build_csv(t, overwrite=args.overwrite,
                        forbid_server_transit=nost_level)
        print(f"shortest-paths -> {out}")
    elif args.cmd == "heatmap":
        if args.maxfail is not None:
            out = plot_maxfail(t, scope=args.maxfail,
                               forbid_server_transit=nost_level)
            print(f"heatmap -> {out}")
            delta_out = plot_deltamaxfail(t, scope=args.maxfail,
                                          forbid_server_transit=nost_level)
            print(f"delta heatmap -> {delta_out}")
        else:
            failed = _parse_failed(args.fail)
            out = plot(t, failed,
                       forbid_server_transit=nost_level)
            print(f"heatmap -> {out}")
            if failed:
                delta_out = plot_deltafail(t, failed,
                                           forbid_server_transit=nost_level)
                print(f"delta heatmap -> {delta_out}")
    elif args.cmd == "bar":
        if args.delta_avgfail is not None:
            out = bar_delta_avgfail(t, scope=args.delta_avgfail,
                                    log_y=args.log,
                                    drop_zero=args.drop_zero,
                                    forbid_server_transit=nost_level)
        elif args.avgfail_by_type is not None:
            out, _per_type, weights = bar_avgfail_by_type(
                t, scope=args.avgfail_by_type, log_y=args.log,
                drop_zero=args.drop_zero,
                forbid_server_transit=nost_level)
            wstr = ", ".join(f"{k}={v:.3f}" for k, v in weights.items())
            print(f"edge-type weights: {wstr}")
        elif args.avgfail is not None:
            out = bar_avgfail(t, scope=args.avgfail, log_y=args.log,
                              drop_zero=args.drop_zero,
                              forbid_server_transit=nost_level)
        elif args.maxfail is not None:
            out = bar_deltamaxfail(t, scope=args.maxfail, log_y=args.log,
                                   drop_zero=args.drop_zero,
                                   forbid_server_transit=nost_level)
        else:
            failed = _parse_failed(args.fail)
            if not failed:
                raise SystemExit("bar needs --fail u-v ..., --maxfail, "
                                 "--avgfail, or --avgfail-by-type")
            out = bar_deltafail(t, failed, log_y=args.log,
                                drop_zero=args.drop_zero,
                                forbid_server_transit=nost_level)
        print(f"bar -> {out}")
    elif args.cmd == "idx":
        print(node_index_table(t))
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# Topology-coupling map
# ---------------------------------------------------------------------------
# Most of the framework is generic: `build`, `csv`, `heatmap`, and `idx` only
# touch the abstract `Topology` interface (`servers`, `graph`, `nodes`,
# `instance_key`, `from_params`/`from_n`), so adding/mutating a topology .py
# under `Topology_Gen/` flows through to those commands automatically.
#
# The places below are the only spots where topology names or per-family
# parameter names are still hard-coded. If you add, rename, remove, or change
# the parameter signature of a topology, update the matching spot here.
#
# 1) `Topology_Gen/registry.py`, `_ensure_loaded()`
#    Hard-coded `from . import fat_tree_direct, fat_tree_v1, dragonfly_plus,
#    hyperx`. A new topology .py won't self-register until its module is
#    imported here.
#    - Adding a topology:   add it to that import line.
#    - Renaming a .py:      rename it here too.
#    - Removing a topology: drop it from the import line (otherwise import
#                           fails at startup).
#
# 2) `cli.py`, argparse sizing flags in `main()` (the `for cmd in (...)` block
#    that adds `--n`, `--p`, `--g`, `--a`, `--L`)
#    These are convenience flags wired to the current families' params:
#      --p   -> fat_tree_direct pods
#      --g   -> dragonfly_plus / fat_tree_v1 number of groups
#      --a   -> dragonfly_plus / fat_tree_v1 ToRs (leaves) per group
#      --L   -> hyperx dimensions (e.g. "4x4x4")
#    `--n` is universal because every topology must implement `from_n(n, ...)`.
#    - New topology with a new param name: add a matching `sp.add_argument`
#      and pick that key up inside `_instantiate()`.
#    - Renaming a param in a topology .py: rename the flag here and update
#      `_instantiate()` accordingly.
#    - Dropping a topology: the orphan flag does no harm (still parses), but
#      consider removing it to keep `--help` honest.
#
# 3) `cli.py`, the `table` subcommand machinery (`FAT_TREE_DIRECT_CFG`,
#    `FAT_TREE_V1_CFG`, `DRAGONFLY_PLUS_CFG`, `HYPERX_3D_CFG`, and
#    `TABLE_TOPOLOGIES`)
#    Used only by `python cli.py table`. Each entry is (registry name,
#    preset map keyed by server count, formatter lambda over the cfg dict).
#    - Adding a topology to the comparison: define a `<NAME>_CFG` preset map
#      and append a row to `TABLE_TOPOLOGIES` with a formatter that knows
#      that topology's param keys.
#    - Renaming a topology: update the registry name string in the tuple.
#    - Removing a topology: drop its preset map and `TABLE_TOPOLOGIES` row;
#      leaving the row in will raise `KeyError` from `get()` when `table`
#      runs.
#
# 4) `tests/test_framework.py`
#    Contains family-specific fixtures (`ft_small`, `dfp_small`, `hx_small`)
#    and tests named after each family. This is expected -- tests are
#    *about* specific topologies. If you rename or remove a topology, the
#    matching fixture/test must be updated or deleted.
#
# Subtle convention (not a hard-coded name, but worth knowing):
# `_count_edges` reads `meta_dict["cluster"]` on server nodes. Every topology
# gets that meta key for free via `Topology._add_server_clusters` in
# `constructs.py`. If a future topology builds its servers some other way,
# `_count_edges` will under-count intra-cluster edges. Easiest fix: make sure
# all topologies call `_add_server_clusters` (the framework already enforces
# it must be called first).
