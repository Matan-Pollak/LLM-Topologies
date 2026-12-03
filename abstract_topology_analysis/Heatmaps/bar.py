"""Bar-chart summaries of the per-cell hop-distance delta under failures.

Parallel to `Heatmaps/plot.py`: where `plot.py` renders the n x n distance
matrix as a 2D heatmap, this module collapses the same delta matrix into a
histogram of cell counts per delta value. NaN cells (became unreachable
under the failure) are coded as -1 so they get their own bar.

Under `forbid_server_transit=True` (strict-with-fallback rule), the per-pair
delta charts can legitimately produce finite negative values: when a failure
breaks the strict switch-only path for a pair, the fallback opens cluster-
adjacent servers and may find a *shorter* route than the strict baseline.
In that mode the delta renderers label the -1 bar as "shorter (fallback)"
and color it green; raw-PMF charts (avgfail, avgfail-by-type) still mean
"unreachable" at -1 since their -1 is fed purely by NaN cells.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from Topology_Gen.constructs import Topology
from Heatmaps.plot import (
    _FIXED_COLORS,
    _build_cmap,
    _scenario_tag,
    _type_weights,
    avg_failure_histogram,
    delta_avg_failure_histogram,
    delta_distance_matrix,
    delta_max_distance_matrix,
    per_type_failure_histograms,
)

_OUT_DIR = Path(__file__).resolve().parent

for _d in ("bar_deltafail", "bar_deltamaxfail", "bar_compare",
           "bar_avgfail", "bar_compare_avgfail", "bar_avgfail_by_type",
           "bar_delta_avgfail", "bar_compare_delta_avgfail"):
    (_OUT_DIR / _d).mkdir(parents=True, exist_ok=True)

_TYPE_LABELS = {
    "intra": "intra-cluster (HBI)",
    "s2t":   "server-tier (server↔ToR/rail)",
    "inter": "inter-switch",
}
# Display order for grouped per-type charts.
_TYPE_ORDER = ("intra", "s2t", "inter")

# Color used for the "-1 (unreachable)" bar -- matches `cmap.set_bad("black")`
# in plot.py so the same visual cue carries across heatmap and bar chart.
_UNREACHABLE_COLOR = "black"
# Color used for negative-delta bars under the strict-with-fallback rule:
# the pair's hop count got *shorter* because the fallback unlocked a server
# shortcut the strict baseline didn't allow.
_SHORTER_COLOR = "#2ca02c"


@dataclass
class TopoSpec:
    """One entry in a `bar_compare` call: topology + its failure scenario."""
    topology: Topology
    failed_edges: list[tuple[int, int]]
    label: str


def delta_counts(M_delta: np.ndarray) -> dict[int, int]:
    """Return {delta_value: cell_count} for the given delta matrix.

    NaN cells (unreachable under failure) are bucketed as -1. The returned
    dict covers every integer from -1 (if any NaN) or 0 up through the
    observed max, including zero-count keys so the bar chart has no gaps.
    """
    flat = M_delta.ravel()
    nan_count = int(np.isnan(flat).sum())
    finite = flat[~np.isnan(flat)].astype(int)

    counts: dict[int, int] = {}
    if nan_count:
        counts[-1] = nan_count

    if finite.size:
        vals, cnts = np.unique(finite, return_counts=True)
        observed_max = int(vals.max())
        lo = 0
        for v in range(lo, observed_max + 1):
            counts[v] = 0
        for v, c in zip(vals, cnts):
            counts[int(v)] = int(c)
    return dict(sorted(counts.items()))


def _color_for(delta: int, cmap, neg_is_shorter: bool = False) -> str:
    """Color for a single bar: black for -1 (unreachable), or green when the
    caller declares negative deltas mean "shorter via fallback"."""
    if delta < 0:
        return _SHORTER_COLOR if neg_is_shorter else _UNREACHABLE_COLOR
    if delta < cmap.N:
        return cmap(delta)
    # Fallback (shouldn't happen since cmap is built to cover the max delta).
    return _FIXED_COLORS[-1]


def _xtick_label(delta: int, neg_is_shorter: bool = False) -> str:
    if delta == -1:
        return "-1\n(shorter)" if neg_is_shorter else "-1\n(unreach.)"
    return str(delta)


def _render_single(counts: dict[int, float], out: Path, title: str,
                   log_y: bool, drop_zero: bool = False,
                   xlabel: str = "delta hop distance (failed - nofail)",
                   ylabel: str = "number of (src, dst) cells",
                   neg_is_shorter: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)

    deltas = [d for d in sorted(counts.keys()) if not (drop_zero and d == 0)]
    heights = [counts[d] for d in deltas]

    finite_max = max((d for d in deltas if d >= 0), default=0)
    cmap = _build_cmap(finite_max + 1)
    colors = [_color_for(d, cmap, neg_is_shorter) for d in deltas]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(range(len(deltas)), heights, color=colors,
           edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([_xtick_label(d, neg_is_shorter) for d in deltas])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    if any(h < 0 for h in heights):
        ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _render_grouped(per_topo: list[tuple[str, dict[int, float]]],
                    out: Path, title: str, log_y: bool,
                    drop_zero: bool = False,
                    xlabel: str = "delta hop distance (failed - nofail)",
                    ylabel: str = "number of (src, dst) cells",
                    neg_is_shorter: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)

    # Union of delta keys across topologies, sorted.
    all_deltas: set[int] = set()
    for _, c in per_topo:
        all_deltas.update(c.keys())
    if drop_zero:
        all_deltas.discard(0)
    deltas = sorted(all_deltas)

    n_groups = len(deltas)
    n_topos = len(per_topo)
    bar_w = 0.8 / n_topos
    x = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(7, 5))
    # Default matplotlib color cycle, one color per topology.
    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", None) or [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"
    ]
    for i, (label, counts) in enumerate(per_topo):
        heights = [counts.get(d, 0) for d in deltas]
        offset = (i - (n_topos - 1) / 2) * bar_w
        ax.bar(x + offset, heights, width=bar_w,
               label=label, color=prop_cycle[i % len(prop_cycle)],
               edgecolor="black", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([_xtick_label(d, neg_is_shorter) for d in deltas])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    any_negative = any(
        any(c.get(d, 0) < 0 for d in deltas) for _label, c in per_topo
    )
    if any_negative:
        ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def bar_deltafail(topology: Topology,
                  failed_edges: Iterable[tuple[int, int]],
                  *,
                  log_y: bool = False,
                  drop_zero: bool = False,
                  forbid_server_transit: bool = False,
                  out_path: str | Path | None = None) -> Path:
    """Bar chart of cell counts per delta value for a specific failure set."""
    failed = list(failed_edges)
    M = delta_distance_matrix(topology, failed,
                              forbid_server_transit=forbid_server_transit)
    counts = delta_counts(M)

    tag = "delta" + _scenario_tag(failed)
    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = (_OUT_DIR / "bar_deltafail"
               / f"{topology.instance_key()}{suffix}_bar_{tag}{nz_tag}{log_tag}.png")
    _render_single(counts, out,
                   title=f"{topology.instance_key()}{suffix}  [bar_{tag}]",
                   log_y=log_y, drop_zero=drop_zero,
                   neg_is_shorter=forbid_server_transit)
    return out


def bar_deltamaxfail(topology: Topology,
                     scope: str = "all",
                     *,
                     log_y: bool = False,
                     drop_zero: bool = False,
                     forbid_server_transit: bool = False,
                     out_path: str | Path | None = None) -> Path:
    """Bar chart of cell counts per delta value under maxfail."""
    M = delta_max_distance_matrix(topology, scope,
                                  forbid_server_transit=forbid_server_transit)
    counts = delta_counts(M)

    tag = f"deltamaxfail_{scope}"
    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = (_OUT_DIR / "bar_deltamaxfail"
               / f"{topology.instance_key()}{suffix}_bar_{tag}{nz_tag}{log_tag}.png")
    _render_single(counts, out,
                   title=f"{topology.instance_key()}{suffix}  [bar_{tag}]",
                   log_y=log_y, drop_zero=drop_zero,
                   neg_is_shorter=forbid_server_transit)
    return out


def bar_compare(specs: Sequence[TopoSpec],
                *,
                log_y: bool = False,
                drop_zero: bool = False,
                forbid_server_transit: bool = False,
                out_path: str | Path | None = None) -> Path:
    """Grouped bar chart comparing delta distributions across topologies."""
    per_topo: list[tuple[str, dict[int, int]]] = []
    for spec in specs:
        M = delta_distance_matrix(spec.topology, spec.failed_edges,
                                  forbid_server_transit=forbid_server_transit)
        per_topo.append((spec.label, delta_counts(M)))

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        parts = []
        for spec in specs:
            t = _scenario_tag(spec.failed_edges)
            parts.append(f"{spec.topology.instance_key()}_{t}")
        fname = "compare__" + "__".join(parts) + f"{suffix}{nz_tag}{log_tag}.png"
        out = _OUT_DIR / "bar_compare" / fname

    title_bits = ", ".join(s.label for s in specs)
    _render_grouped(per_topo, out,
                    title=f"delta hop-count distribution  [{title_bits}]",
                    log_y=log_y, drop_zero=drop_zero,
                    neg_is_shorter=forbid_server_transit)
    return out


@dataclass
class AvgSpec:
    """One entry in a `bar_compare_avgfail` call: topology + scope."""
    topology: Topology
    label: str
    scope: str = "all"


_AVG_XLABEL = "min hop distance"
_AVG_YLABEL = "fraction of (src, dst) pairs (avg over single-edge failure)"


def bar_avgfail(topology: Topology,
                *,
                scope: str = "all",
                forbid_server_transit: bool = False,
                log_y: bool = False,
                drop_zero: bool = False,
                out_path: str | Path | None = None) -> Path:
    """Bar chart of the average-over-single-edge-failure min-hop PMF.

    For each failure unit u in the topology (HBI K_8 clusters collapsed to
    one unit each), compute the per-pair min-hop distance with u failed,
    then average the resulting per-distance fractions across units. The
    bar at d is F(d) = (1/N) sum_u (#pairs at distance d under u) / total_pairs.
    """
    pmf = avg_failure_histogram(topology, scope=scope,
                                forbid_server_transit=forbid_server_transit)

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = (_OUT_DIR / "bar_avgfail"
               / f"{topology.instance_key()}{suffix}_bar_avgfail_{scope}{nz_tag}{log_tag}.png")
    _render_single(pmf, out,
                   title=f"{topology.instance_key()}{suffix}  [avgfail/{scope}]",
                   log_y=log_y, drop_zero=drop_zero,
                   xlabel=_AVG_XLABEL, ylabel=_AVG_YLABEL)
    return out


def bar_avgfail_by_type(topology: Topology,
                        *,
                        scope: str = "all",
                        forbid_server_transit: bool = False,
                        log_y: bool = False,
                        drop_zero: bool = False,
                        out_path: str | Path | None = None
                        ) -> tuple[Path, dict[str, dict[int, float]], dict[str, float]]:
    """Per-edge-type bar chart for one topology.

    For each edge type t in scope, plots F_t(d) (the avg fraction of pairs
    at distance d under failure of an edge of type t). Returns the output
    path plus the underlying data so the caller can sanity-check the
    weighted combination matches `avg_failure_histogram`.
    """
    per_type = per_type_failure_histograms(
        topology, scope=scope, forbid_server_transit=forbid_server_transit)
    weights = _type_weights(topology, scope=scope)

    # Render in canonical order, only types present.
    ordered: list[tuple[str, dict[int, float]]] = []
    for tag in _TYPE_ORDER:
        if tag in per_type:
            w = weights.get(tag, 0.0)
            label = f"{_TYPE_LABELS[tag]}  (w={w:.3f})"
            ordered.append((label, per_type[tag]))

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = (_OUT_DIR / "bar_avgfail_by_type"
               / f"{topology.instance_key()}{suffix}_bar_avgfail_by_type_{scope}{nz_tag}{log_tag}.png")

    _render_grouped(ordered, out,
                    title=f"{topology.instance_key()}{suffix}  "
                          f"[avgfail per edge type / {scope}]",
                    log_y=log_y, drop_zero=drop_zero,
                    xlabel=_AVG_XLABEL, ylabel=_AVG_YLABEL)
    return out, per_type, weights


def bar_compare_avgfail(specs: Sequence[AvgSpec],
                        *,
                        forbid_server_transit: bool = False,
                        log_y: bool = False,
                        drop_zero: bool = False,
                        out_path: str | Path | None = None) -> Path:
    """Grouped bar chart of avg-over-failure min-hop PMFs across topologies.

    The primary deliverable: one bar group per topology, comparing F_T(d)
    side-by-side. Mirrors the reference baseline-distribution figure but
    with each pair's distance averaged over single-edge failures.
    """
    per_topo: list[tuple[str, dict[int, float]]] = []
    for spec in specs:
        pmf = avg_failure_histogram(spec.topology, scope=spec.scope,
                                    forbid_server_transit=forbid_server_transit)
        per_topo.append((spec.label, pmf))

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        parts = [f"{s.topology.instance_key()}_{s.scope}" for s in specs]
        fname = "compare_avgfail__" + "__".join(parts) + f"{suffix}{nz_tag}{log_tag}.png"
        out = _OUT_DIR / "bar_compare_avgfail" / fname

    title_bits = ", ".join(s.label for s in specs)
    _render_grouped(per_topo, out,
                    title=f"avg min-hop distribution under single-edge failure  [{title_bits}]",
                    log_y=log_y, drop_zero=drop_zero,
                    xlabel=_AVG_XLABEL, ylabel=_AVG_YLABEL)
    return out


_DELTA_AVG_XLABEL = "per-pair hop-distance increase (Δ from nofail)"
_DELTA_AVG_YLABEL = "fraction of (src, dst) pairs (avg over single-edge failure)"


def bar_delta_avgfail(topology: Topology,
                      *,
                      scope: str = "all",
                      forbid_server_transit: bool = False,
                      log_y: bool = False,
                      drop_zero: bool = False,
                      out_path: str | Path | None = None) -> Path:
    """Single-topology bar chart of per-pair hop-distance increase under
    a uniformly-random single-edge failure.

    Bar at k = avg over failure units of (fraction of pairs whose min-hop
    distance increases by exactly k under that failure). k=0 means the
    pair's distance is unchanged; k=+1 means one hop longer. Under the
    default rule (`forbid_server_transit=False`) k=-1 means the pair became
    unreachable. Under `forbid_server_transit=True` (strict-with-fallback)
    k=-1 means the pair got *shorter* because the fallback unlocked a
    server-mesh shortcut the strict baseline forbade; that bar is labelled
    "shorter" and rendered in green. Bars sum to 1.0.
    """
    delta = delta_avg_failure_histogram(
        topology, scope=scope, forbid_server_transit=forbid_server_transit)

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = (_OUT_DIR / "bar_delta_avgfail"
               / f"{topology.instance_key()}{suffix}_bar_delta_avgfail_{scope}{nz_tag}{log_tag}.png")
    _render_single(delta, out,
                   title=f"{topology.instance_key()}{suffix}  "
                         f"[avg per-pair hop increase / {scope}]",
                   log_y=log_y, drop_zero=drop_zero,
                   xlabel=_DELTA_AVG_XLABEL, ylabel=_DELTA_AVG_YLABEL,
                   neg_is_shorter=forbid_server_transit)
    return out


def bar_compare_delta_avgfail(specs: Sequence[AvgSpec],
                              *,
                              forbid_server_transit: bool = False,
                              log_y: bool = False,
                              drop_zero: bool = False,
                              out_path: str | Path | None = None) -> tuple[Path, Path]:
    """Grouped bar chart of the avg per-pair hop-distance increase under a
    uniformly-random single-edge failure, across topologies.

    Bar at k = avg over failure units of (fraction of pairs whose min-hop
    distance increases by exactly k under that failure). Use --no-zero
    (drop_zero=True) to hide the k=0 bar so the +1/+2/+3 bars are visible.
    Under `forbid_server_transit=True`, the k=-1 bar means "shorter via
    fallback" (the rule is relaxed for an otherwise-disconnected pair, and
    the relaxed path is shorter than the strict baseline), not unreachable;
    it is labelled accordingly and rendered in green.
    """
    per_topo: list[tuple[str, dict[int, float]]] = []
    for spec in specs:
        delta = delta_avg_failure_histogram(
            spec.topology, scope=spec.scope,
            forbid_server_transit=forbid_server_transit)
        per_topo.append((spec.label, delta))

    suffix = "_nostransit" if forbid_server_transit else ""
    log_tag = "_log" if log_y else ""
    nz_tag = "_nozero" if drop_zero else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        parts = [f"{s.topology.instance_key()}_{s.scope}" for s in specs]
        fname = ("compare_delta_avgfail__" + "__".join(parts)
                 + f"{suffix}{nz_tag}{log_tag}.png")
        out = _OUT_DIR / "bar_compare_delta_avgfail" / fname

    title_bits = ", ".join(s.label for s in specs)
    _render_grouped(per_topo, out,
                    title=f"avg per-pair hop-distance increase under single-edge failure  [{title_bits}]",
                    log_y=log_y, drop_zero=drop_zero,
                    xlabel=_DELTA_AVG_XLABEL, ylabel=_DELTA_AVG_YLABEL,
                    neg_is_shorter=forbid_server_transit)

    csv_out = out.with_suffix(".csv")
    all_deltas: set[int] = set()
    for _, c in per_topo:
        all_deltas.update(c.keys())
    deltas = sorted(all_deltas)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["delta", *[label for label, _ in per_topo]])
        for d in deltas:
            w.writerow([d, *[counts.get(d, 0) for _, counts in per_topo]])

    return out, csv_out
