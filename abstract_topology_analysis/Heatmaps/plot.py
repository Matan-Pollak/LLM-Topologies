"""Render n x n server-to-server shortest-path heatmaps.

Cell (i, j) = length of the shortest path between server i and server j after
applying the given (possibly empty) set of edge failures. Unreachable pairs are
NaN and rendered in a distinct color.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from Topology_Gen.constructs import Topology
from Shortest_Path.compute import build_csv, csv_path_for, load_csv
from Shortest_Path.update import apply_failures

_OUT_DIR = Path(__file__).resolve().parent

for _d in ("nofail", "onefail", "maxfail", "deltamaxfail", "deltafail", "avgfail"):
    (_OUT_DIR / _d).mkdir(parents=True, exist_ok=True)

# Fixed value->color mapping for hop counts 0..5.
# Dark navy -> medium blue -> pale blue -> pale peach -> orange -> dark crimson.
_FIXED_COLORS = ["#313695", "#74add1", "#e0f3f8", "#fee090", "#f46d43", "#a50026"]

# Browns for values >= 6, progressively darker. Endpoints used when extending.
_BROWN_DARK_RANGE = ("#7a3b12", "#2b1306")


def _build_cmap(n_bins: int):
    """Return a ListedColormap with exactly n_bins discrete colors, keyed
    1:1 to integer hop counts 0..n_bins-1. Values 0..5 use the fixed
    palette; values >= 6 use progressively darker browns."""
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    colors = list(_FIXED_COLORS[:min(n_bins, len(_FIXED_COLORS))])
    extras = n_bins - len(_FIXED_COLORS)
    if extras > 0:
        brown_ramp = LinearSegmentedColormap.from_list(
            "brown_dark", list(_BROWN_DARK_RANGE), N=256
        )
        if extras == 1:
            colors.append(brown_ramp(0.0))
        else:
            colors.extend(brown_ramp(i / (extras - 1)) for i in range(extras))
    return ListedColormap(colors, name="topo_fixed_discrete")


def _scenario_tag(failed_edges: Iterable[tuple[int, int]]) -> str:
    fe = sorted(tuple(sorted(e)) for e in failed_edges)
    if not fe:
        return "nofail"
    return "fail_" + "_".join(f"{a}-{b}" for a, b in fe)


def _bucket_for(failed_edges: Iterable[tuple[int, int]]) -> str | None:
    n = len(list(failed_edges))
    if n == 0:
        return "nofail"
    if n == 1:
        return "onefail"
    return None


def distance_matrix(topology: Topology,
                    failed_edges: Iterable[tuple[int, int]] = (),
                    forbid_server_transit: bool = False) -> np.ndarray:
    """Build the n x n distance matrix (NaN where unreachable)."""
    csv = csv_path_for(topology, forbid_server_transit)
    if not csv.exists():
        build_csv(topology, csv, forbid_server_transit=forbid_server_transit)

    failed = list(failed_edges)
    df: pd.DataFrame = (
        apply_failures(csv, failed, topology, forbid_server_transit=forbid_server_transit)
        if failed else load_csv(csv)
    )

    servers = sorted(topology.servers)
    idx = {s: i for i, s in enumerate(servers)}
    n = len(servers)
    M = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(M, 0.0)
    for _, row in df.iterrows():
        L = row["length"]
        if L < 0:
            continue
        i, j = idx[int(row["src"])], idx[int(row["dst"])]
        M[i, j] = M[j, i] = L
    return M


def _render(M: np.ndarray, out: Path, title: str,
            cbar_label: str = "hop count") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    out.parent.mkdir(parents=True, exist_ok=True)

    masked = np.ma.masked_invalid(M)
    finite_max = int(np.nanmax(M)) if np.isfinite(np.nanmax(M)) else 0
    cmap = _build_cmap(finite_max + 1)
    cmap.set_bad(color="black")  # NaN = unreachable
    norm = BoundaryNorm(np.arange(-0.5, finite_max + 1.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
    ax.set_title(title)
    ax.set_xlabel("GPU j")
    ax.set_ylabel("GPU i")
    cb = fig.colorbar(im, ax=ax, ticks=range(finite_max + 1), label=cbar_label)
    cb.ax.set_yticklabels([str(v) for v in range(finite_max + 1)])
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot(topology: Topology,
         failed_edges: Iterable[tuple[int, int]] = (),
         out_path: str | Path | None = None,
         forbid_server_transit: bool = False) -> Path:
    failed = list(failed_edges)
    M = distance_matrix(topology, failed, forbid_server_transit=forbid_server_transit)

    tag = _scenario_tag(failed)
    suffix = "_nostransit" if forbid_server_transit else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        subdir = _bucket_for(failed)
        base = _OUT_DIR / subdir if subdir else _OUT_DIR
        out = base / f"{topology.instance_key()}{suffix}_{tag}.png"

    _render(M, out, title="")
    return out


def max_distance_matrix(topology: Topology, scope: str,
                        forbid_server_transit: bool = False) -> np.ndarray:
    """Return the per-cell max shortest-hop-distance over all single-edge
    failures. `scope` is "all" (every edge) or "s2s" (switch-to-switch only).
    Cells where any single-edge failure disconnects the pair become NaN."""
    if scope not in ("all", "s2s"):
        raise ValueError(f"scope must be 'all' or 's2s', got {scope!r}")

    nodes = topology.nodes
    candidates: list[tuple[int, int]] = []
    seen_clusters: set[int] = set()
    for e in topology.iter_edges():
        a, b = e.endpoints
        na, nb = nodes[a], nodes[b]
        if scope == "s2s" and not (na.kind == "switch" and nb.kind == "switch"):
            continue
        # Intra-cluster server-server edges share fate (apply_failures cascades
        # any one of the 28 to the whole K_8). Only test one per cluster.
        if (na.kind == "server" and nb.kind == "server"
                and na.meta_dict["cluster"] == nb.meta_dict["cluster"]):
            c = na.meta_dict["cluster"]
            if c in seen_clusters:
                continue
            seen_clusters.add(c)
        candidates.append((a, b))

    n = len(topology.servers)
    M_max = np.zeros((n, n), dtype=float)
    unreachable = np.zeros((n, n), dtype=bool)

    for edge in candidates:
        M_e = distance_matrix(topology, [edge], forbid_server_transit=forbid_server_transit)
        unreachable |= np.isnan(M_e)
        finite = np.where(np.isnan(M_e), 0.0, M_e)
        np.maximum(M_max, finite, out=M_max)

    M_max[unreachable] = np.nan
    return M_max


def plot_maxfail(topology: Topology,
                 scope: str = "all",
                 out_path: str | Path | None = None,
                 forbid_server_transit: bool = False) -> Path:
    """Render the max-over-single-edge-failures heatmap. See `max_distance_matrix`."""
    M = max_distance_matrix(topology, scope, forbid_server_transit=forbid_server_transit)
    tag = f"maxfail_{scope}"
    suffix = "_nostransit" if forbid_server_transit else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = _OUT_DIR / "maxfail" / f"{topology.instance_key()}{suffix}_{tag}.png"

    _render(M, out, title=f"{topology.instance_key()}{suffix}  [maxfail/{scope}]")
    return out


def delta_distance_matrix(topology: Topology,
                          failed_edges: Iterable[tuple[int, int]],
                          forbid_server_transit: bool = False) -> np.ndarray:
    """Per-cell (failed - nofail) hop-distance delta for a specific failure
    scenario. NaN propagates for cells unreachable under the failure."""
    M_fail = distance_matrix(topology, failed_edges,
                             forbid_server_transit=forbid_server_transit)
    M_base = distance_matrix(topology, (),
                             forbid_server_transit=forbid_server_transit)
    return M_fail - M_base


def plot_deltafail(topology: Topology,
                   failed_edges: Iterable[tuple[int, int]],
                   out_path: str | Path | None = None,
                   forbid_server_transit: bool = False) -> Path:
    """Render the (failed - nofail) delta heatmap for a specific failure
    scenario. Mirrors `plot_deltamaxfail` but for one specified failure set."""
    failed = list(failed_edges)
    M = delta_distance_matrix(topology, failed,
                              forbid_server_transit=forbid_server_transit)
    tag = "delta" + _scenario_tag(failed)
    suffix = "_nostransit" if forbid_server_transit else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = _OUT_DIR / "deltafail" / f"{topology.instance_key()}{suffix}_{tag}.png"
    _render(M, out,
            title=f"{topology.instance_key()}{suffix}  [{tag}]",
            cbar_label="hop count increase")
    return out


def delta_max_distance_matrix(topology: Topology, scope: str,
                              forbid_server_transit: bool = False) -> np.ndarray:
    """Per-cell (maxfail - nofail) hop-distance delta. NaN propagates from
    `max_distance_matrix` (cells disconnected by some single failure)."""
    M_max = max_distance_matrix(topology, scope, forbid_server_transit=forbid_server_transit)
    M_base = distance_matrix(topology, (), forbid_server_transit=forbid_server_transit)
    return M_max - M_base


def _failure_units(topology: Topology,
                   scope: str = "all"
                   ) -> tuple[list[tuple[int, int]], list[str]]:
    """Enumerate single-edge failure units, one representative edge per unit.

    Mirrors `max_distance_matrix`'s candidate gathering: with HBI shared-fate
    cascade collapsed to one unit per cluster (only one K_8 representative
    edge is returned per cluster, since `apply_failures` already cascades).

    Returns parallel lists of (edge, type_tag) where type_tag is one of
    "intra" (HBI K_8), "s2t" (server-to-ToR/rail), "inter" (switch-to-switch).
    scope="s2s" filters to switch-to-switch only.
    """
    if scope not in ("all", "s2s"):
        raise ValueError(f"scope must be 'all' or 's2s', got {scope!r}")

    nodes = topology.nodes
    edges: list[tuple[int, int]] = []
    tags: list[str] = []
    seen_clusters: set[int] = set()
    for e in topology.iter_edges():
        a, b = e.endpoints
        na, nb = nodes[a], nodes[b]
        if na.kind == "server" and nb.kind == "server":
            ca, cb = na.meta_dict.get("cluster"), nb.meta_dict.get("cluster")
            if ca != cb:
                # Defensive: no current topology produces cross-cluster
                # server-server links, but classify rather than skip.
                tag = "s2t"
            else:
                if scope == "s2s" or ca in seen_clusters:
                    continue
                seen_clusters.add(ca)
                tag = "intra"
        elif na.kind == "server" or nb.kind == "server":
            if scope == "s2s":
                continue
            tag = "s2t"
        else:
            tag = "inter"
        edges.append((a, b))
        tags.append(tag)
    return edges, tags


def _pmf_from_distance_matrix(M: np.ndarray, n: int,
                              total_pairs: int) -> dict[int, float]:
    """Fraction-of-pairs PMF over the upper triangle (i<j) of a single
    distance matrix. NaN cells go into the -1 "unreachable" bucket.
    """
    iu, ju = np.triu_indices(n, k=1)
    vals = M[iu, ju]
    nan_count = int(np.isnan(vals).sum())
    finite = vals[~np.isnan(vals)].astype(int)
    pmf: dict[int, float] = {}
    if nan_count:
        pmf[-1] = nan_count / total_pairs
    if finite.size:
        uniq, cnts = np.unique(finite, return_counts=True)
        for v, c in zip(uniq, cnts):
            pmf[int(v)] = c / total_pairs
    return pmf


def per_type_failure_histograms(topology: Topology,
                                *,
                                scope: str = "all",
                                forbid_server_transit: bool = False
                                ) -> dict[str, dict[int, float]]:
    """Per-edge-type PMF of min-hop counts under failure of a uniformly
    random edge OF THAT TYPE.

    Returns {type_tag: F_t} where F_t(d) = (1/|U_t|) · sum_{u in U_t}
    (#pairs at distance d under u) / total_pairs. Each F_t sums to 1.0
    across its keys (including -1 for unreachable). type_tag is one of
    "intra", "s2t", "inter" (only types present in the scope appear).

    This is the per-edge-type building block; the topology-level average
    `avg_failure_histogram` is the |U_t|/|U|-weighted combination of these.
    """
    edges, tags = _failure_units(topology, scope=scope)
    if not edges:
        return {}

    n = len(topology.servers)
    total_pairs = n * (n - 1) // 2

    by_type: dict[str, dict[int, float]] = {}
    counts_per_type: dict[str, int] = {}
    for edge, tag in zip(edges, tags):
        counts_per_type[tag] = counts_per_type.get(tag, 0) + 1
        M = distance_matrix(topology, [edge],
                            forbid_server_transit=forbid_server_transit)
        edge_pmf = _pmf_from_distance_matrix(M, n, total_pairs)
        bucket = by_type.setdefault(tag, {})
        for d, p in edge_pmf.items():
            bucket[d] = bucket.get(d, 0.0) + p

    # Normalize each per-type sum into an average, and fill zero bins so
    # downstream rendering has no gaps.
    out: dict[str, dict[int, float]] = {}
    for tag, bucket in by_type.items():
        k = counts_per_type[tag]
        averaged = {d: p / k for d, p in bucket.items()}
        finite = [d for d in averaged if d >= 0]
        if finite:
            for d in range(0, max(finite) + 1):
                averaged.setdefault(d, 0.0)
        out[tag] = dict(sorted(averaged.items()))
    return out


def delta_avg_failure_histogram(topology: Topology,
                                *,
                                scope: str = "all",
                                forbid_server_transit: bool = False
                                ) -> dict[int, float]:
    """Per-pair hop-increase histogram averaged over single-edge failures.

    For each failure unit u and each (i<j) pair, compute Δ_u(i,j) =
    M_u[i,j] − M_base[i,j]. Histogram these over all (pair, u) combinations,
    averaged across units. Bar at k = avg over u of (fraction of pairs whose
    min-hop count increases by exactly k under failure of u).

    Bars at k ∈ {0, +1, +2, ...} represent "no change", "one hop longer",
    "two hops longer", etc. NaN (unreachable under u) goes to the -1
    bucket. The histogram sums to 1.0 across all keys.
    """
    from Heatmaps.fast_distance import distance_matrix_fast

    edges, _tags = _failure_units(topology, scope=scope)
    n_units = len(edges)
    if n_units == 0:
        return {}

    n = len(topology.servers)
    total_pairs = n * (n - 1) // 2
    M_base = distance_matrix_fast(topology, (),
                                  forbid_server_transit=forbid_server_transit)
    iu, ju = np.triu_indices(n, k=1)
    base_vals = M_base[iu, ju]

    accum: dict[int, float] = {}
    for edge in edges:
        M = distance_matrix_fast(topology, [edge],
                                 forbid_server_transit=forbid_server_transit)
        vals = M[iu, ju]
        delta = vals - base_vals  # NaN propagates from `vals`
        nan_count = int(np.isnan(delta).sum())
        finite = delta[~np.isnan(delta)].astype(int)
        if nan_count:
            accum[-1] = accum.get(-1, 0.0) + (nan_count / total_pairs) / n_units
        if finite.size:
            uniq, cnts = np.unique(finite, return_counts=True)
            for v, c in zip(uniq, cnts):
                k = int(v)
                accum[k] = accum.get(k, 0.0) + (c / total_pairs) / n_units

    finite_keys = [k for k in accum if k >= 0]
    if finite_keys:
        for k in range(0, max(finite_keys) + 1):
            accum.setdefault(k, 0.0)
    return dict(sorted(accum.items()))


def _type_weights(topology: Topology, scope: str
                  ) -> dict[str, float]:
    """Weight per edge-type: |U_t| / |U|. Sums to 1 over present types."""
    _edges, tags = _failure_units(topology, scope=scope)
    counts: dict[str, int] = {}
    for t in tags:
        counts[t] = counts.get(t, 0) + 1
    total = sum(counts.values())
    return {t: c / total for t, c in counts.items()} if total else {}


def avg_failure_histogram(topology: Topology,
                          *,
                          scope: str = "all",
                          forbid_server_transit: bool = False
                          ) -> dict[int, float]:
    """Fraction-of-pairs PMF F(d) of min-hop counts under a uniformly
    random single-edge-unit failure.

    Equivalent to the |U_t|/|U|-weighted combination of the per-edge-type
    PMFs from `per_type_failure_histograms`:
        F(d) = sum_t (|U_t|/|U|) · F_t(d)
    """
    per_type = per_type_failure_histograms(
        topology, scope=scope, forbid_server_transit=forbid_server_transit)
    if not per_type:
        return {}
    weights = _type_weights(topology, scope=scope)

    combined: dict[int, float] = {}
    for tag, F_t in per_type.items():
        w = weights[tag]
        for d, p in F_t.items():
            combined[d] = combined.get(d, 0.0) + w * p

    finite_keys = [d for d in combined if d >= 0]
    if finite_keys:
        for d in range(0, max(finite_keys) + 1):
            combined.setdefault(d, 0.0)
    return dict(sorted(combined.items()))


def plot_deltamaxfail(topology: Topology,
                      scope: str = "all",
                      out_path: str | Path | None = None,
                      forbid_server_transit: bool = False) -> Path:
    """Render the (maxfail - nofail) delta heatmap for the same topology/scope."""
    M = delta_max_distance_matrix(topology, scope, forbid_server_transit=forbid_server_transit)
    tag = f"deltamaxfail_{scope}"
    suffix = "_nostransit" if forbid_server_transit else ""
    if out_path is not None:
        out = Path(out_path)
    else:
        out = _OUT_DIR / "deltamaxfail" / f"{topology.instance_key()}{suffix}_{tag}.png"

    _render(M, out,
            title=f"{topology.instance_key()}{suffix}  [deltamaxfail/{scope}]",
            cbar_label="hop count increase")
    return out
