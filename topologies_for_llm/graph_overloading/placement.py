"""
Placement / embedding layer for the fixed-fabric subset study.

Background
----------
The rest of the pipeline assumes a job *fills* the fabric: logical rank ``i`` lives on
physical node ``i`` (identity placement). Here we model a fixed ``fabric_size``-GPU
datacenter in which a job uses only a subset of GPUs. The traffic (OD) matrix is
placement-independent; only the mapping ``rank -> physical node`` changes.

A job with ``k`` GPUs is represented as a ``fabric_size x fabric_size`` OD that is zero
except on the chosen physical node indices, carrying the job's ``k x k`` traffic. This
makes every topology uniform (all analysis runs at ``fabric_size``) and lets two jobs be
superposed on disjoint node sets for the concurrent scenario.

Everything here is a pure function on ``scipy.sparse`` matrices / plain lists so it can be
reused by both the graph-overloading driver (Pipeline 2) and ``Topologies Runtime.py``
(Pipeline 1).
"""
from __future__ import annotations

import random
from typing import List, Sequence, Tuple

import numpy as np
from scipy import sparse

FABRIC_SIZE_DEFAULT = 1024

# Accepted spellings for each placement kind.
_NEAR = {"near", "packed", "contiguous", "block"}
_FAR = {"far", "scattered", "strided", "spread"}
_RANDOM = {"random", "rand", "shuffle"}
_DISPERSED = {"dispersed", "balanced", "even", "roundrobin", "round-robin"}


def make_placement(
    kind: str,
    k: int,
    fabric_size: int = FABRIC_SIZE_DEFAULT,
    *,
    stride: int | None = None,
    seed: int | None = None,
    offset: int = 0,
    exclude: "set[int] | None" = None,
    hbi_size: int = 8,
) -> List[int]:
    """
    Return the list of ``k`` distinct physical node ids a job occupies.

    kind:
      - "near"      : contiguous slots (packs whole compute nodes / a group; shortest paths).
      - "far"       : evenly strided slots (default stride spreads the job across the pool,
                      ~one GPU per HBI/leaf). NOTE: an even stride that is a multiple of the
                      HBI size lands every rank on the same in-HBI slot, which RAIL-ALIGNS
                      the job; on rail-based topologies that can be cheaper than a random
                      scatter. Pass an explicit ``stride`` not divisible by the HBI size to
                      also vary the slot for a maximally-distant scatter.
      - "dispersed" : deterministic *maximally-even* spread - one GPU per HBI like "far",
                      but with the in-HBI slot rotated (``stride*t + t % hbi_size``) so it is
                      NOT rail-aligned. A collision-free control for random: it dilutes load
                      as much as random but places heavy flows in balanced, non-colliding
                      positions, so it should match random in the CDF body yet beat it in the
                      tail. (Full-fabric only; does not support ``exclude``.)
      - "random"    : a reproducible random sample (fixed ``seed``).

    ``exclude`` : optional set of physical node ids already taken by another job. When
    given, placement is chosen only from the *free pool* ``[0, fabric_size) \\ exclude``,
    which is how a second (concurrent) job is placed around the first. ``offset``/``stride``
    are interpreted as positions/steps *within the free pool*, not raw node ids. With no
    ``exclude`` the pool is the whole fabric and behavior is unchanged.

    Node ids returned are always sorted ascending, distinct, in ``[0, fabric_size)``, and
    disjoint from ``exclude``.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if k > fabric_size:
        raise ValueError(f"k={k} cannot exceed fabric_size={fabric_size}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")

    key = kind.strip().lower()

    if key in _DISPERSED:
        if exclude:
            raise ValueError("dispersed placement is full-fabric only; does not support exclude")
        if stride is None:
            stride = fabric_size // k
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        ids = [offset + stride * t + (t % hbi_size) for t in range(k)]
        if ids[-1] >= fabric_size or len(set(ids)) != k:
            raise ValueError(
                f"dispersed placement out of range/degenerate (last id {ids[-1]}, "
                f"fabric_size {fabric_size}); reduce stride/offset or k"
            )
        return ids

    exclude = exclude or set()
    pool = [i for i in range(fabric_size) if i not in exclude]
    if k > len(pool):
        raise ValueError(f"k={k} exceeds free pool size {len(pool)} (fabric_size={fabric_size}, "
                         f"{len(exclude)} excluded)")

    if key in _NEAR:
        if offset + k > len(pool):
            raise ValueError(
                f"near placement out of range: offset({offset})+k({k}) > free pool size({len(pool)})"
            )
        return pool[offset:offset + k]

    if key in _FAR:
        if stride is None:
            stride = len(pool) // k
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        last = offset + stride * (k - 1)
        if last >= len(pool):
            raise ValueError(
                f"far placement out of range: last pool index {last} >= free pool size({len(pool)}). "
                f"Reduce stride (got {stride}) or offset (got {offset})."
            )
        return [pool[offset + stride * t] for t in range(k)]

    if key in _RANDOM:
        rng = random.Random(seed)
        return sorted(rng.sample(pool, k))

    raise ValueError(
        f"unknown placement kind {kind!r}; expected one of near/far/random"
    )


_SEPARATE = {"separate", "disjoint", "isolated"}
_INTERLEAVED = {"interleaved", "far", "intermittent", "spread"}


def concurrent_placements(
    kind: str,
    k_large: int,
    k_small: int,
    fabric_size: int = FABRIC_SIZE_DEFAULT,
    *,
    seed: int = 0,
) -> Tuple[List[int], List[int]]:
    """
    Physical node ids for two co-scheduled jobs (large + small), guaranteed disjoint.

    kind:
      - "separate"    : each job packed in its own contiguous region (large on the low
                        slots, small right after). Minimal shared infrastructure.
      - "interleaved" : both jobs confined to one shared region of size
                        ``k_large + k_small``; the small job is evenly strided through
                        it and the large job fills the gaps. "Intermittent but
                        quasi-optimal" - maximises path sharing / contention.
      - "dispersed"   : the small job is spread deterministically across the WHOLE fabric
                        (even, slot-rotated - one GPU per HBI) and the large job is packed
                        into the remaining free slots. The collision-free counterpart of
                        "random": same wide interleave, but balanced placement instead of
                        chance.
      - "random"      : both jobs placed at random over the whole fabric (disjoint).
    """
    key = kind.strip().lower()

    if key in _SEPARATE:
        ids_large = make_placement("near", k_large, fabric_size, offset=0)
        ids_small = make_placement("near", k_small, fabric_size, offset=k_large)
    elif key in _INTERLEAVED:
        region = k_large + k_small
        if region > fabric_size:
            raise ValueError(f"region {region} exceeds fabric_size {fabric_size}")
        ids_small = make_placement("far", k_small, region, stride=max(1, region // k_small))
        exclude = set(ids_small) | set(range(region, fabric_size))
        ids_large = make_placement("near", k_large, fabric_size, exclude=exclude)
    elif key in _DISPERSED:
        ids_small = make_placement("dispersed", k_small, fabric_size)
        ids_large = make_placement("near", k_large, fabric_size, exclude=set(ids_small))
    elif key in _RANDOM:
        ids_small = make_placement("random", k_small, fabric_size, seed=seed)
        ids_large = make_placement("random", k_large, fabric_size, seed=seed + 1, exclude=set(ids_small))
    else:
        raise ValueError(f"unknown concurrent kind {kind!r}; expected separate/interleaved/random")

    assert not (set(ids_large) & set(ids_small)), "concurrent jobs must be disjoint"
    return ids_large, ids_small


def embed_od(
    job_od,
    node_ids: Sequence[int],
    fabric_size: int = FABRIC_SIZE_DEFAULT,
) -> sparse.csr_matrix:
    """
    Embed a ``k x k`` job OD onto ``fabric_size`` physical nodes.

    Produces a ``fabric_size x fabric_size`` CSR matrix with
    ``out[node_ids[i], node_ids[j]] = job_od[i, j]``. This is exactly the
    permutation embedding ``P . OD . P^T`` restricted to the active nodes, built in a
    single O(nnz) sparse construction. All non-active rows/cols are empty.
    """
    M = sparse.csr_matrix(job_od)
    k = M.shape[0]
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"job_od must be square, got shape {M.shape}")
    node_ids = np.asarray(node_ids, dtype=np.int64)
    if node_ids.shape[0] != k:
        raise ValueError(f"len(node_ids)={node_ids.shape[0]} must equal job size k={k}")
    if k > fabric_size:
        raise ValueError(f"job size k={k} cannot exceed fabric_size={fabric_size}")
    if node_ids.min(initial=0) < 0 or (k > 0 and node_ids.max(initial=0) >= fabric_size):
        raise ValueError("node_ids must all be in [0, fabric_size)")
    if len(set(node_ids.tolist())) != k:
        raise ValueError("node_ids must be distinct")

    coo = M.tocoo()
    rows = node_ids[coo.row]
    cols = node_ids[coo.col]
    out = sparse.csr_matrix(
        (coo.data, (rows, cols)), shape=(fabric_size, fabric_size)
    )
    out.sum_duplicates()
    return out


def combine_jobs(
    jobs: Sequence[Tuple["sparse.spmatrix", Sequence[int]]],
    fabric_size: int = FABRIC_SIZE_DEFAULT,
) -> sparse.csr_matrix:
    """
    Superpose several jobs, each embedded on its own physical node set, into one
    ``fabric_size x fabric_size`` OD (the concurrent scenario).

    Node sets must be pairwise disjoint (a physical GPU can host at most one job).
    Because the sets are disjoint the result is block-structured: all cross-job entries
    are exactly zero.
    """
    if not jobs:
        raise ValueError("combine_jobs requires at least one job")

    seen: set[int] = set()
    total = sparse.csr_matrix((fabric_size, fabric_size), dtype=float)
    for job_od, node_ids in jobs:
        node_set = set(int(x) for x in node_ids)
        overlap = seen & node_set
        if overlap:
            raise ValueError(
                f"jobs must occupy disjoint physical nodes; overlap on {sorted(overlap)[:8]}..."
            )
        seen |= node_set
        total = total + embed_od(job_od, node_ids, fabric_size)
    return total.tocsr()


def permutation_from_placement(node_ids: Sequence[int]) -> List[int]:
    """
    The length-``k`` array Pipeline 1 (``Topologies Runtime.py``) needs:
    ``placement[rank] = physical node id``. This is simply the node id list; provided as
    a named helper so intent is explicit at call sites.
    """
    return [int(x) for x in node_ids]


# --------------------------------------------------------------------------------------
# Verification helpers (invariants asserted by the study driver / tests).
# --------------------------------------------------------------------------------------

def verify_embedding(
    job_od,
    embedded: "sparse.spmatrix",
    node_ids: Sequence[int],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-3,
) -> None:
    """
    Assert the embedding preserved the job's traffic exactly:
      - per-rank send (row) and receive (col) totals match on the active nodes,
      - total bytes are conserved,
      - every inactive physical node carries zero traffic,
      - the diagonal stays zero (a GPU never sends to itself).
    Raises AssertionError on any violation.
    """
    M = sparse.csr_matrix(job_od)
    E = sparse.csr_matrix(embedded)
    node_ids = np.asarray(node_ids, dtype=np.int64)

    row_orig = np.asarray(M.sum(axis=1)).ravel()
    col_orig = np.asarray(M.sum(axis=0)).ravel()
    row_emb = np.asarray(E.sum(axis=1)).ravel()[node_ids]
    col_emb = np.asarray(E.sum(axis=0)).ravel()[node_ids]

    assert np.allclose(row_orig, row_emb, rtol=rtol, atol=atol), "row (send) totals not preserved"
    assert np.allclose(col_orig, col_emb, rtol=rtol, atol=atol), "col (recv) totals not preserved"
    assert np.isclose(float(M.sum()), float(E.sum()), rtol=rtol, atol=atol), "total bytes not conserved"

    # Inactive nodes must be empty.
    active = np.zeros(E.shape[0], dtype=bool)
    active[node_ids] = True
    total_active = float(E[active][:, active].sum())
    assert np.isclose(total_active, float(E.sum()), rtol=rtol, atol=atol), "traffic leaked to inactive nodes"

    # Zero diagonal.
    assert np.isclose(float(E.diagonal().sum()), 0.0, atol=atol), "diagonal (self-traffic) is nonzero"


def verify_disjoint_blocks(
    combined: "sparse.spmatrix",
    node_sets: Sequence[Sequence[int]],
    job_totals: Sequence[float],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-3,
) -> None:
    """
    For the concurrent scenario: assert total bytes equal the sum of per-job totals and
    that there is no cross-job traffic (block isolation).
    """
    C = sparse.csr_matrix(combined)
    assert np.isclose(float(C.sum()), float(sum(job_totals)), rtol=rtol, atol=atol), \
        "combined total != sum of job totals"

    n = C.shape[0]
    owner = -np.ones(n, dtype=np.int64)
    for jid, nodes in enumerate(node_sets):
        owner[np.asarray(nodes, dtype=np.int64)] = jid

    coo = C.tocoo()
    if coo.nnz:
        src_job = owner[coo.row]
        dst_job = owner[coo.col]
        cross = (src_job != dst_job) | (src_job < 0) | (dst_job < 0)
        leaked = float(np.abs(coo.data[cross]).sum())
        assert np.isclose(leaked, 0.0, atol=atol), f"cross-job traffic present: {leaked}"
