"""
Fast ECMP routing, mathematically identical to
assign_and_plot.assign_od_to_edges_shortest(split_equal_shortest=True):

    every demand S[s,t] is split evenly over ALL shortest s->t paths, GPUs never forward.

That function enumerates the paths of every GPU pair separately (minutes to hours per workload
at 1024 GPUs). Here one
BFS per source counts shortest paths (sigma) and a single backward sweep pushes all of that
source's demands down the shortest-path DAG at once:

    flow(v -> w) = sigma(v) / sigma(w) * (S[s,w] + flow leaving w)

`python -m common.route_workloads --engine reference` routes with the assign_and_plot functions
themselves, for a link-by-link comparison.

`ecmp_mean_path_cost` evaluates the paper's delay model (Sec. 5.4) averaged over the same
equal-cost paths:  D[s,t] = S[s,t] / bw * mean_paths( sum_e 1 / (1 - rho_e) ).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class Router:
    def __init__(self, G, n: int) -> None:
        self.n = n
        self.N = G.number_of_nodes()
        self.edges: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in G.edges()]
        self.adj: List[List[Tuple[int, int]]] = [[] for _ in range(self.N)]
        for eid, (a, b) in enumerate(self.edges):
            self.adj[a].append((b, eid))

    def _bfs(self, s: int):
        """dist, sigma (#shortest paths), BFS order and predecessor lists [(pred, eid)]."""
        n, adj = self.n, self.adj
        dist = [-1] * self.N
        sigma = [0] * self.N
        preds: List[List[Tuple[int, int]]] = [[] for _ in range(self.N)]
        dist[s], sigma[s] = 0, 1
        order = [s]
        i = 0
        while i < len(order):
            a = order[i]; i += 1
            if a < n and a != s:            # a GPU that is not the source never forwards
                continue
            da, sa = dist[a], sigma[a]
            for b, eid in adj[a]:
                if dist[b] < 0:
                    dist[b] = da + 1
                    order.append(b)
                if dist[b] == da + 1:
                    sigma[b] += sa
                    preds[b].append((a, eid))
        return dist, sigma, order, preds

    def route(self, od: np.ndarray):
        """Returns (load per directed edge [same order as G.edges()], hop matrix n x n)."""
        n = self.n
        load = [0.0] * len(self.edges)
        hops = np.zeros((n, n), dtype=np.int16)
        for s in range(n):
            dist, sigma, order, preds = self._bfs(s)
            hops[s, :] = dist[:n]
            row = od[s]
            if not row.any():
                continue
            val = [0.0] * self.N
            for t in np.nonzero(row)[0]:
                t = int(t)
                if t != s and dist[t] > 0:
                    val[t] = float(row[t])
            for w in reversed(order):
                x = val[w]
                if x == 0.0 or w == s:
                    continue
                x /= sigma[w]
                for v, eid in preds[w]:
                    c = x * sigma[v]
                    load[eid] += c
                    val[v] += c
        return np.asarray(load, dtype=np.float64), hops

    def ecmp_mean_path_cost(self, edge_cost: np.ndarray) -> np.ndarray:
        """n x n matrix: mean over all shortest s->t paths of sum(edge_cost on the path)."""
        n = self.n
        ec = edge_cost.tolist()
        out = np.zeros((n, n), dtype=np.float64)
        for s in range(n):
            dist, sigma, order, preds = self._bfs(s)
            acc = [0.0] * self.N               # sum of path costs over all shortest paths to w
            for w in order:
                if w == s:
                    continue
                a = 0.0
                for v, eid in preds[w]:
                    a += acc[v] + sigma[v] * ec[eid]
                acc[w] = a
            for t in range(n):
                if t != s and sigma[t]:
                    out[s, t] = acc[t] / sigma[t]
        return out
