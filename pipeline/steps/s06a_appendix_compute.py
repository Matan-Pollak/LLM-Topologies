"""
Appendix A placement study (paper Figs. 14-27): recompute one topology's rows of seed_averaged_full.csv.

Same computation as graph_overloading/seed_average.py (compute_all), one topology at a time:
  per group (single 128-GPU job; 512 + 128 co-scheduled): the three deterministic reference placements at
  seed 0 and the stochastic placement over seeds 0..19 (mean, std); per placement: ECMP equal-split loads
  (loaded links) and per-pair delay = bytes x hops / 50 GB/s, summarised on seed_average.PCTS
  (seed_average._derived / _job_ods / GROUPS / SEEDS / SCALARS, run_placement_overhead.HOP_FUNCS).
Graphs: HyperX and Dragonfly+ from run_placement_study.build_fixed_fabrics() (as seed_average does);
  Fat-tree from paperlib.instances.go_fat_tree(1024).
Usage:  python -B s06a_appendix_compute.py <fat_tree|hyperx|dragonfly_plus> [n_procs]
Writes: outputs/cache/appendix/<topology>.csv  (+ .log)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib.instances import go_fat_tree  # noqa: E402
import run_placement_overhead as O  # noqa: E402
import seed_average as S  # noqa: E402

TOPO = sys.argv[1]
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 5
LABEL = {"fat_tree": "Fat Tree", "hyperx": "HyperX", "dragonfly_plus": "Dragonfly+"}[TOPO]
OUT = P.CACHE / "appendix"
_BASE = None


def _init():
    global _BASE
    if TOPO == "fat_tree":
        _BASE = go_fat_tree(S.R.FABRIC_SIZE)
    else:
        _BASE = S.R.build_fixed_fabrics()[LABEL]


def _task(args):
    kind, seed = args
    t0 = time.time()
    return kind, seed, S._derived(_BASE, *S._job_ods(kind, seed), O.HOP_FUNCS[S.HOPKEY[LABEL]]), time.time() - t0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for g in S.GROUPS.values():
        tasks += [(r, 0) for r in g["refs"]] + [(g["stoch"], s) for s in S.SEEDS]
    t_all = time.time()
    res = {}
    with open(OUT / f"{TOPO}.log", "w", encoding="utf-8") as log, Pool(NPROC, initializer=_init) as pool:
        for i, (kind, seed, d, dt) in enumerate(pool.imap_unordered(_task, tasks), 1):
            res[(kind, seed)] = d
            log.write(f"[{i}/{len(tasks)}] {kind} seed={seed} {dt:.0f}s\n"); log.flush()
        recs = []
        for gname, g in S.GROUPS.items():
            entries = [(r, res[(r, 0)], {"load_pct": np.zeros_like(S.PCTS), "delay_pct": np.zeros_like(S.PCTS),
                                          **{k: 0.0 for k in S.SCALARS}}, 1) for r in g["refs"]]
            per = [res[(g["stoch"], s)] for s in S.SEEDS]
            mean = {k: np.nanmean([d[k] for d in per], axis=0) for k in ("load_pct", "delay_pct")}
            std = {k: np.nanstd([d[k] for d in per], axis=0) for k in ("load_pct", "delay_pct")}
            for k in S.SCALARS:
                mean[k] = float(np.mean([d[k] for d in per])); std[k] = float(np.std([d[k] for d in per]))
            entries.append((g["stoch"], mean, std, S.N_SEEDS))
            for scen, m, s, seeds in entries:
                for k, p in enumerate(S.PCTS):
                    rec = {"topology": LABEL, "group": gname, "scenario": scen, "seeds": seeds, "percentile": p,
                           "load_mean": float(m["load_pct"][k]), "load_std": float(s["load_pct"][k]),
                           "delay_mean": float(m["delay_pct"][k]), "delay_std": float(s["delay_pct"][k])}
                    for sc in S.SCALARS:
                        rec[f"{sc}_mean"] = float(m[sc]); rec[f"{sc}_std"] = float(s[sc])
                    recs.append(rec)
        pd.DataFrame(recs).to_csv(OUT / f"{TOPO}.csv", index=False)
        log.write(f"DONE {len(recs)} rows in {time.time() - t_all:.0f}s\n")
    print(f"{TOPO}: {len(recs)} rows, {time.time() - t_all:.0f}s")
