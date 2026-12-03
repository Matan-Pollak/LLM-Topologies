"""
Compare the Figs. 8-9 per-workload results (outputs/work/fig08_09, all 55 workloads) with the stored reference
results of the same computation in numerical_outputs/common.
Usage:  python -B s04c_check_reference.py      Writes: outputs/work/fig08_09/check_against_reference.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402

W = P.work_dir("fig08_09")
ref = {"per_workload_delay_summary": P.NUMOUT / "common" / "per_workload_delay_summary",
       "per_workload_cdf": P.NUMOUT / "common" / "per_workload_cdf"}
log = (W / "run_log.txt").read_text(encoding="utf-8")
rows = []
for sub, rdir in ref.items():
    for w in P.workloads():
        name = ("delay_summary_" if sub.endswith("summary") else "cdf_") + w + ".csv"
        a = pd.read_csv(W / sub / name, float_precision="round_trip")
        b = pd.read_csv(rdir / name, float_precision="round_trip")
        rows.append({"kind": sub, "workload": w, "recomputed_in_this_run": w in log, "identical": a.equals(b)})
df = pd.DataFrame(rows)
df.to_csv(W / "check_against_reference.csv", index=False)
print(f"{int(df.recomputed_in_this_run.sum())}/{len(df)} files recomputed, {int(df.identical.sum())}/{len(df)} identical")
