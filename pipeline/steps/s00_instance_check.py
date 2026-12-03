"""
Fat-tree check: the three code bases build the same Fat-tree for n = 64 ... 4096 -
graph_overloading FatTree (Figs 4-9, Appendix A), Section 6 FatTreeSec6 (Figs 11-13, Table 2) and
power_cost_energy FatTreeTable (Table 1 counts, Appendix B). Compared by neighbourhood signatures with GPU ids
fixed (paperlib.instances.check_equivalence).
Usage:  python -B s00_instance_check.py      Writes: outputs/work/instance_check.csv (stops if any size differs)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib.instances import check_equivalence  # noqa: E402

df = pd.DataFrame(check_equivalence())
P.WORK.mkdir(parents=True, exist_ok=True)
df.to_csv(P.WORK / "instance_check.csv", index=False)
print(df.to_string(index=False))
if not df.identical.all():
    raise SystemExit("instance check FAILED: the code bases build different Fat-trees")
