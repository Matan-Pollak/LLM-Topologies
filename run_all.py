"""
Run the whole pipeline, from the input matrices in this repo to outputs/overleaf/.

Usage:  python -B run_all.py [--procs 10] [--scratch DIR] [--audit] [--skip-compile] [--from STEP] [--only STEP]

  --procs N        worker processes for the heavy steps (default 10)
  --scratch DIR    where s04a puts the large per-pair delay matrices (deleted per workload) and s10 compiles
                   (default: <temp>/llm_topologies_scratch)
  --audit          log every file opened outside this repo by any process (pipeline/audit/sitecustomize.py) and fail
                   if one of them is not part of the Python installation / temp / matplotlib cache
  --skip-compile   skip s10 (needs pdflatex: MiKTeX or TeX Live, with pgfplots)
  --from STEP      start at this step name (resume); --only STEP runs that step alone

Each step's output goes to outputs/work/logs/<step>.log; the run stops at the first failing step.
Run time with --procs 4 on 4 cores: about 52 minutes (the Figs. 8-9 routing and Section 6 at 1024 GPUs dominate).
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS_DIR = ROOT / "pipeline" / "steps"
LOGS = ROOT / "outputs" / "work" / "logs"


def steps(procs: int, scratch: str, compile_: bool):
    s = [("instance_check", ["s00_instance_check.py"]),
         ("table1", ["s01_table1.py"]),
         ("fig04_05", ["s02_fig04_05.py"]),
         ("fig07", ["s03_fig07.py"]),
         ("fig08_09_run", ["s04a_fig08_09_run.py", scratch, str(procs)]),
         ("fig09_render", ["s04b_fig09_render.py"]),
         ("fig08_09_check", ["s04c_check_reference.py"]),
         ("fig08_one_link_hbi", ["s04d_fig08_one_link_hbi.py"])]
    for n in (128, 1024):
        for t in ("fat_tree", "dragonfly_plus", "hyperx"):
            s.append((f"sec6_{t}_{n}", ["s05a_sec6_compute.py", t, str(n), str(procs)]))
    s += [("sec6_check_pxn", ["s05b_sec6_check_pxn.py"]),
          ("sec6_render", ["s05c_sec6_render.py"]),
          ("sec6_total_pxn", ["s05d_sec6_total_pxn.py"])]
    for t in ("fat_tree", "hyperx", "dragonfly_plus"):
        s.append((f"appendix_{t}", ["s06a_appendix_compute.py", t, str(procs)]))
    s += [("appendix_render", ["s06b_appendix_render.py"]),
          ("pce_run", ["s07_power_cost_energy.py", "run"]),
          ("pce_plot", ["s07_power_cost_energy.py", "plot"]),
          ("package", ["s08_package.py"])]
    if compile_:
        s.append(("compile_check", ["s10_compile_check.py", scratch]))
    s.append(("overleaf_readme", ["s09_overleaf_readme.py"]))
    return s


def audit_report(audit_dir: Path) -> list[str]:
    """Paths opened outside the repo that are not part of the Python installation, temp or matplotlib cache."""
    import site
    allowed = {os.path.normcase(os.path.abspath(p)) for p in
               [sys.prefix, sys.base_prefix, sys.exec_prefix, tempfile.gettempdir(), site.getusersitepackages(),
                *site.getsitepackages(), str(Path.home() / ".matplotlib"), os.environ.get("MPLCONFIGDIR", str(ROOT))]}
    outside, bad = set(), []
    for f in audit_dir.glob("open_*.log"):
        outside |= {l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    for p in sorted(outside):
        if not any(p == a or p.startswith(a + os.sep) for a in allowed) and p not in ("nul", os.path.normcase(os.devnull), r"\\.\nul"):   # the null device
            bad.append(p)
    (ROOT / "outputs" / "work" / "audit_opened_outside_repo.txt").write_text(
        "\n".join(sorted(outside)) + "\n", encoding="utf-8")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--scratch", default=str(Path(tempfile.gettempdir()) / "llm_topologies_scratch"))
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--only")
    a = ap.parse_args()
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    audit_dir = ROOT / "outputs" / "work" / "audit"
    if a.audit:
        audit_dir.mkdir(parents=True, exist_ok=True)
        for f in audit_dir.glob("open_*.log"):
            f.unlink()
        env["PYTHONPATH"] = str(ROOT / "pipeline" / "audit") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["LLMT_AUDIT_DIR"] = str(audit_dir)
        env["LLMT_ROOT"] = str(ROOT)
    todo = steps(a.procs, a.scratch, not a.skip_compile)
    names = [n for n, _ in todo]
    if a.only:
        todo = [s for s in todo if s[0] == a.only]
    elif a.start:
        todo = todo[names.index(a.start):]
    t_all = time.time()
    for name, args in todo:
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(args)}", flush=True)
        with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-B", *args], cwd=STEPS_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"    {'ok' if r.returncode == 0 else 'FAILED'} in {time.time() - t0:.0f}s (log: outputs/work/logs/{name}.log)", flush=True)
        if r.returncode != 0:
            raise SystemExit(f"step {name} failed; fix it and resume with --from {name}")
    print(f"all steps done in {(time.time() - t_all) / 60:.1f} min")
    if a.audit:
        bad = audit_report(audit_dir)
        if bad:
            print("AUDIT: files opened outside the repo that are not part of the Python environment:")
            print("\n".join("  " + b for b in bad))
            raise SystemExit(1)
        print("AUDIT: no file outside the repo was opened except the Python environment, temp and matplotlib cache "
              "(full list: outputs/work/audit_opened_outside_repo.txt)")


if __name__ == "__main__":
    main()
