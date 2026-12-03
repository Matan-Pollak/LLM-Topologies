"""File-access audit, active only when run_all.py --audit puts this folder on PYTHONPATH and sets LLMT_AUDIT_DIR.

Python imports `sitecustomize` at start-up in every process, including the multiprocessing workers, so the hook
below sees every file any step opens (data files and the source of every imported module: io.open_code raises the
same "open" audit event). Each distinct path outside the repo root is written once to <LLMT_AUDIT_DIR>/open_<pid>.log;
run_all.py then checks that none of them belongs to a project folder (only the Python installation, site-packages,
the temp folder and matplotlib's own cache are expected).
"""
import os
import sys

_dir = os.environ.get("LLMT_AUDIT_DIR")
if _dir:
    _root = os.path.normcase(os.path.abspath(os.environ["LLMT_ROOT"])) + os.sep
    _log = open(os.path.join(_dir, f"open_{os.getpid()}.log"), "a", encoding="utf-8")
    _seen = set()

    def _hook(event, args):
        if event != "open" or not args or isinstance(args[0], int) or args[0] is None:
            return
        try:
            p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        except Exception:
            return
        if p.startswith(_root) or p in _seen:
            return
        _seen.add(p)
        _log.write(p + "\n")
        _log.flush()

    sys.addaudithook(_hook)
