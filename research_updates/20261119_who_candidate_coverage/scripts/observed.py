"""Set the phase preview after the native per-case observer has opened its scope."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import admission

job = admission.job


def enter_phase(mode, public):
    # The original driver installs its observer after entering its evidence-intervention context.
    # Build the scheduling view on phase entry, so the unchanged run_case in it includes the observer.
    def run(*args, **kwargs):
        with patch.object(job.ENGINE, "execute_phase", native_phase):
            scheduled = preview(mode, public)
        return scheduled(*args, **kwargs)
    return run


native_phase = job.ENGINE.execute_phase
preview = admission.scheduler


def registration():
    return dict(admission=job.sha(job.OUT/"ADMISSION_AMENDMENT.json"), adapter=job.sha(Path(__file__)),
        reason="The admission adapter captured run_case before the read-only per-case observer was installed. All seven restarted cells stopped in that observer before scheduling a reopened case. Resolve the original function pointers on phase entry, after observer setup, using identical preview, selection, actual messages and accounting.",
        original_checks_retained=True, model_or_ranking_change=False,
        reporting="Keep both incomplete attempts and every physical reply. Score only the final sealed cohort for every scheduled cell.")


def cell(cell_name, replay):
    with patch.object(admission, "scheduler", enter_phase):
        admission.run_cell(cell_name, replay)


def dispatch(action, cells, workers):
    root = job.OUT/("offline" if action == "replay" else "cells")
    root.mkdir(exist_ok=True)
    def run_one(c):
        if (root/c/"SEALED.json").exists():
            assert all(job.sha(root/c/n) == h for n,h in job.load(root/c/"SEALED.json").items())
            return 0
        with (root/(c+".log")).open("a", encoding="utf8") as log:
            return subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),action,"--cell",c],
                                  stdout=log,stderr=log).returncode
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queued = {pool.submit(run_one,c):c for c in cells}
        errors = {}
        for future in as_completed(queued):
            c = queued[future]
            code = future.result()
            print(c, code, flush=True)
            if code:
                errors[c] = code
    if errors:
        raise RuntimeError(f"Cells requiring attention: {errors}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "live", "replay"))
    cli.add_argument("--cell", choices=job.CELLS)
    cli.add_argument("--workers", type=int, default=8, choices=range(1,11))
    cli.add_argument("--restarted-cells", action="store_true")
    args = cli.parse_args()
    admission.check()
    manifest = job.OUT/"OBSERVER_CORRECTION.json"
    if args.action == "register":
        job.seal(manifest, registration())
    else:
        assert job.load(manifest) == registration()
        if args.cell:
            cell(args.cell, args.action == "replay")
        else:
            selected = [c for c in job.CELLS if not args.restarted_cells or not c.endswith("_parent")]
            dispatch(args.action, selected, args.workers)
