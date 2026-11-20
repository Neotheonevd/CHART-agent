"""Quote the same amended evidence for budget admission and actual deployment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import inspect
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import FunctionType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("who_coverage_deployment", HERE/"study.py")
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def quote(request, history, mode):
    revised, _ = job.windows.extend(request, history, mode)
    return revised


class AdmissionPlan:
    def __init__(self, original, history, mode):
        self.original, self.history, self.mode = original, history, mode

    @property
    def expanded(self):
        return quote(self.original.expanded, self.history, self.mode)

    @property
    def ordinary(self):
        return quote(self.original.ordinary, self.history, self.mode)


def scheduler(mode, public):
    engine = job.ENGINE
    original = engine.execute_phase
    # The native phase loop asks cached_plan for the request it quotes before opening a case.
    # Keep every byte of the phase loop and the actual run_case function. Substitute only its preview.
    def preview(case, public_json, seed_json):
        return AdmissionPlan(engine.cached_plan(case, public_json, seed_json), public[case]["history"], mode)
    namespace = dict(original.__globals__, cached_plan=preview)
    revised = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    revised.__kwdefaults__ = original.__kwdefaults__
    return revised


def terms():
    return dict(base_protocol=job.sha(job.OUT/"PROTOCOL.json"), adapter=job.sha(Path(__file__)),
        native_allocator=job.sha(Path(inspect.getfile(job.ENGINE.execute_phase))),
        condition="At the first reopened case the native allocator compared the actual modified request with an unmodified preview and raised AssertionError. No final study outcomes were graded before this correction.",
        change="Apply the already registered windows.extend to the preview used for rank and admission. The original allocator still checks exact request and reservation equality, charges tokens, selects cases and enforces all caps. Provider-facing code, original allocations, evidence selection, cohort, grade and decision criteria stay pinned.",
        scope="All ten prespecified cells. Keep every physical request made before interruption. Exact causal prefixes may be reused; all other replies and any unconsumed physical work are accounted separately. No fallback for an unknown provider response.")


def check(plan_only=False):
    job.checked()
    registered = job.OUT/"ADMISSION_AMENDMENT.json"
    if plan_only:
        job.seal(registered, terms())
    assert job.load(registered) == terms()


def verify_preview():
    """Compare the admitted body's hash and reserve to every charged archived preflight proposal."""
    import json
    protocol = job.checked()
    public = job.load(job.MASK/"inputs/public.json")
    preflight = job.load(job.OUT/"PREFLIGHT.json")
    inspected = {}
    for draw in job.DRAWS:
        old = job.Archive(draw, protocol)
        checks = 0
        for mode in job.windows.MODES:
            expected = {r["original"]:r for r in preflight[draw][mode]}
            for (case, _pos, _parent, key), (data, _result) in old.entries.items():
                if key not in expected:
                    continue
                message = {"messages": json.loads(data)["messages"]}
                new = quote(message, public[case]["history"], mode)
                planned = job.ENGINE.io.Request.build("before", new)
                original = job.ENGINE.io.Request.build("before", message)
                record = expected[key]
                assert planned.key == record["request"] and original.key == key
                assert original.reserve-planned.reserve == record["before_bytes"]-record["after_bytes"]
                checks += 1
        assert checks == sum(map(len, preflight[draw].values()))
        inspected[draw] = checks
    print("Archived proposal previews checked", inspected)


def run_cell(cell, replay):
    original = job.intervention
    @contextmanager
    def corrected(mode, public, notes):
        with original(mode, public, notes), patch.object(job.ENGINE, "execute_phase", scheduler(mode, public)):
            yield
    with patch.object(job, "intervention", corrected):
        job.cell_run(cell, replay)


def batch(action, workers):
    root = job.OUT / ("offline" if action == "replay" else "cells")
    root.mkdir(exist_ok=True)
    def worker(cell):
        if (root/cell/"SEALED.json").exists():
            assert all(job.sha(root/cell/n) == h for n,h in job.load(root/cell/"SEALED.json").items())
            return 0
        with (root/(cell+".log")).open("a", encoding="utf8") as log:
            return subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),action,"--cell",cell],
                                  stdout=log, stderr=log).returncode
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(worker, c): c for c in job.CELLS}
        exits = {}
        for task in as_completed(tasks):
            cell = tasks[task]
            exits[cell] = task.result()
            print(cell, exits[cell], flush=True)
    if any(exits.values()):
        raise RuntimeError(f"Incomplete cells: {exits}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register","check","live","replay"))
    cli.add_argument("--cell", choices=job.CELLS)
    cli.add_argument("--workers", type=int, default=8, choices=range(1,11))
    args = cli.parse_args()
    check(args.action == "register")
    if args.action == "check":
        verify_preview()
    elif args.action != "register":
        if args.cell:
            run_cell(args.cell, args.action == "replay")
        else:
            batch(args.action, args.workers)
