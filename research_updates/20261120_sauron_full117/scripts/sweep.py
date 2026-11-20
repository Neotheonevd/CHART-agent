"""Preregister and execute an all-117 comparison using the released Sauron verifier."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from one import OUT, PARENT, PILOT, PILOT_SCRIPTS, READER, TRACES, digest, read, sha, write

PREFIX = "research_updates/20261120_sauron_full117/"


def prepare():
    old = read(PILOT / "FORK.json")
    native = read(PILOT / "PREDICTIONS.json")
    assert len(native) == 2 and all(v["status"] == "complete" for v in native.values())
    assert all(sha(PILOT / n) == h for n, h in read(PILOT / "FROZEN.json").items())
    reader = read(READER / "PROTOCOL.json")
    assert len(reader["cases"]) == len(set(reader["cases"])) == 117 and set(native) <= set(reader["cases"])
    files = ("one.py", "sweep.py")
    assert all(sha(PILOT_SCRIPTS / n) == h for n, h in old["source_code"].items())
    assert sha(PILOT_SCRIPTS / "fork_budget.py") == old["fork_code"]
    spec = dict(benchmark=old["benchmark"], paper=old["paper"], author_repo=old["author_repo"], revision=old["revision"],
                previous_author_release=read(PILOT / "GITHUB_results.json")["revision"],
                source_registry_sha256=old["source_registry_sha256"], source_code=old["source_code"],
                helper_sha256=old["fork_code"], full_code={n: sha(HERE / n) for n in files}, cases=reader["cases"],
                pilot_hashes={c: digest(v) for c, v in native.items()}, cohorts={"all": reader["cases"], **reader["folds"]},
                pinned_reader_predictions=sha(READER / "PREDICTIONS.json"), pinned_reader=sha(READER / "FROZEN.json"),
                parent_protocol=sha(PARENT / "PROTOCOL.json"), model=old["model"], temperature=0, thinking="disabled",
                author_run_cap=old["author_run_cap"], comparison_cap=old["comparison_cap"], max_output=4096,
                design="All official GAIA117, both pilot trajectories retained exactly, original Sauron source and 21-criterion TRAIL adapter held fixed. Each other trajectory starts without a prior response. One logical trial per case, with original ordered, single-worker author search and checking. Use only read-only tools over the recorded input, outputs, calls and captured results. No scoring labels in generation. For a stopped host job resume its exact wire prefix without resending unknown calls.",
                endpoints="Record every server response, every source-verified criterion and official location-category pair. Report same seven-call/360000-token prefix and author-complete or author-limit result separately, their coverage and cost. Incomplete per-criterion evaluations yield only pairs already finalized with valid evidence, and all 117 traces stay in the denominator. Explicitly report number of complete 21-criterion tasks, missing tool results and unresolvable calls. Replaying and grading outputs are distinct.",
                comparisons="Primary comparator for Sauron is the unmodified matched-backbone teammate, and the pre-existing frozen evidence-reading CERI variant from draws I/J. Learnt and handwritten CERI read policies may be shown separately. Compare each method on native locations and under the same Sauron appendix D.3 position conversion. Report per-trace macro joint recall, precision, category F1, localization and unweighted counts. Pair by trace and average the two CERI draws per unique trace before bootstrapping. A seven-call truncation measures early progress for the original author schedule. Native full methods use different compute. Never describe incomplete author coverage, partial results, or comparisons on earlier development traces as an external independent SOTA win.")
    write(OUT / "PROTOCOL.json", spec)
    print("registered", len(spec["cases"]), "GAIA trajectories,", len(native), "authenticated completed pilot trajectories")


def job(task, mode):
    completed = OUT / "records" / mode / (task + ".json")
    if completed.exists():
        doc = read(completed)
        assert doc["case"] == task and doc["calls"] == len(doc["receipts"])
        return doc["status"], doc["calls"]
    log = OUT / "logs" / mode / (task + "_" + str(time.time_ns()) + ".txt")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", PYTHONUTF8="1")
    cmd = [sys.executable, "-s", "-P", "-B", "-X", "utf8", "-u", str(HERE / "one.py"), mode, task]
    with log.open("x", encoding="utf8") as handle:
        rc = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"Author task {task} stopped with exit {rc}; local diagnostic in {log.name}")
    doc = read(completed)
    return doc["status"], doc["calls"]


def execute(mode, workers):
    p = read(OUT / "PROTOCOL.json")
    assert all(sha(HERE / n) == v for n, v in p["full_code"].items())
    assert sha(PILOT_SCRIPTS / "fork_budget.py") == p["helper_sha256"]
    if mode == "preflight":
        cases = list(p["pilot_hashes"])
    else:
        registration = read(OUT / "GITHUB_protocol.json")
        data = (OUT / "PROTOCOL.json").read_bytes()
        assert registration["checked_blobs"][PREFIX + "PROTOCOL.json"] == hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        cases = sorted(p["cases"], key=lambda k: digest(["full117-sauron", k]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, task, mode): task for task in cases}
        for i, f in enumerate(as_completed(futures), 1):
            status, calls = f.result()
            print(mode, i, "/", len(cases), futures[f], status, calls, flush=True)
    if mode == "preflight":
        write(OUT / "PREFLIGHT.json", {c: dict(public_sha256=sha(OUT / "records/preflight" / (c + ".json")),
                                                full=read(OUT / "records/preflight" / (c + ".json"))["calls"]) for c in cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "preflight", "live", "offline"))
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    args = cli.parse_args()
    prepare() if args.stage == "prepare" else execute(args.stage, args.workers)
