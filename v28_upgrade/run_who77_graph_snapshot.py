"""Compare a graph-local modification with the original Who&When 77/184 code."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess

STAGED = Path(__file__).resolve().parent
NAME = "who184_snapshot77_graph_20261112"
IS_STAGED = STAGED.parent.name == "runtime"
OUT = STAGED.parent.parent if IS_STAGED else STAGED / "studies" / NAME
LIVE = OUT.parent.parent
ARCHIVE = OUT.parent / "framework_live_184_20261110"
SESSION = LIVE / "RESEARCH_SESSION_2026-11-05.json"
ARMS = ("full", "sealed77")
NEW = "full"
CASE_COUNT = 184


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root, pins):
    for name, expected in pins.items():
        if sha(root / name) != expected:
            raise RuntimeError(f"Frozen file changed: {root / name}")


def prepare(arm_descriptions=None, intervention=None):
    archive_seal = read(ARCHIVE / "FROZEN.json")
    verify(ARCHIVE, archive_seal)
    prior = read(ARCHIVE / "PROTOCOL.json")
    verify(ARCHIVE, prior["inputs"])
    snapshot = ARCHIVE / "code_snapshot"
    historical_paths = {
        (LIVE / name).resolve().relative_to(LIVE.parent).as_posix(): digest
        for name, digest in prior["code"].items()
    }
    verify(snapshot, historical_paths)
    OUT.mkdir(exist_ok=False)
    runtime = OUT / "runtime"
    dependencies = list(LIVE.glob("*.py"))
    for folder in (LIVE / "draft_rsi", LIVE / "v28_rsi", LIVE.parent / "upgrade_v2",
                   LIVE.parent / "implementation" / "corex_rsi"):
        dependencies.extend(folder.rglob("*.py"))
    for path in dependencies:
        name = path.relative_to(LIVE.parent).as_posix()
        target = runtime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(snapshot / name if name in historical_paths else path, target)
    verify(runtime, historical_paths)
    pins = {path.relative_to(runtime).as_posix(): sha(path) for path in sorted(runtime.rglob("*.py"))}
    protocol = {
        "n": CASE_COUNT,
        "arms": arm_descriptions or {"full": "sealed77 plus local graph", "sealed77": "fresh original comparator"},
        "archive": ARCHIVE.name,
        "archived_seal": archive_seal,
        "historical_code": historical_paths,
        "code": pins,
        "inputs": prior["inputs"],
        "model": prior["model"],
        "endpoint": prior["endpoint"],
        "per_case_arm": prior["per_case_arm"],
        "per_arm": prior["per_arm"],
        "batch": {key: len(arm_descriptions or ARMS) * value for key, value in prior["per_arm"].items()},
        "score_splits": prior["score_splits"],
        "best_full184_joint": prior["best_full184_joint"],
        "cohort_scope": "Who&When full 184, previously exposed benchmark, historical 32 and remaining 152 reported separately",
        "cache": "Only identical fresh requests within this batch, with full logical cost in both arms",
        "intervention": intervention or "Source-bound draft failure graph and a local consequential-adoption review in the original model slots",
    }
    (OUT / "PROTOCOL.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    # The original scorer opens this file only after prediction sealing.
    copy2(ARCHIVE / "SCORER_SOURCES.json", OUT / "SCORER_SOURCES.json")
    print(f"Prepared {len(pins)} Python files including {len(historical_paths)} verified historical files")


def cohort():
    protocol = read(OUT / "PROTOCOL.json")
    verify(OUT / "runtime", protocol["code"])
    verify(ARCHIVE, protocol["archived_seal"])
    verify(ARCHIVE, {name: pin for name, pin in protocol["inputs"].items() if name != "SCORER_SOURCES.json"})
    rows = read(ARCHIVE / "COHORT_PUBLIC.json")
    cases = {row["case"] for row in rows}
    if len(rows) != CASE_COUNT or len(cases) != CASE_COUNT:
        raise RuntimeError("Unexpected full benchmark cohort")
    for row in rows:
        if row["source_path"] not in protocol["inputs"] or not row["source_path"].startswith("public/"):
            raise RuntimeError("Unsealed public trajectory")
    return protocol, rows, read(ARCHIVE / "SEED.json")


def unknown_hashes():
    command = ["rg", "-l", "--no-ignore", "-g", "api.json", "-e",
               r'"status"\s*:\s*"(UNKNOWN|IN_FLIGHT)"', str(LIVE / "studies")]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError("Could not check historical request ledger")
    return {
        item["request_hash"] for path in result.stdout.splitlines()
        for item in read(Path(path)).get("receipts", ())
        if item.get("status") in {"UNKNOWN", "IN_FLIGHT"}
    }


def make_trials(old, seed):
    trials = {
        arm: old.FrameworkTrial("evolving", {
            "skill": seed, "framework": old.ARMS["full"],
            "probe_evidence": True, "schedule_reads": True,
        }) for arm in ARMS
    }
    for trial in trials.values():
        trial.update_after = frozenset()
        trial.live_ablation = True
    return trials


def validate(old, graph, rows, seed):
    trials = make_trials(old, seed)
    assert trials[NEW].active_hash == trials["sealed77"].active_hash
    for row in rows:
        old.runtime.previous.prior.legacy.who_public(ARCHIVE / row["source_path"])
    sources = {"4a": 4, "6a": 6, "r0": 8}
    edges = [
        {"from_span": "4a", "to_span": "6a", "relation": "adopts"},
        {"from_span": "6a", "to_span": "r0", "relation": "adopts"},
        {"from_span": "r0", "to_span": "4a", "relation": "adopts"},
        {"from_span": "missing", "to_span": "r0", "relation": "adopts"},
    ]
    assert len(graph.bind_graph({"terminal_span": "r0", "edges": edges}, sources)["edges"]) == 2
    review = {"role": "relays", "action_span": "6a", "effect_span": "r0", "why": "Exact handoff"}
    assert graph.bind_review(review, sources, 6)["role"] == "relays"
    assert not graph.bind_review(review, sources, 4)
    print(f"Offline validation passed on {len(rows)} public trajectories")


def run(old, graph, protocol, rows, seed, unknown):
    old.install()
    old.transport.MAX_CALLS = protocol["batch"]["calls"]
    old.transport.MAX_TOKENS = protocol["batch"]["tokens"]
    gate = old.StreamGate(OUT)
    gate.unknown.update(unknown)
    trials = make_trials(old, seed)
    spend = {arm: {"tokens": 0} for arm in ARMS}
    predictions = {arm: [] for arm in ARMS}

    def case(arm, index, row):
        folder = OUT / "arms" / arm / f"{index:02d}"
        wrapped = old.CaseGate(gate, spend[arm], protocol["per_arm"]["tokens"])
        dispatch = graph.GraphGate(wrapped) if arm == NEW else wrapped
        result = old.runtime.run_case(folder, dispatch, dict(row, source_path=ARCHIVE / row["source_path"]),
                                      seed, judge="always", trial=trials[arm])
        valid = not wrapped.failed and bool(result.get("comparison_decision"))
        if not valid:
            result["decision"] = None
        result.update(response_slots=dict(wrapped.stages), charges=wrapped.receipts, valid=valid)
        if arm == NEW:
            result["local_graph"] = dispatch.receipt()
        old.save(folder / "PREDICTION.json", result)
        return result

    with ThreadPoolExecutor(max_workers=len(ARMS)) as workers:
        for index, row in enumerate(rows):
            pending = {arm: workers.submit(case, arm, index, row) for arm in ARMS}
            for arm, future in pending.items():
                predictions[arm].append(future.result())
            states = {arm: trial.export() for arm, trial in trials.items()}
            old.save(OUT / "PROGRESS.json", {
                "completed": index + 1, "n": len(rows), "physical_calls": gate.calls,
                "known_tokens": gate.tokens, "reserved_tokens": gate.reserved, "stopped": gate.stop,
                "valid": {arm: sum(item["valid"] for item in items) for arm, items in predictions.items()},
            })
            old.save(OUT / "LINEAGE_PROGRESS.json", states)
            print(f"FRESH {index + 1}/{len(rows)} physical={gate.calls} tokens={gate.tokens} reserved={gate.reserved}",
                  flush=True)
    predictions["champion"] = [{"case": row["case"], "decision": row["incumbent"], "valid": True} for row in rows]
    old.save(OUT / "PREDICTIONS.json", predictions)
    old.save(OUT / "LINEAGE.json", states)
    old.save(OUT / "FROZEN.json", {name: sha(OUT / name) for name in ("PROTOCOL.json", "PREDICTIONS.json", "LINEAGE.json")})
    report = old.score(OUT)
    reviews = [row["local_graph"] for row in predictions[NEW]]
    graph_stats = {
        "drafts_with_edges": sum(bool(item["draft"].get("edges")) for item in reviews),
        "bound_roles": dict(Counter(item["review"]["role"] for item in reviews if item["review"])),
        "excluded_alternative": sum(item["excluded_alternative"] for item in reviews),
    }
    old.save(OUT / "GRAPH_SUMMARY.json", graph_stats)
    print(json.dumps({"arms": {arm: item["metrics"]["joint"] for arm, item in report["arms"].items()},
                      "graph": graph_stats, "ledger": report["ledger"]}, ensure_ascii=False), flush=True)


def execute(old, graph, protocol, rows, seed):
    state = read(SESSION)
    if state.get("active_paid_run") is not None or not state.get("no_active_paid_queue"):
        raise RuntimeError("Another evaluation queue is registered")
    old.load_config()
    if (os.environ.get("DEEPSEEK_MODEL", old.MODEL) != old.MODEL or
            os.environ.get("DEEPSEEK_API_BASE", old.ENDPOINT).rstrip("/") != old.ENDPOINT or
            not os.environ.get("DEEPSEEK_API_KEY")):
        raise RuntimeError("Expected the configured official DeepSeek endpoint, model and credential")
    unknown = unknown_hashes()
    with (OUT / "STARTED.json").open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat(),
                   "prior_unresolved_hashes": len(unknown)}, stream)
    old.save(SESSION, dict(state, active_paid_run=OUT.name, no_active_paid_queue=False))
    try:
        run(old, graph, protocol, rows, seed, unknown)
    finally:
        current = read(SESSION)
        if current.get("active_paid_run") == OUT.name:
            old.save(SESSION, dict(current, active_paid_run=None, no_active_paid_queue=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "validate", "execute"))
    args = parser.parse_args()
    if args.stage == "prepare" and not IS_STAGED:
        prepare()
    elif IS_STAGED and args.stage in {"validate", "execute"}:
        import run_framework_live_ablation as old
        import who77_graph_adapter as graph
        protocol, rows, seed = cohort()
        validate(old, graph, rows, seed)
        if args.stage == "execute":
            execute(old, graph, protocol, rows, seed)
    else:
        parser.error("Prepare from the workspace, then run validate or execute from the staged copy")
