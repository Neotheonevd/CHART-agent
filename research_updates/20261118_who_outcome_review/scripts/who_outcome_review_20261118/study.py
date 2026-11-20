"""Freeze the routing rule and all 184 plans, then execute one exact final request per path."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKTREE = PROJECT / "worktrees/followup_20261111/v28_upgrade"
ARCHIVE = Path(os.environ.get("CERI_ARCHIVE_ROOT", PROJECT.parent / "ceri-research")).resolve()
sys.path.insert(0, str(WORKTREE / "draft_rsi"))
import outcome_review as rule
sys.path.insert(0, str(ARCHIVE / "src/who_direct_choice_20261117"))
import direct_adapter as native

FACTS = ARCHIVE / "runs/who_direct_choice184_20261117_01"
SEPARATE = ARCHIVE / "runs/who_state_flow_full184_20261117_02"
ROUTER = ARCHIVE / "runs/who_evidence_routing184_20261118_01"
DEFAULT = PROJECT / "runs/who_outcome_review184_20261118_01"
STAGES = ("before", "judge", "after")
CONTROLS = {"facts": (FACTS, "route_parent"), "direct": (FACTS, "route_direct"),
            "separate": (SEPARATE, "no_local_competition")}
load, save, sha = native.load, native.save, native.sha


def code_pins():
    paths = [*HERE.glob("*.py"), Path(rule.__file__), WORKTREE / "tests/test_outcome_review.py"]
    return {p.relative_to(PROJECT).as_posix(): sha(p) for p in paths}


def archive_pins():
    pins = {}
    for folder in (FACTS, SEPARATE):
        for name in ("COHORT.json", "SEED_MANIFEST.json", "OFFLINE_AUDIT.json", "PROTOCOL.json",
                     "PROTOCOL_FROZEN.json", "FROZEN.json"):
            path = folder / name
            pins[path.relative_to(ARCHIVE).as_posix()] = sha(path)
        assert sha(folder / "PROTOCOL.json") == load(folder / "PROTOCOL_FROZEN.json")["sha256"]
        for name, pin in load(folder / "FROZEN.json").items():
            assert sha(folder / name) == pin, name
        for name, pin in load(folder / "PROTOCOL.json")["code"].items():
            assert sha(ARCHIVE / name) == pin, name
    for name in ("PUBLIC_COHORT.json", "SCORES.json"):
        path = ROUTER / name
        pins[path.relative_to(ARCHIVE).as_posix()] = sha(path)
    return pins


def prepare(out):
    assert out.is_relative_to(PROJECT / "runs")
    pins = archive_pins()
    split = {r["case"]: r for r in load(ROUTER / "PUBLIC_COHORT.json")}
    cohort = load(FACTS / "COHORT.json")
    assert len(cohort) == len(split) == 184 and len(set(r["case"] for r in cohort)) == 184
    rows = []
    for row in cohort:
        cid = row["case"]
        public = {k: row[k] for k in ("case", "public_sha256", "seed_sha256", "invalid_frozen_seed")}
        assert all(split[cid][k] == v for k, v in public.items())
        rows.append({**public, "phase": split[cid]["phase"]})
    out.mkdir(parents=True, exist_ok=False)
    save(out / "PUBLIC_COHORT.json", rows)
    protocol = dict(
        n=184, code=code_pins(), sources=pins, cohort_sha256=sha(out / "PUBLIC_COHORT.json"),
        arms=list(rule.ARMS), main="terminal_routed vs facts_only on all184; report both removals.",
        secondary="Prior 48/136 split, source groups and paired comparison to previously sealed 73/184 router. No tuning on either subset.",
        model="deepseek-flash", post_seed=dict(max_calls=3, max_tokens=200000, max_output=2048, temperature=0, thinking="disabled"),
        design="Same compact proposer and two directed reads. Select a final review from the verified Reader response BEFORE seeing any final answer. Freeze all case plans before executing any arm.",
        terminal="Positive changed_input or own_decision anchored to the alternative and to a directed witness. The consumer quote occurs in a same-step terminal window, or a specific identifier or four-token phrase in that quote recurs later in a terminal window. Recurrent anchors must be confined to the observed path and terminal steps. Text recurrence is a proxy, not a counterfactual.",
        heads="facts uses the original two-proposition adjudication. direct uses the frozen source-bound direct comparison. separate uses the original no-local-competition prompt, packet and switch checks.",
        removals="without_terminal requires only the positive Reader edge to route to direct. without_local_review replaces direct by separate on exactly the terminal-triggered cases. separate_only removes final contrast everywhere; prior proposer/Reader still investigate an alternative.",
        controls="Replay the three fixed-head results and their per-case request accounting exactly. All arms enter the authentic native source/agent commit. Missing request aborts, completed invalid response stays a miss.",
        outcome="Official Who and When text parser; Joint requires both. Known public development data and shared historical responses. No new API, new random sample, or estimate of historical billing.",
        new_calls=0, actual_cost_cny=None,
    )
    save(out / "PROTOCOL.json", protocol)
    save(out / "PROTOCOL_FROZEN.json", {"sha256": sha(out / "PROTOCOL.json")})
    print(json.dumps(dict(prepared=True, n=184, arms=len(rule.ARMS))))


def verify(out):
    p = load(out / "PROTOCOL.json")
    assert sha(out / "PROTOCOL.json") == load(out / "PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"] == code_pins() and p["sources"] == archive_pins()
    assert p["cohort_sha256"] == sha(out / "PUBLIC_COHORT.json")
    return load(out / "PUBLIC_COHORT.json")


class InvalidWire(Exception):
    """A previously completed request returned non-JSON."""


class PlanReady(Exception):
    """Stop before producing or opening the final answer for any case."""


class Archive:
    def __init__(self):
        self.provider = native.build().HTTPDiagnosisProvider(native.HTTPConfig(max_output_tokens=2048))
        self.slots = {}
        for folder in (FACTS, SEPARATE):
            audit = load(folder / "OFFLINE_AUDIT.json")
            assert audit["passed"] and audit["n"] == 184
            assert not audit.get("unknown", 0) and not audit.get("unknown_requests", 0)
            assert audit["protocol_sha256"] == sha(folder / "PROTOCOL.json")
            assert audit.get("predictions_sha256", audit.get("prediction_sha256")) == sha(folder / "PREDICTIONS.json")
            slots = {}
            for key, record in audit["requests"].items():
                case, arm, stage = key.replace("\\", "/").split("/")[-3:]
                slots[case, arm, stage] = record
            self.slots[folder] = slots
        self.seeds = load(FACTS / "SEED_MANIFEST.json")
        self.origins = {}

    def seed(self, row):
        cid = row["case"]
        folder = FACTS / "cases" / cid
        assert sha(folder / "PUBLIC.json") == row["public_sha256"] and sha(folder / "SEED.json") == row["seed_sha256"]
        public, seed = load(folder / "PUBLIC.json"), load(folder / "SEED.json")
        native.reject_gold(public)
        native.reject_gold(seed)
        entry = self.seeds[cid]
        journal = Path(entry["journal"])
        assert journal.resolve().is_relative_to(ARCHIVE / "runs") and sha(journal) == entry["journal_sha256"]
        ledger = load(journal)
        receipt, = ledger["receipts"]
        assert ledger["calls"] == 1 and not ledger["unknown_reserved_tokens"]
        assert receipt["status"] == "COMPLETE" and not receipt.get("budget_overrun")
        wirefile = journal.parent / receipt["wire_response_file"]
        assert sha(wirefile) == entry["wire_sha256"] == receipt["response_sha256"]
        assert sha(journal.parent / "REQUEST.json") == entry.get("origin_request_sha256", entry["request_sha256"])
        wire = load(wirefile)
        assert wire["model"] == "deepseek-flash"
        content = wire["choices"][0]["message"]["content"]
        if row["invalid_frozen_seed"]:
            assert entry["completed_invalid"] and receipt["output_valid"] is False and seed == {}
            try:
                json.loads(content)
            except json.JSONDecodeError:
                pass
            else:
                raise ValueError("Frozen invalid seed unexpectedly parses")
        else:
            assert json.loads(content) == seed and native.digest(seed) == receipt["parsed_response_hash"]
            assert receipt["request_hash"] == entry["request_hash"]
        assert wire["usage"] == receipt["usage"] and receipt["usage"]["total_tokens"] == entry["logical_tokens"]
        return public, seed, dict(request=receipt["request_hash"], response=receipt["response_sha256"], tokens=entry["logical_tokens"])

    def reply(self, cid, stage, head, request):
        folder, arm = CONTROLS[head]
        rec = self.slots[folder][cid, arm, stage]
        stored = folder / "cases" / cid / arm / stage
        assert request == load(stored / "REQUEST.json"), (cid, head, stage)
        body, reserve = self.provider.prepare(request)
        key = native.digest(body)
        assert key == rec["request_hash"] and body["max_tokens"] == 2048
        assert body["thinking"] == {"type": "disabled"} and body["temperature"] == 0 and body["model"] == "deepseek-flash"
        origin = Path(rec["origin"]).resolve()
        assert origin.is_relative_to(ARCHIVE / "runs") and not (origin / "CACHE.json").exists()
        if origin not in self.origins:
            original, original_reserve = self.provider.prepare(load(origin / "REQUEST.json"))
            ledger = load(origin / "api.json")
            receipt, = ledger["receipts"]
            assert ledger["calls"] == 1 and not ledger["unknown_reserved_tokens"]
            assert receipt["status"] == "COMPLETE" and not receipt.get("budget_overrun")
            assert native.digest(original) == receipt["request_hash"] and original_reserve == receipt["reserved_tokens"]
            path = origin / receipt["wire_response_file"]
            assert sha(path) == receipt["response_sha256"]
            wire = load(path)
            assert wire["model"] == "deepseek-flash" and wire["usage"] == receipt["usage"]
            assert wire["id"] == receipt["response_id"] and wire["usage"]["total_tokens"] == ledger["used_tokens"]
            try:
                raw = json.loads(wire["choices"][0]["message"]["content"])
            except json.JSONDecodeError:
                assert receipt.get("output_valid") is False and not (origin / "RESULT.json").exists()
                raw = None
            else:
                assert isinstance(raw, dict) and native.digest(raw) == receipt["parsed_response_hash"]
                assert raw == load(origin / "RESULT.json")
            self.origins[origin] = (raw, receipt, wire["usage"]["total_tokens"])
        raw, receipt, tokens = self.origins[origin]
        assert key == receipt["request_hash"] and tokens == rec["tokens"] and tokens <= reserve == receipt["reserved_tokens"]
        if raw is None:
            assert not (stored / "RESULT.json").exists()
        else:
            assert raw == load(stored / "RESULT.json")
        return deepcopy(raw), dict(stage=stage, request=key, response=receipt["response_sha256"], tokens=tokens, reserve=reserve)


class RecordedGate:
    def __init__(self, archive, cid, planning):
        self.archive, self.cid, self.planning = archive, cid, planning
        self.charges = []
        self.head = None

    def generate(self, folder, request, output=2048):
        stage = folder.name
        assert len(self.charges) < 3 and stage == STAGES[len(self.charges)] and output == 2048
        if stage == "after":
            assert not self.planning and self.head in CONTROLS
        _, reserve = self.archive.provider.prepare(request)
        assert sum(c["tokens"] for c in self.charges) + reserve <= 200000
        raw, charge = self.archive.reply(self.cid, stage, self.head if stage == "after" else "facts", request)
        self.charges.append(charge)
        if raw is None:
            raise InvalidWire()
        return raw


class RoutedCase(native.flow.StateFlowCase):
    def review(self, folder, packet, receipt):
        evidence = rule.route_evidence(self.comparison, receipt, self.sources, self.terminal)
        self.plan = dict(evidence=evidence, heads={arm: rule.review_head(arm, evidence) for arm in rule.ARMS})
        if self.inner.planning:
            raise PlanReady()
        assert self.plan == self.frozen_plan
        head = self.plan["heads"][self.arm]
        self.inner.head = head
        if head == "direct":
            raw = self.ask(folder / "after", native.DIRECT_PROMPT, packet)
            self.paths, self.status = native.decide_direct(raw, packet, receipt, self.sources, self.incumbent)
        elif head == "facts":
            super().review(folder, packet, receipt)
        else:
            assert head == "separate" and "hypothesis" in packet
            self.contrast = False
            super().review(folder, {k: v for k, v in packet.items() if k != "hypothesis"}, receipt)


def solve(archive, scratch, row, public, seed, arm=None, frozen=None):
    gate = RecordedGate(archive, row["case"], arm is None)
    decision = plan = None
    if row["invalid_frozen_seed"]:
        status = "frozen_invalid_seed"
    else:
        bound, history, packet, cards = native.bootstrap(row["case"], public, seed)
        solver = RoutedCase(gate, bound, history, True)
        solver.arm, solver.frozen_plan, solver.plan = arm, frozen, None
        try:
            solver.solve(scratch, native.FixedTrial(), packet, cards)
            decision = solver.commit()
            status = solver.status
        except PlanReady:
            assert arm is None and len(gate.charges) == 2
            status = "ready"
        except InvalidWire:
            status = "completed_invalid"
        plan = solver.plan
    d = {"agent": decision["agent"], "step": decision["step"]} if decision else None
    return dict(status=status, decision=d, plan=plan, head=gate.head, charges=gate.charges)


def experiment(out, planning):
    rows = verify(out)
    name = "PLANS" if planning else "PREDICTIONS"
    archive = Archive()
    prior = {}
    if not planning:
        plan_seal = load(out / "PLANS_FROZEN.json")
        assert plan_seal["sha256"] == sha(out / "PLANS.json") and plan_seal["protocol"] == sha(out / "PROTOCOL.json")
        prior = {r["case"]: r for r in load(out / "PLANS.json")}
        assert len(prior) == len(rows)
    with (out / (name + "_STARTED.json")).open("x", encoding="utf-8") as f:
        json.dump({"protocol": sha(out / "PROTOCOL.json"), "pid": os.getpid()}, f)
    results = []
    with ExitStack() as safety, tempfile.TemporaryDirectory(dir=out) as temp:
        for method in ("connect", "connect_ex"):
            safety.enter_context(patch.object(socket.socket, method, side_effect=AssertionError("Offline study")))
        for row in rows:
            cid = row["case"]
            public, seed, seed_charge = archive.seed(row)
            item = dict(case=cid, phase=row["phase"], seed=seed_charge)
            if planning:
                path = solve(archive, Path(temp) / cid, row, public, seed)
                assert path["head"] is None and all(c["stage"] != "after" for c in path["charges"])
                item.update(plan=path["plan"], prefix=path["charges"], status=path["status"])
            else:
                pre = prior[cid]
                assert pre["seed"] == seed_charge
                item["arms"] = {}
                for arm in rule.ARMS:
                    path = solve(archive, Path(temp) / cid / arm, row, public, seed, arm, pre["plan"])
                    assert path.pop("plan") == pre["plan"]
                    assert path["charges"][:len(pre["prefix"])] == pre["prefix"]
                    if pre["plan"]:
                        assert path["head"] == pre["plan"]["heads"][arm] and len(path["charges"]) == 3
                    else:
                        assert path["status"] == pre["status"] and path["charges"] == pre["prefix"]
                    item["arms"][arm] = path
            results.append(item)
            if len(results) % 48 == 0:
                print(json.dumps(dict(phase=name, processed=len(results))), flush=True)
    save(out / (name + ".json"), results)
    save(out / (name + "_FROZEN.json"), dict(sha256=sha(out / (name + ".json")),
         protocol=sha(out / "PROTOCOL.json"), unique_physical_sources=len(archive.origins),
         plans=None if planning else sha(out / "PLANS.json"), n=len(rows), new_calls=0))
    print(json.dumps(dict(sealed=name, n=len(rows), physical_sources=len(archive.origins))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare", "plan", "run"))
    ap.add_argument("--out", type=Path, default=DEFAULT)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.phase == "prepare":
        prepare(args.out)
    else:
        experiment(args.out, args.phase == "plan")
