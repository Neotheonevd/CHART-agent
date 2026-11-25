"""Compare additive Reader skills on the frozen Who&When trajectory stream."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import run_framework_live_ablation as old
import run_who77_graph_snapshot as frozen
from v28_rsi.core import digest
import who_state_flow as flow


NAME = "who184_additive_handoff_skills_20261113"
SOURCE = "who184_state_flow_handoff_20261113"
ARMS = {
    "full": "preserve verified facts; update the supplemental lookup on later blind pairs",
    "component_off": "preserve verified facts; shadow the same updates but use the fixed supplemental lookup",
}
INTERVENTION = (
    "Use the frozen public proposals and v28 start of the prior full184 run. "
    "Both arms keep the two primary lookups and receive one additional lookup slot. "
    "Reuse the same completed primary receipts in both arms. A blind Reader judges supplemental groups in one new slot. "
    "Only a supported handoff can replace an already verified reading; no new evidence cannot erase it. "
    "The final Judger is the frozen state-flow comparative Judger and only runs for a new verified handoff. "
    "Keep each original full-arm prediction if no qualifying new handoff is found or the new judgment declines to switch. "
    "Compare adaptive supplemental lookups with the same fixed lookup and budget. "
    "Each draft is validated on four later cases with the same decision context. "
    "Two verified gains, no regression or same-state contradiction are required. "
    "This is a same-budget marginal comparison conditional on frozen proposals, primary evidence and predictions. "
    "New calls have a separate shared cap. Report inherited costs and open labels only after freezing new predictions."
)
LOOKUPS = (
    ("direct", "incumbent", "full"),
    ("backward", "candidate", "local"),
    ("forward", "handoff", "full"),
    ("direct", "pivot", "full"),
    ("backward", "consumer", "full"),
    ("forward", "candidate", "local"),
)
ASSAY = flow.ASSAY + """
Each group includes the primary evidence and at most one added source. For each
group return a receipt only if the added source changes or resolves what we know
about the handoff, ownership
of the actual choice, or whether the incumbent's input remained binding.
Cite that added source by its exact r2 ID in the producer, consumer, boundary
or handoff fields. If the extra source does not help, return null for that group
even if base can be verified. Never infer replacement from a new local error.
"""


def action(key):
    return dict(zip(("op", "anchor", "scope"), key, strict=True))


def proof_rank(receipt):
    if not receipt:
        return 0
    return 2 if receipt.get("handoff") else 1


def same_state_conflict(a, b):
    if not a or not b:
        return False
    anchor_a = (a["producer_step"], a["consumer_step"])
    anchor_b = (b["producer_step"], b["consumer_step"])
    if anchor_a != anchor_b:
        return False
    h1, h2 = (r.get("handoff", {}).get("status") for r in (a, b))
    return a["direction"] != b["direction"] or bool(h1 and h2 and (h1 == "preserved") != (h2 == "preserved"))


def add_verified(base, extra):
    if same_state_conflict(base, extra) or proof_rank(extra) <= proof_rank(base):
        return base
    return extra


class SupplementalTrial:
    def __init__(self, evolving):
        self.evolving = evolving
        self.active = {}
        self.pending = {}
        self.drafts = []
        self.execution = []

    def observe(self, context, index, options, base, fixed_or_active, shadow):
        parent = add_verified(base, fixed_or_active)
        if shadow is not None:
            candidate, status = shadow
            child = add_verified(base, candidate)
            conflict = same_state_conflict(fixed_or_active, candidate)
            draft = self.pending[context]
            draft["pairs"].append({
                "index": index, "parent": parent, "child": child, "conflict": conflict,
                "win": proof_rank(child) > proof_rank(parent) and not conflict,
                "loss": proof_rank(child) < proof_rank(parent) and not conflict,
                "invalid": status == "invalid",
            })
            if len(draft["pairs"]) == 4:
                pairs = draft["pairs"]
                wins = sum(p["win"] for p in pairs)
                losses = sum(p["loss"] for p in pairs)
                passes = wins >= 2 and losses == 0 and not any(p["conflict"] or p["invalid"] for p in pairs)
                draft.update(wins=wins, losses=losses, validation="passed" if passes else "rejected")
                if passes and self.evolving:
                    self.active[context] = draft["action"]
                    draft.update(activated=True, activated_at=index)
                del self.pending[context]
        if proof_rank(parent) < 2 and context not in self.pending:
            past = [d for d in self.drafts if d["context"] == context]
            seen = {tuple(d["action"]) for d in past} | {self.active.get(context, LOOKUPS[0])}
            child = next((key for key in options if key not in seen), None)
            if child:
                draft = {"context": context, "proposed_at": index, "action": child,
                         "parent": self.active.get(context, LOOKUPS[0]),
                         "inherits": digest(past[-1]) if past else None,
                         "validation": "pending", "activated": False, "pairs": []}
                self.pending[context] = draft
                self.drafts.append(draft)

    def export(self):
        return {"drafts": self.drafts, "execution": self.execution,
                "active_policy": dict(self.active), "updates_activated": sum(d["activated"] for d in self.drafts)}


def prepare():
    frozen.OUT = frozen.LIVE / "studies" / NAME
    source = frozen.OUT.parent / SOURCE
    pins = frozen.read(source / "FROZEN.json")
    frozen.verify(source, pins)
    frozen.prepare(ARMS, INTERVENTION)
    protocol = frozen.read(frozen.OUT / "PROTOCOL.json")
    prior = frozen.read(source / "PREDICTIONS.json")
    eligible = {}
    for i, row in enumerate(prior["full"]):
        receipt = (row["state_flow"]["independent_checks"].get("deployed") or {}).get("receipt") or {}
        if row["state_flow"]["status"] == "committed" or receipt.get("handoff"):
            continue
        path = source / "arms" / "full" / f"{i:03d}" / "judge" / "TERMINAL_REQUEST.json"
        if row.get("before") and path.is_file():
            filename = path.relative_to(source).as_posix()
            eligible[str(i)] = filename
            pins[filename] = frozen.sha(path)
    protocol["source"] = {"study": SOURCE, "pins": pins, "eligible": eligible}
    protocol["extra_read_slots"] = 1
    protocol["source"]["common_historical_cost"] = frozen.read(source / "GLOBAL_LEDGER.json")
    old.save(frozen.OUT / "PROTOCOL.json", protocol)


def validate():
    protocol, rows, seed = frozen.cohort()
    source = frozen.OUT.parent / protocol["source"]["study"]
    frozen.verify(source, protocol["source"]["pins"])
    expected = {"calls": old.SLOT_CAP * len(rows), "tokens": old.arm_cap(len(rows))}
    assert protocol["arms"] == ARMS and protocol["per_arm"] == expected
    assert protocol["batch"] == {key: len(ARMS) * value for key, value in expected.items()}
    assert protocol["extra_read_slots"] == 1
    print(f"Verified full cohort, budget, and {len(protocol['source']['eligible'])} frozen proposals", flush=True)
    return protocol, rows, seed


def group(reads):
    return {r["handle"]: {k: r[k] for k in ("step", "speaker", "text")}
            for r in reads if r["status"] == "read"}


def uses_supplement(receipt):
    if not receipt:
        return False
    return "r2" in receipt["directed"] or any(
        value == "r2" for key, value in receipt.get("handoff", {}).items() if key.endswith("_span"))


def run(_old, _flow, protocol, rows, _seed, unknown):
    out = frozen.OUT
    source = out.parent / SOURCE
    previous = frozen.read(source / "PREDICTIONS.json")
    old.install()
    old.transport.MAX_CALLS = protocol["batch"]["calls"]
    old.transport.MAX_TOKENS = protocol["batch"]["tokens"]
    stream = old.StreamGate(out)
    stream.unknown.update(unknown)
    trials = {arm: SupplementalTrial(arm == "full") for arm in ARMS}
    spend = {arm: {"tokens": 0} for arm in ARMS}
    predictions = {arm: [] for arm in ARMS}

    def case(arm, index, row):
        trial = trials[arm]
        prior = previous["full"][index]
        outcome = {"case": row["case"], "decision": prior["decision"], "valid": prior["valid"]}
        name = protocol["source"]["eligible"].get(str(index))
        if not name:
            return dict(outcome, status="no_frozen_proposal")
        folder = out / "arms" / arm / f"{index:03d}"
        budget = old.CaseGate(stream, spend[arm], protocol["per_arm"]["tokens"])
        request = frozen.read(source / name)
        packet = json.loads(request["messages"][1]["content"])
        fact, pair = packet["disputed_state"], packet["candidate_steps"]
        history = old.who_public(frozen.ARCHIVE / row["source_path"])["history"]
        earlier = prior["reads"]
        before = prior["before"]
        context = fact["kind"] + ("/decision" if fact["consumer_step"] == pair["alternative"] else "/handoff")
        fixed = LOOKUPS[0]
        active = trial.active.get(context, fixed)
        pending = trial.pending.get(context)
        routes = [active] + ([pending["action"]] if pending else [])
        groups = []
        for key in routes:
            read = flow.choose_read(history, action(key), fact, pair, earlier)
            groups.append(group([*earlier, read]))
        labels = {i: chr(ord("a") + j)
                  for j, i in enumerate(sorted(range(len(groups)), key=lambda i: digest(groups[i])))}
        common = packet["common_sources"]
        task = {key: packet[key] for key in ("task", "reference_task_answer", "incumbent")}
        case = flow.StateFlowCase(budget, row, history, True)
        case.comparison = pair
        case.policy_hash = digest(trial.active)
        try:
            reply = case.ask(folder / "judge", ASSAY, {
                **task, "disputed_state": fact, "candidate_steps": pair, "common_sources": common,
                "read_groups": {labels[i]: groups[i] for i in range(len(groups))},
            })
            reviewed = []
            for i, group_windows in enumerate(groups):
                key = labels[i]
                receipt, status = (flow.verify_receipt(reply[key], pair, common, group_windows)
                                   if key in reply else (None, "invalid"))
                if status == "verified" and not uses_supplement(receipt):
                    receipt, status = None, "unresolved"
                reviewed.append((receipt, status))
            primary = prior["state_flow"]["independent_checks"]["deployed"]
            base_receipt, base_status = primary["receipt"], primary["status"]
            active_receipt, active_status = reviewed[0]
            receipt = add_verified(base_receipt, active_receipt)
            case.group_checks = {"base": primary, "deployed": reviewed[0],
                                 "shadow": reviewed[1] if pending else None, "selected": receipt}
            case.sources = {**common, **groups[0]}
            if receipt and receipt is active_receipt and receipt["direction"] == "alternative" and receipt.get("handoff"):
                case.review(folder, {
                    **task, "candidate_steps": pair, "reader_receipt": receipt,
                    "source_windows": case.sources, "hypothesis": fact["hypothesis"],
                }, receipt)
                decision = case.commit()
                if case.status == "committed":
                    outcome["decision"] = decision
            else:
                case.status = "no_new_decisive_handoff"
            options = LOOKUPS[1:] if context.endswith("/decision") else (LOOKUPS[2], LOOKUPS[4], LOOKUPS[3], LOOKUPS[1], LOOKUPS[5])
            trial.observe(context, index, options, base_receipt, active_receipt,
                          reviewed[1] if pending else None)
            trial.execution.append({
                "index": index, "context": context, "route": active,
                "independent_separation": bool(receipt), "draft_action_tested": bool(pending),
                "planner_reordered": False, "updated_action_executed": active != fixed,
                "additional_evidence_used": receipt is not None and receipt is active_receipt,
                "base_status": base_status, "extra_status": active_status,
            })
        except (RuntimeError, ValueError, OSError) as exc:
            outcome.update(valid=False, error=f"{type(exc).__name__}: {exc}"[:300])
            case.status = "failed"
        outcome.update(before=before, status=case.status, state_flow=case.receipt(),
                       charges=budget.receipts, response_slots=dict(budget.stages),
                       dispatch={"attempted_reads": 1})
        old.save(folder / "PREDICTION.json", outcome)
        return outcome

    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        for i, row in enumerate(rows):
            tasks = {arm: pool.submit(case, arm, i, row) for arm in ARMS}
            for arm, task in tasks.items():
                predictions[arm].append(task.result())
            progress = {"completed": i + 1, "n": len(rows), "physical_calls": stream.calls,
                        "known_tokens": stream.tokens, "reserved_tokens": stream.reserved,
                        "updates": {arm: trial.export()["updates_activated"] for arm, trial in trials.items()}}
            old.save(out / "PROGRESS.json", progress)
            print(f"{i+1}/{len(rows)} calls={stream.calls} updates={progress['updates']}", flush=True)
    predictions.update(previous_handoff=previous["full"], champion=previous["champion"])
    old.save(out / "PREDICTIONS.json", predictions)
    old.save(out / "LINEAGE.json", {arm: trial.export() for arm, trial in trials.items()})
    old.save(out / "FROZEN.json", {name: frozen.sha(out / name)
                                 for name in ("PROTOCOL.json", "PREDICTIONS.json", "LINEAGE.json")})
    result = old.score(out)
    result["common_historical_cost"] = protocol["source"]["common_historical_cost"]
    old.save(out / "RESULTS.json", result)
    print(json.dumps({k: v["metrics"]["joint"] for k, v in result["arms"].items()}), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "validate", "execute"))
    args = parser.parse_args()
    if args.stage == "prepare" and not frozen.IS_STAGED:
        prepare()
    elif args.stage in ("validate", "execute") and frozen.IS_STAGED:
        protocol, rows, seed = validate()
        if args.stage == "execute":
            frozen.run = run
            frozen.execute(old, flow, protocol, rows, seed)
    else:
        parser.error("Prepare in the workspace, then validate or execute the staged copy")
