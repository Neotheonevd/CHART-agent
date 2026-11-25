"""Nested ablation of local evidence graphs, Reader experience, and planning experience."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import run_framework_live_ablation as old
import run_who77_graph_snapshot as frozen
from run_who_additive_handoff import group
from v28_rsi.core import digest
import who_state_flow as flow


NAME = "who184_nested_graph_experience_20261113"
SOURCE = "who184_state_flow_handoff_20261113"
ARMS = {
    "full": "A+B+C: local evidence graph, learned Reader routes, learned planning priorities",
    "graph_reader": "A+B: same graph and learned Reader routes, fixed planning priorities",
    "graph": "A: same graph and fixed Reader and planning priorities",
}
INTERVENTION = (
    "Shared frozen 79-point public proposals, deployed receipts and predictions. "
    "Investigate unresolved handoffs, in the original cohort order. "
    "All arms receive two supplemental read slots, one blind Reader model slot and at most one final Judger slot. "
    "Both routes are checked independently; only the first route is eligible for the current decision. "
    "The second is a prospective probe, available for future experience only. "
    "A uses the fixed default route. B ranks the same two routes by observed source-verified coverage "
    "in earlier cases of the same gap type, requiring at least three observations per route and two gains. "
    "C adds context-specific planning: prioritize resolution of responsibility over mere new state coverage "
    "when the matching terminal/nonterminal handoff context has enough observations. "
    "For decision changes preserve the earlier evidence graph and require a new quote-bound, material handoff "
    "plus independent final adjudication. No labels are available during dispatch or updates."
)
READER = flow.ASSAY + """
Each group contains the same prior reads and one new window r2, if available.
Use r2 only when it resolves a missing edge on the actual decision path.
Give null if it contributes no new material evidence. If r2 resolves the
handoff, its exact citation must appear in the handoff or the underlying
producer/consumer edge. Focus on whether the prior action still constrained
the actual choice. New downstream prose or mere relay is insufficient.
"""


def evidence_graph(pair, base, added):
    """Keep distinct cited producer-to-consumer edges, including inherited edges."""
    edges = []
    for source, receipt in (("prior", base), ("supplement", added)):
        if receipt is None:
            continue
        edge = {
            "source": source, "from_step": receipt["producer_step"], "to_step": receipt["consumer_step"],
            "state": receipt["state"], "relation": receipt["relation"], "direction": receipt["direction"],
            "producer": receipt["producer"], "consumer": receipt["consumer"],
            "producer_quote": receipt["producer_quote"], "consumer_quote": receipt["consumer_quote"],
        }
        if receipt.get("handoff"):
            edge["handoff"] = receipt["handoff"]
        edges.append(edge)
    return {"candidate_steps": pair, "edges": edges}


def choose_window(history, fact, pair, reads, route):
    occupied = {read["step"] for read in reads if read.get("status") == "read"}
    incumbent, alternative = pair["incumbent"], pair["alternative"]
    target = fact["consumer_step"]
    focus = fact["search_term"]
    if route == "upstream":
        # A focused original excerpt of the actual incumbent is often longer or
        # centered differently from the default head/tail excerpt.
        candidates = [incumbent, incumbent - 1, min(incumbent, alternative) - 1]
    else:
        earlier, later = sorted((incumbent, alternative))
        keys = flow.terms(focus) - flow.BOUNDARY_WORDS
        search = [i for i in range(earlier + 1, min(len(history), max(target, later) + 4))
                  if i not in occupied and i != incumbent]
        search.sort(key=lambda i: (
            len(keys & flow.terms(history[i]["content"])), -abs(i - target)), reverse=True)
        candidates = [target, *search, alternative - 1]
    for step in dict.fromkeys(candidates):
        if 0 <= step < len(history) and step not in occupied and history[step]["content"].strip():
            return dict(flow.trace_window(history, step, focus), status="read", handle="r2")
    return {"status": "no_source"}


def with_extra(reads, window):
    return group([*reads, window])


def check_extra(raw, pair, common, windows, base):
    receipt, status = flow.verify_receipt(raw, pair, common, windows)
    if not receipt or "r2" not in windows:
        return None, status
    ids = set(receipt["directed"]) | {value for key, value in receipt.get("handoff", {}).items()
                                     if key.endswith("_span")}
    if "r2" not in ids:
        return None, "unresolved"
    if base and (receipt["producer_step"], receipt["consumer_step"]) == (
            base["producer_step"], base["consumer_step"]):
        if base["direction"] != receipt["direction"]:
            return None, "conflict"
        if not receipt.get("handoff"):
            return None, "unresolved"
    if base and base.get("handoff", {}).get("status") == "preserved":
        return None, "conflict"
    return receipt, status


def displaces(receipt):
    return bool(receipt and receipt["direction"] == "alternative"
                and receipt.get("handoff", {}).get("status") in flow.DISPLACES)


class Experience:
    def __init__(self, arm):
        self.arm = arm
        self.counts = defaultdict(lambda: [0, 0, 0])
        self.execution = []
        self.updates = []

    def preference(self, key, metric):
        a, b = (self.counts[key, route] for route in ("upstream", "handoff"))
        if min(a[0], b[0]) < 3:
            return None
        if b[metric] >= a[metric] + 2 and b[metric] / b[0] > a[metric] / a[0]:
            return "handoff"
        if a[metric] >= b[metric] + 2 and a[metric] / a[0] > b[metric] / b[0]:
            return "upstream"
        return None

    def plan(self, gap, context):
        reader = self.preference(gap, 1) if self.arm != "graph" else None
        planner = self.preference((gap, context), 2) if self.arm == "full" else None
        return planner or reader or "upstream", reader, planner

    def observe(self, index, gap, context, plan, receipts, valid_pair):
        chosen, reader, planner = plan
        previous = self.plan(gap, context)
        if valid_pair:
            for route, receipt in receipts.items():
                for key in (gap, (gap, context)):
                    counts = self.counts[key, route]
                    counts[0] += 1
                    counts[1] += bool(receipt)
                    counts[2] += displaces(receipt)
        successor = self.plan(gap, context)
        if successor != previous:
            self.updates.append({"after_index": index, "gap": gap, "context": context,
                                 "parent": previous, "successor": successor})
        self.execution.append({
            "index": index, "gap": gap, "context": context, "route": chosen,
            "reader_route": reader, "planner_route": planner, "draft_action_tested": valid_pair,
            "independent_separation": bool(receipts[chosen]),
            "planner_reordered": bool(planner and planner != (reader or "upstream")),
            "updated_action_executed": chosen != "upstream",
            "verified_displacement": displaces(receipts[chosen]),
        })

    def export(self):
        return {"updates_activated": len(self.updates), "updates": self.updates, "execution": self.execution,
                "experience": [{"context": key, "route": route, "counts": counts}
                               for (key, route), counts in self.counts.items()]}


def prepare():
    frozen.OUT = frozen.LIVE / "studies" / NAME
    source = frozen.OUT.parent / SOURCE
    pins = frozen.read(source / "FROZEN.json")
    frozen.verify(source, pins)
    frozen.prepare(ARMS, INTERVENTION)
    protocol = frozen.read(frozen.OUT / "PROTOCOL.json")
    previous = frozen.read(source / "PREDICTIONS.json")["full"]
    eligible = {}
    for index, result in enumerate(previous):
        receipt = (result["state_flow"]["independent_checks"].get("deployed") or {}).get("receipt") or {}
        if result["state_flow"]["status"] == "committed" or receipt.get("handoff"):
            continue
        relative = f"arms/full/{index:03d}/judge/TERMINAL_REQUEST.json"
        if (source / relative).is_file() and result.get("before") and result.get("reads"):
            eligible[str(index)] = relative
            pins[relative] = frozen.sha(source / relative)
    pins["GLOBAL_LEDGER.json"] = frozen.sha(source / "GLOBAL_LEDGER.json")
    protocol["source"] = {"study": SOURCE, "pins": pins, "eligible": eligible}
    protocol["per_arm"] = {"calls": 2 * len(eligible), "tokens": old.arm_cap(len(previous))}
    protocol["batch"] = {key: len(ARMS) * value for key, value in protocol["per_arm"].items()}
    old.save(frozen.OUT / "PROTOCOL.json", protocol)


def validate():
    protocol, rows, seed = frozen.cohort()
    source = frozen.OUT.parent / protocol["source"]["study"]
    frozen.verify(source, protocol["source"]["pins"])
    eligible = protocol["source"]["eligible"]
    if (len(rows) != 184 or protocol["arms"] != ARMS or protocol["intervention"] != INTERVENTION
            or protocol["per_arm"]["calls"] != 2 * len(eligible)):
        raise RuntimeError("Frozen protocol differs from executable")
    index = frozen.read(frozen.OUT / "SCORER_SOURCES.json")
    if [row["case"] for row in index] != [row["case"] for row in rows]:
        raise RuntimeError("Scorer order differs")
    print(f"Verified {len(rows)} trajectories and {len(eligible)} eligible handoff gaps", flush=True)
    return protocol, rows, seed


def run(_old, _flow, protocol, rows, _seed, unknown):
    out = frozen.OUT
    source = out.parent / SOURCE
    previous = frozen.read(source / "PREDICTIONS.json")
    old.install()
    old.transport.MAX_CALLS = protocol["batch"]["calls"]
    old.transport.MAX_TOKENS = protocol["batch"]["tokens"]
    stream = old.StreamGate(out)
    stream.unknown.update(unknown)
    trials = {arm: Experience(arm) for arm in ARMS}
    spend = {arm: {"tokens": 0} for arm in ARMS}
    predictions = {arm: [] for arm in ARMS}

    def case(arm, i, row, payload, history):
        initial = previous["full"][i]
        result = {"case": row["case"], "decision": initial["decision"], "valid": initial["valid"]}
        if payload is None:
            return dict(result, status="unchanged_outside_intervention")
        trial = trials[arm]
        folder = out / "arms" / arm / f"{i:03d}"
        budget = old.CaseGate(stream, spend[arm], protocol["per_arm"]["tokens"])
        gate = flow.StateFlowCase(budget, row, history, True)
        fact, pair = payload["disputed_state"], payload["candidate_steps"]
        gate.comparison = pair
        base = initial["state_flow"]["independent_checks"]["deployed"]["receipt"]
        gap = "missing_use" if base is None else "missing_ownership"
        context = "terminal_choice" if fact["consumer_step"] == pair["alternative"] else "later_handoff"
        plan = trial.plan(gap, context)
        gate.policy_hash = digest({"gap": gap, "context": context, "plan": plan})
        selected = plan[0]
        common = payload["common_sources"]
        reads = initial["reads"]
        routes = {name: with_extra(reads, choose_window(history, fact, pair, reads, name))
                  for name in ("upstream", "handoff")}
        labels = {name: chr(ord("a") + n) for n, name in enumerate(sorted(routes, key=lambda k: digest(routes[k])))}
        task = {key: payload[key] for key in ("task", "reference_task_answer", "incumbent")}
        try:
            raw = gate.ask(folder / "judge", READER, {
                **task, "candidate_steps": pair, "disputed_state": fact, "common_sources": common,
                "read_groups": {labels[name]: windows for name, windows in routes.items()},
            })
            checked = {name: check_extra(raw[labels[name]], pair, common, windows, base)
                       if labels[name] in raw else (None, "invalid") for name, windows in routes.items()}
            receipts = {name: pair_result[0] for name, pair_result in checked.items()}
            receipt = receipts[selected]
            gate.sources = {**common, **routes[selected]}
            graph = evidence_graph(pair, base, receipt)
            result["evidence_graph"] = graph
            result["checked_routes"] = checked
            result["selected_route"] = selected
            if displaces(receipt):
                gate.review(folder, {
                    **task, "candidate_steps": pair, "reader_receipt": receipt,
                    "source_windows": gate.sources, "hypothesis": fact["hypothesis"],
                    "evidence_graph": graph,
                }, receipt)
                new = gate.commit()
                if gate.status == "committed":
                    result["decision"] = new
            else:
                gate.status = "no_new_verified_displacement"
            distinct = routes["upstream"] != routes["handoff"]
            trial.observe(i, gap, context, plan, receipts, distinct and all(
                value[1] not in ("invalid", "conflict") for value in checked.values()))
        except (RuntimeError, ValueError, OSError) as exc:
            result.update(valid=False, error=f"{type(exc).__name__}: {exc}"[:280])
            gate.status = "failed"
        result.update(status=gate.status, charges=budget.receipts, response_slots=dict(budget.stages))
        old.save(folder / "PREDICTION.json", result)
        return result

    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        for i, row in enumerate(rows):
            path = protocol["source"]["eligible"].get(str(i))
            payload = json.loads(frozen.read(source / path)["messages"][1]["content"]) if path else None
            history = old.who_public(frozen.ARCHIVE / row["source_path"])["history"] if path else None
            work = {arm: pool.submit(case, arm, i, row, payload, history) for arm in ARMS}
            for arm, future in work.items():
                predictions[arm].append(future.result())
            progress = {"completed": i + 1, "n": len(rows), "physical_calls": stream.calls,
                        "known_tokens": stream.tokens, "reserved_tokens": stream.reserved,
                        "policy_changes": {arm: len(trial.updates) for arm, trial in trials.items()}}
            old.save(out / "PROGRESS.json", progress)
            if (i + 1) % 8 == 0 or i + 1 == len(rows):
                print(json.dumps(progress), flush=True)
    predictions.update(previous_handoff=previous["full"], champion=previous["champion"])
    old.save(out / "PREDICTIONS.json", predictions)
    old.save(out / "LINEAGE.json", {arm: trial.export() for arm, trial in trials.items()})
    old.save(out / "FROZEN.json", {key: frozen.sha(out / key) for key in ("PROTOCOL.json", "PREDICTIONS.json", "LINEAGE.json")})
    report = old.score(out)
    report["common_historical_cost"] = frozen.read(source / "GLOBAL_LEDGER.json")
    report["outcomes"] = {arm: dict(Counter(item["status"] for item in predictions[arm])) for arm in ARMS}
    old.save(out / "RESULTS.json", report)
    print(json.dumps({arm: v["metrics"]["joint"] for arm, v in report["arms"].items()}), flush=True)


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
