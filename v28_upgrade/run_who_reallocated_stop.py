"""Nested ablation of local evidence graphs, Reader experience, and planning experience."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import json

import run_framework_live_ablation as old
import run_who77_graph_snapshot as frozen
from run_who_additive_handoff import group
from run_who_nested_graph import evidence_graph
from v28_rsi.core import digest
import who_state_flow as flow


NAME = "who184_reallocated_stop_rsi_20261113"
SOURCE = "who184_state_flow_handoff_20261113"
TRAIN = "who184_edge_guided_rsi_20261113"
ARMS = {"full": "Reader route learned from development evidence",
        "fixed": "fixed anchor, same cases and budget"}
INTERVENTION = (
    "Preserve all 184 frozen predictions. Select up to ten unresolved cases outside the historical development32. "
    "Train route preference from development tool receipts only. Each arm can spend up to two supplemental calls per selected case. "
    "Apply the prior receipt and attribution validators. Charge new calls separately."
)
ROUTES = ("anchor", "follow_value", "trace_origin")
READER = flow.ASSAY + """
Each group shares the prior reads, plus one supplemental window r2. Return null
unless r2 contributes evidence. With a receipt add an "actual_use" object:
{"status":"used|preserved|not_used|unclear","value":"specific value, set, data
or result being traced","source_span":"exact source ID","source_quote":"exact substring",
"decision_span":"exact source ID","decision_quote":"exact substring",
"reason":"why the decision actually used or retained that value"}.
The source must show a concrete value/result being produced or selected. The
decision must show the value/result being used, including in the actual final
choice. A search call, new query, repeated mention, or different local error
alone is never evidence that an input was consumed. If all you see is a new
attempt, use unclear. One of the cited spans must use r2. Assess each group
independently. Do not invent a later outcome.
"""
JUDGER = flow.FACT_REVIEW + """
The evidence_graph carries the earlier and new edges separately. A new action
does not remove a supported prior edge unless the actual decision uses the
new value or result in place of the old decision basis. Check
verified_actual_use against the candidate steps and final failure. A different
query, tool invocation or data source with no evidence its result was adopted
is insufficient. If an earlier binding constraint still limits the later
choice, return still_material. For use_span cite one of the Reader receipt's producer, consumer or boundary
locators, and describe how it relates to verified_actual_use in the reason.
"""
STOP = flow.BOUNDARY_WORDS | {"using", "from", "this", "that", "will", "with", "have", "then"}


def gap_for(base, fact, pair):
    if not base:
        return "use"
    if base["direction"] == "alternative" and base["consumer_step"] <= pair["alternative"]:
        return "use"
    if base.get("handoff"):
        return "use" if base["handoff"]["status"] in flow.DISPLACES else "origin"
    return "origin" if base["consumer_step"] >= fact["consumer_step"] else "use"


def window_for(history, fact, pair, reads, base, route):
    seen = {r["step"] for r in reads if r["status"] == "read"}
    alt, inc = pair["alternative"], pair["incumbent"]
    target = fact["consumer_step"]
    query = fact["search_term"]
    if route == "anchor":
        order = [inc, target, alt - 1, inc - 1]
    else:
        # Follow a concrete value already present in the graph or in the proposed
        # action's original text. A general topical overlap is a weaker match.
        cue = base["consumer_quote"] if base else query
        if route == "follow_value":
            anchor = max(alt, base["producer_step"] if base else alt)
            candidates = list(range(anchor + 1, len(history)))
        else:
            anchor = base["consumer_step"] if base else max(alt, target)
            candidates = list(range(max(0, min(inc, alt) - 3), anchor))
            cue = base["producer_quote"] if base else query
        values = {v.casefold() for v in re.findall(r"[A-Za-z_][A-Za-z_0-9]{3,}|[0-9]+(?:[.][0-9]+)?", cue)}
        values -= STOP
        q = flow.terms(query) - STOP
        def score(step):
            body = history[step]["content"].casefold()
            observed = flow.terms(body)
            return (sum(v in body for v in values), len(q & observed), -abs(step - target))
        order = sorted(candidates, key=score, reverse=True)
        query = (cue + " " + query)[:250]
    for step in order:
        if 0 <= step < len(history) and step not in seen and history[step]["content"].strip():
            return dict(flow.trace_window(history, step, query), status="read", handle="r2")
    return {"status": "no_source"}


def check_use(raw, windows):
    if not isinstance(raw, dict) or raw.get("status") not in ("used", "preserved", "not_used"):
        return None
    if not flow.nonempty_text(raw.get("value"), 180) or not flow.nonempty_text(raw.get("reason"), 700):
        return None
    ids = set(windows)
    producer = flow.bound_span(raw, "source", windows, ids)
    consumer = flow.bound_span(raw, "decision", windows, ids)
    if not producer or not consumer or "r2" not in (producer, consumer):
        return None
    start, end = windows[producer]["step"], windows[consumer]["step"]
    if start >= end:
        return None
    if raw["status"] == "used" and raw["source_quote"].strip().casefold() == raw["decision_quote"].strip().casefold():
        return None
    return {"status": raw["status"], "value": raw["value"], "source": producer, "decision": consumer,
            "source_step": start, "decision_step": end,
            "source_quote": raw["source_quote"], "decision_quote": raw["decision_quote"],
            "reason": raw["reason"]}


def assess(raw, pair, common, windows, base):
    if raw is None or "r2" not in windows:
        return {"status": "unresolved", "receipt": None, "use": None}
    if not isinstance(raw, dict):
        return {"status": "invalid", "receipt": None, "use": None}
    receipt, status = flow.verify_receipt(raw, pair, common, windows)
    if receipt:
        cited = set(receipt["directed"]) | {v for k, v in receipt.get("handoff", {}).items() if k.endswith("_span")}
        if "r2" not in cited:
            receipt, status = None, "unresolved"
    use = check_use(raw.get("actual_use"), {**common, **windows})
    if base and receipt and (base["producer_step"], base["consumer_step"]) == (
            receipt["producer_step"], receipt["consumer_step"]) and base["direction"] != receipt["direction"]:
        return {"status": "conflict", "receipt": None, "use": None}
    return {"status": status, "receipt": receipt, "use": use}


def can_switch(result, pair):
    receipt, use = result["receipt"], result["use"]
    return bool(receipt and use and receipt["direction"] == "alternative"
                and receipt.get("handoff", {}).get("status") in flow.DISPLACES
                and use["status"] == "used" and use["decision_step"] >= receipt["consumer_step"]
                and (use["source_step"] == pair["alternative"]
                     or (use["source_step"] < pair["alternative"] == use["decision_step"]
                         and receipt["relation"] == "own_decision")))


def learn_policy(original, trained, dev):
    counts = defaultdict(lambda: {r: [0, 0] for r in ROUTES})
    for x, y in zip(original, trained, strict=True):
        if x["case"] != y["case"]:
            raise RuntimeError("Training cohort order changed")
        if x["case"] not in dev or not y.get("checked_routes"):
            continue
        base = x["state_flow"]["independent_checks"]["deployed"]["receipt"]
        gap = "use" if not base or base["consumer_step"] <= x["state_flow"]["comparison"]["alternative"] else "origin"
        for route, result in y["checked_routes"].items():
            counts[gap][route][0] += 1
            counts[gap][route][1] += bool(result["use"] and result["use"]["status"] == "used")
    policy = {}
    for gap, routes in counts.items():
        best = max(routes, key=lambda route: (routes[route][1] / max(1, routes[route][0]), route == "anchor"))
        policy[gap] = best if routes[best][0] >= 3 and routes[best][1] > routes["anchor"][1] else "anchor"
    return {"policy": policy, "counts": dict(counts)}


def prepare():
    frozen.OUT = frozen.LIVE / "studies" / NAME
    source = frozen.OUT.parent / SOURCE
    pins = frozen.read(source / "FROZEN.json")
    frozen.verify(source, pins)
    frozen.prepare(ARMS, INTERVENTION)
    protocol = frozen.read(frozen.OUT / "PROTOCOL.json")
    previous = frozen.read(source / "PREDICTIONS.json")["full"]
    train = frozen.OUT.parent / TRAIN
    train_pins = frozen.read(train / "FROZEN.json")
    frozen.verify(train, train_pins)
    dev = set(protocol["score_splits"]["development32"])
    learned = learn_policy(previous, frozen.read(train / "PREDICTIONS.json")["full"], dev)
    old.save(frozen.OUT / "READER_POLICY.json", learned)
    retrospective = source / "STOPPING_RETROSPECTIVE_20261113.json"
    allowance = frozen.read(retrospective)
    if allowance["input_prediction_sha256"] != pins["PREDICTIONS.json"]:
        raise RuntimeError("Stopping estimate comes from another version")
    pins[retrospective.name] = frozen.sha(retrospective)
    candidates = []
    for index, row in enumerate(previous):
        if row["case"] in dev or row["state_flow"]["status"] != "handoff_unverified":
            continue
        relative = f"arms/full/{index:03d}/judge/TERMINAL_REQUEST.json"
        payload = json.loads(frozen.read(source / relative)["messages"][1]["content"])
        receipt = row["state_flow"]["independent_checks"]["deployed"]["receipt"]
        gap = gap_for(receipt, payload["disputed_state"], payload["candidate_steps"])
        route = learned["policy"].get(gap, "anchor")
        candidates.append((route == "anchor", index, relative, route))
    eligible = {}
    for _, index, relative, route in sorted(candidates)[:allowance["potential_slots_saved"] // 2]:
        eligible[str(index)] = {"path": relative, "learned_route": route}
        pins[relative] = frozen.sha(source / relative)
    protocol["source"] = {"study": SOURCE, "pins": pins, "eligible": eligible}
    protocol["train_pins"] = train_pins
    protocol["policy_sha256"] = frozen.sha(frozen.OUT / "READER_POLICY.json")
    protocol["supplemental_read_slots"] = 1
    protocol["supplemental_model_slots"] = 2
    protocol["per_arm"] = {"calls": 2 * len(eligible), "tokens": 160_000}
    protocol["batch"] = {key: len(ARMS) * value for key, value in protocol["per_arm"].items()}
    old.save(frozen.OUT / "PROTOCOL.json", protocol)


def validate():
    protocol, rows, seed = frozen.cohort()
    source = frozen.OUT.parent / protocol["source"]["study"]
    frozen.verify(source, protocol["source"]["pins"])
    eligible = protocol["source"]["eligible"]
    frozen.verify(frozen.OUT.parent / TRAIN, protocol["train_pins"])
    if frozen.sha(frozen.OUT / "READER_POLICY.json") != protocol["policy_sha256"]:
        raise RuntimeError("Reader policy changed")
    if (len(rows) != 184 or protocol["arms"] != ARMS or protocol["intervention"] != INTERVENTION
            or protocol["per_arm"] != {"calls": 2 * len(eligible), "tokens": 160_000}
            or protocol["batch"] != {key: len(ARMS) * limit for key, limit in protocol["per_arm"].items()}
            or protocol["supplemental_read_slots"] != 1 or protocol["supplemental_model_slots"] != 2):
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
    spend = {arm: {"tokens": 0} for arm in ARMS}
    predictions = {arm: [] for arm in ARMS}

    def case(arm, i, row, target, payload, history):
        initial = previous["full"][i]
        result = {"case": row["case"], "decision": initial["decision"], "valid": initial["valid"]}
        if payload is None:
            return dict(result, status="unchanged_outside_intervention")
        folder = out / "arms" / arm / f"{i:03d}"
        budget = old.CaseGate(stream, spend[arm], protocol["per_arm"]["tokens"])
        gate = flow.StateFlowCase(budget, row, history, True)
        fact, pair = payload["disputed_state"], payload["candidate_steps"]
        gate.comparison = pair
        base = initial["state_flow"]["independent_checks"]["deployed"]["receipt"]
        selected = target["learned_route"] if arm == "full" else "anchor"
        gate.policy_hash = protocol["policy_sha256"]
        common = payload["common_sources"]
        reads = initial["reads"]
        window = window_for(history, fact, pair, reads, base, selected)
        fixed_window = window_for(history, fact, pair, reads, base, "anchor")
        windows = group([*reads, window])
        result.update(changed_read=window != fixed_window, read_step=window.get("step"))
        task = {key: payload[key] for key in ("task", "reference_task_answer", "incumbent")}
        try:
            raw = gate.ask(folder / "judge", READER, {
                **task, "candidate_steps": pair, "disputed_state": fact, "common_sources": common,
                "read_groups": {"a": windows},
            })
            selected_check = assess(raw.get("a"), pair, common, windows, base)
            receipt = selected_check["receipt"]
            gate.sources = {**common, **windows}
            graph = evidence_graph(pair, base, receipt)
            if selected_check["use"]:
                graph["actual_use"] = selected_check["use"]
            result["evidence_graph"] = graph
            result["reader"] = selected_check
            result["selected_route"] = selected
            result["dispatch"] = {"attempted_reads": 1}
            if can_switch(selected_check, pair):
                use = selected_check["use"]
                reply = gate.ask(folder / "after", JUDGER, {
                    **task, "candidate_steps": pair, "reader_receipt": receipt,
                    "source_windows": gate.sources, "hypothesis": fact["hypothesis"],
                    "evidence_graph": graph, "verified_actual_use": use,
                })
                gate.paths, gate.status = flow.decide_facts(reply, pair, receipt, gate.sources, row["incumbent"])
                new = gate.commit()
                if gate.status == "committed":
                    result["decision"] = new
            else:
                gate.status = "no_verified_replacement_and_use"
        except (RuntimeError, ValueError, OSError) as exc:
            result.update(valid=False, error=f"{type(exc).__name__}: {exc}"[:280])
            gate.status = "failed"
        result.update(status=gate.status, charges=budget.receipts, response_slots=dict(budget.stages))
        old.save(folder / "PREDICTION.json", result)
        return result

    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        for i, row in enumerate(rows):
            target = protocol["source"]["eligible"].get(str(i))
            payload = json.loads(frozen.read(source / target["path"])["messages"][1]["content"]) if target else None
            history = old.who_public(frozen.ARCHIVE / row["source_path"])["history"] if target else None
            work = {arm: pool.submit(case, arm, i, row, target, payload, history) for arm in ARMS}
            for arm, future in work.items():
                predictions[arm].append(future.result())
            progress = {"completed": i + 1, "n": len(rows), "physical_calls": stream.calls,
                        "known_tokens": stream.tokens, "reserved_tokens": stream.reserved,
                        "eligible": len(protocol["source"]["eligible"])}
            old.save(out / "PROGRESS.json", progress)
            if (i + 1) % 8 == 0 or i + 1 == len(rows):
                print(json.dumps(progress), flush=True)
    predictions.update(previous_handoff=previous["full"], champion=previous["champion"])
    old.save(out / "PREDICTIONS.json", predictions)
    old.save(out / "LINEAGE.json", frozen.read(out / "READER_POLICY.json"))
    old.save(out / "FROZEN.json", {key: frozen.sha(out / key) for key in ("PROTOCOL.json", "PREDICTIONS.json", "LINEAGE.json")})
    report = old.score(out)
    report["common_historical_cost"] = frozen.read(source / "GLOBAL_LEDGER.json")
    report["behavior"] = {arm: {"changed_read": sum(r.get("changed_read", False) for r in predictions[arm])}
                          for arm in ARMS}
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
