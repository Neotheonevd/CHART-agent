"""Audit each registered Retail trajectory, actual model edit, native grade and physical request."""
from collections import Counter, defaultdict
import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retail_trial import ARMS, GROUPS, OUT, PARENT, arm_name, native, plan, store
from scope import ADDRESS, ITEMS, pending
import verify_public
from account import slot_record
from diagnose_cases import accepted_writes

digest = native.evidence.digest


def alias(case, oid):
    return digest([case, oid])[:12]


def action_body(message):
    return dict(content=message.get("content"), tools=[dict(name=c["name"], arguments=c["arguments"]) for c in message.get("tool_calls") or []])


def visible_difference(messages, reference):
    for i in range(max(len(messages), len(reference))):
        actual = messages[i] if i < len(messages) else {"role": "ended"}
        base = reference[i] if i < len(reference) else {"role": "ended"}
        if actual["role"] != base["role"] or action_body(actual) != action_body(base):
            return dict(at=i, role=actual["role"], peer_role=base["role"],
                        actual_tools=[c["name"] for c in actual.get("tool_calls") or []],
                        peer_tools=[c["name"] for c in base.get("tool_calls") or []])
    return None


def question_indices(messages):
    seen_questions = {}
    question_at, repeated_at = [], []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or "?" not in (m.get("content") or ""):
            continue
        question_at.append(i)
        text = m["content"].casefold()
        repeated = False
        for question in re.findall(r"[^.?!\n]*\?", text):
            canonical = " ".join(re.findall(r"[a-z0-9]+", question))
            if not canonical:
                continue
            earlier = seen_questions.get(canonical)
            if earlier is not None and any(x["role"] == "user" and x.get("content") for x in messages[earlier + 1:i]):
                repeated = True
            seen_questions[canonical] = i
        if repeated:
            repeated_at.append(i)
    return question_at, repeated_at


def order_outcomes(messages, case):
    accepted = list(accepted_writes(messages))
    item_times = defaultdict(list)
    for oid, fact in accepted:
        if fact["action"] == ITEMS:
            item_times[oid].append(fact["call_message"])
    writes, open_items = [], []
    for oid, fact in accepted:
        i = fact["call_message"]
        if fact["action"] == ITEMS:
            for m in pending(messages[:i], messages[i]):
                if m["order"] == oid:
                    open_items.append(dict(order=alias(case, oid), at=i, request=m["requested_at"], basis=m["basis"]))
        if fact["action"] == ADDRESS:
            writes.append(dict(order=alias(case, oid), at=i, receipt=fact["receipt_message"], before=fact["before"],
                               before_item=any(t > i for t in item_times[oid]), after_item=any(t < i for t in item_times[oid])))
    return writes, open_items


def review_side_effects(messages, case, notes, review_calls):
    result = []
    for note, call in zip(notes, review_calls, strict=True):
        index = note["at"]
        assert messages[index]["role"] == "assistant" and digest(action_body(messages[index])) == note["revised"]
        text, slot = call
        draft, _ = json.JSONDecoder().raw_decode(text.split("Unsent proposal: ", 1)[1])
        assert digest(draft) == note["proposal"]
        matches = pending(messages[:index], {"role": "assistant", "tool_calls": draft["tools"]})
        assert all(m in matches for m in note["matches"]) and note["matches"]
        if note["mode"] in ("policy", "experience"):
            assert all(f"messages {m['requested_at']} and {m['resolved_scope_at']}" in text for m in note["matches"])
        assert ("other training orders" in text) == bool(note["prior_tasks"])
        coords = [{**{k: v for k, v in m.items() if k != "order"}, "order": alias(case, m["order"])} for m in note["matches"]]
        result.append(dict(at=index, sources=coords, mode=note["mode"], training_tasks=note["prior_tasks"], response_slot=slot,
                           old_tools=note["original_tools"], new_tools=note["revised_tools"], unchanged=note["unchanged"],
                           asked_question=note["asked_question"], old=note["proposal"], new=note["revised"]))
    return result


def project(group, case, mode, source_slots, physical, reference):
    folder = OUT / group / "cases" / case
    path = folder / arm_name(mode)
    if not (path / "RESULT.json").is_file():
        unavailable = store.read(path / "UNAVAILABLE.json")
        return dict(scored=False, success=False, missing=unavailable), None
    run = store.read(path / "RESULT.json")
    for key, name in (("conversation_sha256", "MESSAGES"), ("calls_sha256", "CALLS"), ("actions_sha256", "ACTIONS"), ("grade_sha256", "GRADE")):
        assert run[key] == store.sha(path / (name + ".json"))
    messages = store.read(path / "MESSAGES.json")
    log, calls = store.read(path / "API_LEDGER.json"), store.read(path / "CALLS.json")
    assert not log.get("problem") and len(calls) == run["logical_calls"]
    review_calls = []
    for r, c in zip(log["receipts"], calls, strict=True):
        assert r["status"] == "COMPLETE" and (r["request_sha256"], r["role"], r["tokens"]) == (c["request"], c["role"], c["tokens"])
        slot = c["slot"]
        directory = folder / "bank" / slot
        if slot not in physical:
            physical[slot] = dict(**slot_record(directory, c), source="original_peer" if slot in source_slots else "new")
        assert all(physical[slot][k] == v for k, v in c.items() if k != "slot")
        if c["role"] == "agent":
            q = store.read(directory / "request.json")["provider_fields"]["messages"]
            last = q[-1]
            text = last.get("content")
            if last.get("role") == "system" and isinstance(text, str) and text.startswith("Review your unsent proposal"):
                review_calls.append((text, slot))
    notes = [n["address_review"] for n in store.read(path / "ACTIONS.json") if "address_review" in n]
    actions = review_side_effects(messages, case, notes, review_calls)
    questions, repeated = question_indices(messages)
    writes, open_items = order_outcomes(messages, case)
    grade = store.read(path / "GRADE.json")
    summary = dict(scored=True, success=run["success"], reward=grade["reward"], termination=run["termination"], missing=None,
                   database_match=(grade.get("db_check") or {}).get("db_match"), checks=grade["reward_breakdown"],
                   questions=len(questions), question_at=questions, repeated_questions=len(repeated), repeated_at=repeated,
                   reviews=len(actions), changed_review=sum(not a["unchanged"] for a in actions),
                   question_after_review=sum(a["asked_question"] for a in actions), actions=actions,
                   open_at_item=len(open_items), open_item_events=open_items, address_after_item=sum(w["after_item"] for w in writes),
                   address_before_item=sum(w["before_item"] for w in writes), address_writes=writes,
                   slots=[c["slot"] for c in calls], tokens=run["logical_tokens"], calls=len(calls),
                   grade=run["grade_sha256"], conversation=run["conversation_sha256"],
                   first_difference_vs_peer=visible_difference(messages, reference) if reference is not None else None)
    return summary, messages


def main():
    p = plan()
    assert (OUT / "GITHUB_sealed.json").is_file()
    frozen_episodes = store.read(OUT / "EPISODES_SEALED.json")
    cases, physical, replayed, unresolved = {}, {}, {}, []
    for g, ids in p["cases"].items():
        seal = store.read(OUT / g / "SEALED.json")
        assert seal == frozen_episodes[g]
        audit = OUT / "independent_native" / (g + ".json")
        assert seal == store.read(audit)
        replayed[g] = dict(sealed=store.sha(OUT / g / "SEALED.json"), replayed=store.sha(audit),
                           scheduled=len(ids), by_arm=dict(Counter(v["file"] for v in seal["cases"].values())))
        cases[g], physical[g] = {}, {}
        for case in ids:
            folder = OUT / g / "cases" / case
            seeds = set()
            if g.startswith("archive"):
                seeds = {r["slot"] for r in store.read(PARENT / GROUPS[g] / "cases" / case / "peer/CALLS.json")}
            pool = physical[g][case] = {}
            row = cases[g][case] = {}
            peer = None
            for mode in ARMS:
                path = folder / arm_name(mode)
                f = seal["cases"][case + "/" + mode]
                assert store.sha(path / f["file"]) == f["sha256"]
                row[mode], msg = project(g, case, mode, seeds, pool, peer)
                if mode == "peer":
                    peer = msg
                if not row[mode]["scored"]:
                    unresolved.append(dict(group=g, task=case, arm=mode, **row[mode]["missing"]))
            # Retain paid calls from incomplete trajectories, including their successfully returned prefix.
            for d in (folder / "bank").iterdir():
                if not d.is_dir() or d.name in pool or not (d / "response.json").exists():
                    continue
                req, raw = store.read(d / "request.json"), store.read(d / "response.json")
                u = raw["usage"]
                import hashlib
                old = dict(role=req["role"], request=req["request_hash"], parent=req["parent"], response=store.sha(d / "response.json"),
                           id_sha=hashlib.sha256(raw["id"].encode()).hexdigest(), prompt=u["prompt_tokens"], completion=u["completion_tokens"],
                           tokens=u["total_tokens"], slot=d.name)
                pool[d.name] = dict(**slot_record(d, old), source="original_peer" if d.name in seeds else "new")
            assert seeds <= pool.keys()
    r = dict(physical=physical, origins={g: GROUPS[g] for g in p["cases"] if g.startswith("archive")}, unresolved=unresolved,
             reference=store.sha(PARENT / "RECEIPTS.json"))
    with sqlite3.connect(OUT / "usage.sqlite") as db:
        for g, rows in cases.items():
            for mode in ARMS:
                completed = [r[mode] for r in rows.values() if r[mode]["scored"]]
                n, finished, tokens, charge = db.execute("select count(*),sum(complete),sum(tokens),sum(nanos) from calls where scenario=? and arm=?",
                                                         (g, arm_name(mode))).fetchone()
                if len(completed) == len(rows):
                    assert n == finished == sum(row["calls"] for row in completed) and tokens == sum(row["tokens"] for row in completed)
                assert n <= p["aggregate_per_arm_group"]["calls"] and tokens <= p["aggregate_per_arm_group"]["tokens"]
                assert charge <= p["aggregate_per_arm_group"]["nanos"]
    for name, value in (("CASES", cases), ("NATIVE_REPLAYS", replayed), ("RECEIPTS", r)):
        store.save(OUT / (name + ".json"), value)
    report = verify_public.compute(p, cases, r, store.read(PARENT / "RECEIPTS.json"))
    store.save(OUT / "RESULTS.json", report)
    files = ["PROTOCOL.json", "PROTOCOL_FROZEN.json", "EPISODES_SEALED.json", "CASES.json", "RECEIPTS.json", "RESULTS.json", "NATIVE_REPLAYS.json"]
    store.save(OUT / "FROZEN.json", {f: store.sha(OUT / f) for f in files})
    store.save(OUT / "VERIFIED.json", verify_public.verify(OUT, PARENT))


if __name__ == "__main__":
    main()
