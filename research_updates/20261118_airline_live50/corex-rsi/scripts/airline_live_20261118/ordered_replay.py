"""Restore delivery-time order on cached native returns. Sealed calls and actions must agree."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import socket
from unittest.mock import patch

from grade import compare, official_grade, sealed_trajectories
from trial import Bank, MODES, OUT, WORKERS, conversation, get_tasks, native, task_at
from tau2.utils.utils import get_now


ORDERED = OUT / "ordered"
FILES = Path(__file__).resolve()


def content(message):
    return {k:v for k,v in message.items() if k not in ("timestamp", "turn_idx")}


def tool_pairs(messages):
    pending = []
    for message in messages:
        if pending:
            if message["role"] != "tool" or message["id"] != pending.pop(0):
                return False
        elif message["role"] == "tool":
            return False
        pending.extend(c["id"] for c in message.get("tool_calls") or [])
    return not pending


class DeliveredBank(Bank):
    def generate(self, *args, **kwargs):
        returned = super().generate(*args, **kwargs)
        # The wire omits timestamps. Delivery to this orchestration, including replay, is now.
        return returned.model_copy(update={"timestamp": get_now()})


class CheckedOrder(native.API.Orchestrator):
    def get_trajectory(self):
        exported = super().get_trajectory()
        actual = [content(m.model_dump(mode="json")) for m in self.trajectory]
        ordered = [content(m.model_dump(mode="json")) for m in exported]
        if actual != ordered or not tool_pairs(ordered):
            raise ValueError("Native export does not preserve actual tool dispatch order")
        return exported


def prepare():
    protocol = sealed_trajectories()
    original = {p.relative_to(OUT).as_posix():native.sha(p) for p in OUT.glob("cases/*/*.sha256.json")}
    ready = {p.relative_to(OUT).as_posix():native.sha(p) for p in OUT.glob("cases/*/*.reward.json")}
    assert len(original) == 3*len(protocol["tasks"])
    ORDERED.mkdir(exist_ok=False)
    native.save(ORDERED / "AMENDMENT.json", dict(
        original_protocol_sha256=native.sha(OUT/"PROTOCOL.json"), runner_sha256=native.sha(FILES),
        original_branch_seals=original, previously_finished_auxiliary_grades=ready,
        reason="The native exporter sorts by delivery timestamps. A cached assistant return carried the time of the original delivery, while its newly replayed user/tool replies had new timestamps. This can interleave an assistant turn between a tool call and its replies.",
        correction="Deliver every archived assistant return with a fresh timestamp inside an isolated offline replay. Compare the official exporter to the orchestrator's actual append order and validate every tool call/return. Require all provider bodies, responses, role usage, token totals, native step counts, intervention records and final DB hashes to match. Require the same multiset of messages, including content, calls and responses, ignoring only timestamp and order index. Keep original exports.",
        scope="No new conversations or model proposals. Only after all corrected transcripts are sealed may official auxiliary judges query DeepSeek on missing bodies. Include any stranded early judge returns in physical accounting."))
    native.save(ORDERED / "AMENDMENT_FROZEN.json", {"sha256": native.sha(ORDERED/"AMENDMENT.json")})


def verify_amendment():
    assert native.sha(ORDERED/"AMENDMENT.json") == native.load(ORDERED/"AMENDMENT_FROZEN.json")["sha256"]
    doc = native.load(ORDERED/"AMENDMENT.json")
    assert native.sha(FILES) == doc["runner_sha256"]
    assert native.sha(OUT/"PROTOCOL.json") == doc["original_protocol_sha256"]
    assert all(native.sha(OUT/k) == h for k,h in doc["original_branch_seals"].items())
    assert all(native.sha(OUT/k) == h for k,h in doc["previously_finished_auxiliary_grades"].items())


def restore_task(row):
    safe = task_at(row)
    physical = OUT/"cases"/row["task"]
    target = ORDERED/"cases"/row["task"]
    target.mkdir(parents=True, exist_ok=True)
    details = {}
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Offline reconstruction")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Offline reconstruction")), \
         patch.object(native.API, "Orchestrator", CheckedOrder):
        for mode in MODES:
            old = native.load(physical/(mode+".json"))
            record = conversation(safe, mode, DeliveredBank(physical, live=False))
            for field in ("status", "database_sha256", "seed", "steps", "termination", "sequence", "roles", "tokens", "intervention"):
                assert record[field] == old[field], (row["task"], mode, field)
            assert record["simulation"] and old["simulation"]
            a, b = old["simulation"]["messages"], record["simulation"]["messages"]
            assert Counter(native.digest(content(m)) for m in a) == Counter(native.digest(content(m)) for m in b)
            valid_old = tool_pairs(a)
            details[mode] = dict(original_tool_order_valid=valid_old, original_order_equal=[
                content(m) for m in a] == [content(m) for m in b], messages=len(b))
            path = target/(mode+".json")
            seal = target/(mode+".sha256.json")
            if seal.exists():
                assert native.sha(path) == native.load(seal)["sha256"]
                assert native.load(path)["conversation_sha256"] == record["conversation_sha256"]
            else:
                native.save(path, record)
                native.save(seal, {"sha256": native.sha(path)})
    native.save(target/"ORDER_PROOF.json", details)
    return row["task"]


def corrected_seals(rows):
    for row in rows:
        folder = ORDERED/"cases"/row["task"]
        for mode in MODES:
            assert native.sha(folder/(mode+".json")) == native.load(folder/(mode+".sha256.json"))["sha256"]


def judge_task(row):
    physical = OUT/"cases"/row["task"]
    target = ORDERED/"cases"/row["task"]
    task = next(t for t in get_tasks() if t.id == row["task"])
    assert native.digest(task.model_dump(mode="json")) == row["official_task_sha256"]
    native.configure_key()
    for mode in MODES:
        native.save(target/(mode+".reward.json"), official_grade(
            physical, native.load(target/(mode+".json")), task, live=True))
    return row["task"]


def summarize(rows):
    tasks = {t.id:t for t in get_tasks()}
    totals, roles, models, usage, statuses = (Counter() for _ in range(5))
    seen_ids, report = set(), []
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Offline scoring audit")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Offline scoring audit")):
        for row in rows:
            physical, target = OUT/"cases"/row["task"], ORDERED/"cases"/row["task"]
            arms, used = {}, set()
            for mode in MODES:
                rec = native.load(target/(mode+".json"))
                grade = official_grade(physical, rec, tasks[row["task"]], live=False)
                assert grade == native.load(target/(mode+".reward.json"))
                official = grade["official"]
                assert official and "DB" in official["reward_breakdown"] and "COMMUNICATE" in official["reward_breakdown"]
                db, comm = [official["reward_breakdown"][k] for k in ("DB", "COMMUNICATE")]
                assert db == bool(official["db_check"]["db_match"]) and official["reward"] == db * comm
                calls = rec["sequence"] + grade["judge_sequence"]
                used.update(x["slot"] for x in calls)
                intervention = rec["intervention"]
                arms[mode] = dict(reward=official["reward"], db=db, communication=comm,
                    calls=len(calls), tokens=sum(x["tokens"] for x in calls), termination=rec["termination"],
                    activated=bool(intervention), reasons=sorted(intervention["receipt"]["evidence"]) if intervention else [],
                    distinct_conversation=rec["conversation_sha256"])
            if not arms["evidence"]["activated"] and not arms["neutral"]["activated"]:
                assert len({a["distinct_conversation"] for a in arms.values()}) == 1
            else:
                assert arms["evidence"]["activated"] and arms["evidence"]["reasons"] == arms["neutral"]["reasons"]
            physical_slots = {p.name for p in (physical/"bank").iterdir()}
            assert used <= physical_slots
            for slot in physical_slots:
                ledger = native.load(physical/"bank"/slot/"api.json")
                rc, = ledger["receipts"]
                assert rc["status"] == "COMPLETE" and ledger["unknown_reserved_tokens"] == 0 and rc["response_id"] not in seen_ids
                assert native.sha(physical/"bank"/slot/rc["wire_response_file"]) == rc["response_sha256"]
                seen_ids.add(rc["response_id"])
                totals["calls"] += 1
                totals["tokens"] += rc["usage"]["total_tokens"]
                roles[rc["audit_role"]] += 1
                models[rc["response_model"]] += 1
                statuses[rc["status"]] += 1
                for key in ("prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens"):
                    if key in rc["usage"]:
                        usage[key] += rc["usage"][key]
                if slot not in used:
                    assert rc["audit_role"] == "judge"
                    totals["unused_original_judge_calls"] += 1
            report.append(dict(task=row["task"], arms=arms, order_proof=native.load(target/"ORDER_PROOF.json")))
    arms = {}
    for mode in MODES:
        items = [r["arms"][mode] for r in report]
        arms[mode] = dict(n=len(items), successes=sum(r["reward"] for r in items),
            database=sum(r["db"] for r in items), communication=sum(r["communication"] for r in items),
            triggered=sum(r["activated"] for r in items), logical_calls=sum(r["calls"] for r in items),
            logical_tokens=sum(r["tokens"] for r in items),
            corrected_order=sum(not r["order_proof"][mode]["original_order_equal"] for r in report))
    result = dict(n=len(rows), protocol_sha256=native.sha(OUT/"PROTOCOL.json"),
        amendment_sha256=native.sha(ORDERED/"AMENDMENT.json"), arms=arms,
        evidence_vs_native=compare(report,"evidence","native"), evidence_vs_neutral=compare(report,"evidence","neutral"),
        physical_usage=dict(totals), roles=dict(roles), usage_details=dict(usage), statuses=dict(statuses), models=dict(models),
        actual_cost_cny=None, per_task=report, all_model_inputs_reproduced=True,
        scope="One fresh paired trial per public Airline task on native v0.1.2; coupled provider returns until divergence.")
    native.save(ORDERED/"SCORES.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="per_task"}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare","restore","judge","audit","diagnose"))
    phase = cli.parse_args().phase
    if phase == "prepare":
        prepare()
    else:
        verify_amendment()
        rows = sealed_trajectories()["tasks"]
        if phase != "restore":
            corrected_seals(rows)
        if phase in ("restore","judge"):
            with ProcessPoolExecutor(max_workers=WORKERS) as pool:
                for cid in pool.map(restore_task if phase == "restore" else judge_task, rows):
                    print(phase, cid, flush=True)
        elif phase == "audit":
            summarize(rows)
        else:
            import diagnose
            native.save(ORDERED/"DIAGNOSIS_PLAN.json", native.load(OUT/"DIAGNOSIS_PLAN.json"))
            with patch.object(diagnose, "OUT", ORDERED):
                diagnose.diagnose()
