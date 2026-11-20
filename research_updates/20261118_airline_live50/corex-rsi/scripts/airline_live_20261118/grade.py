"""Replay every provider body and native tool turn, then apply the official ALL evaluator."""

from collections import Counter
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from math import comb
import json
import socket
from unittest.mock import patch

from trial import Bank, MODES, OUT, WORKERS, MatchedCap, conversation, get_tasks, native, task_at, verify
from tau2.data_model.simulation import SimulationRun


def compare(rows, candidate, baseline):
    wins, losses = [], []
    for row in rows:
        left = row["arms"][candidate]["reward"]
        right = row["arms"][baseline]["reward"]
        if left is None or right is None:
            continue
        if left > right:
            wins.append(row["task"])
        if left < right:
            losses.append(row["task"])
    discordant = len(wins) + len(losses)
    paired = sum(all(r["arms"][m]["reward"] is not None for m in (candidate, baseline)) for r in rows)
    p = min(1, 2 * sum(comb(discordant, k) for k in range(min(len(wins), len(losses)) + 1)) / 2**discordant)
    return dict(paired=paired, wins=wins, losses=losses, ties=paired-discordant, descriptive_two_sided_sign_p=p)


def sealed_trajectories():
    protocol = verify()
    for row in protocol["tasks"]:
        folder = OUT / "cases" / row["task"]
        for mode in MODES:
            assert native.sha(folder / (mode + ".json")) == native.load(folder / (mode + ".sha256.json"))["sha256"]
    return protocol


def official_grade(folder, record, task, live):
    bank = Bank(folder, live=live, preceding=record["sequence"])
    result = None
    status = record["status"]
    if record["simulation"]:
        simulation = SimulationRun.model_validate(record["simulation"])
        assert simulation.reward_info is None
        native.ROUTER.current = bank
        try:
            result = native.API.evaluate_simulation(simulation=simulation, task=task,
                evaluation_type=native.API.EvaluationType.ALL, solo_mode=False, domain="airline")
            status = "scored"
        except MatchedCap:
            status = "matched_judge_cap"
        finally:
            native.ROUTER.current = None
    return {"status": status, "official": result.model_dump(mode="json") if result else None,
            "judge_sequence": bank.sequence[len(record["sequence"]):]}


def collect_task(row):
    folder = OUT / "cases" / row["task"]
    task = next(t for t in get_tasks() if t.id == row["task"])
    assert native.digest(task.model_dump(mode="json")) == row["official_task_sha256"]
    native.configure_key()
    for mode in MODES:
        path = folder / (mode + ".reward.json")
        if path.is_file():
            continue
        native.save(path, official_grade(folder, native.load(folder / (mode + ".json")), task, live=True))
    return row["task"]


def grade():
    protocol = sealed_trajectories()
    truth = {t.id: t for t in get_tasks()}
    rows, ids = [], set()
    fees = Counter()
    served_models = Counter()
    statuses = Counter()
    with ExitStack() as no_network:
        for name in ("connect", "connect_ex"):
            no_network.enter_context(patch.object(socket.socket, name, side_effect=AssertionError("Offline audit")))
        for row in protocol["tasks"]:
            folder = OUT / "cases" / row["task"]
            safe = task_at(row)
            arms = {}
            used_slots = set()
            for mode in MODES:
                path = folder / (mode + ".json")
                assert native.sha(path) == native.load(folder / (mode + ".sha256.json"))["sha256"]
                record = native.load(path)
                replay = conversation(safe, mode, Bank(folder, live=False))
                for field in ("status", "conversation_sha256", "database_sha256", "steps", "termination",
                              "sequence", "roles", "tokens", "intervention"):
                    assert replay[field] == record[field], (row["task"], mode, field)
                used_slots.update(c["slot"] for c in record["sequence"])
                evaluated = official_grade(folder, record, truth[row["task"]], live=False)
                assert evaluated == native.load(folder / (mode + ".reward.json"))
                judge = evaluated["judge_sequence"]
                used_slots.update(c["slot"] for c in judge)
                result = evaluated["official"]
                reward, breakdown = (result["reward"], result["reward_breakdown"] or {}) if result else (None, {})
                if result and result["db_check"]:
                    assert result["db_check"]["db_match"] == bool(breakdown["DB"])
                iv = record["intervention"]
                arms[mode] = dict(reward=reward, breakdown=breakdown, status=evaluated["status"],
                    termination=record["termination"], calls=len(record["sequence"])+len(judge),
                    tokens=record["tokens"]+sum(c["tokens"] for c in judge),
                    roles=dict(Counter(record["roles"])+Counter(c["role"] for c in judge)),
                    conversation_sha256=record["conversation_sha256"],
                    activated=iv is not None, reasons=sorted(iv["receipt"]["evidence"]) if iv else [],
                    immediate_repeat=iv["repeated_identical_write"] if iv else False,
                    post_trigger_batch_size=iv["batch_size"] if iv else None)
            if not arms["evidence"]["activated"] and not arms["neutral"]["activated"]:
                assert len({a["conversation_sha256"] for a in arms.values()}) == 1
            else:
                assert arms["evidence"]["activated"] and arms["neutral"]["activated"]
                assert arms["evidence"]["reasons"] == arms["neutral"]["reasons"]
            slots = {p.name for p in (folder / "bank").iterdir()}
            assert slots == used_slots, "Unaccounted provider slot"
            for slot in slots:
                ledger = native.load(folder / "bank" / slot / "api.json")
                receipt, = ledger["receipts"]
                assert not ledger["unknown_reserved_tokens"] and receipt["response_id"] not in ids
                ids.add(receipt["response_id"])
                statuses[receipt["status"]] += 1
                served_models[receipt["response_model"]] += 1
                fees.update({"physical_calls": 1, "tokens": receipt["usage"]["total_tokens"]})
            rows.append(dict(task=row["task"], arms=arms))
    summary = {}
    for mode in MODES:
        results = [row["arms"][mode] for row in rows]
        summary[mode] = dict(scheduled=len(results), official_scored=sum(a["reward"] is not None for a in results),
            successes=sum(a["reward"] == 1 for a in results), activated=sum(a["activated"] for a in results),
            immediate_repeat=sum(a["immediate_repeat"] for a in results), logical_calls=sum(a["calls"] for a in results),
            logical_tokens=sum(a["tokens"] for a in results))
    result = dict(n=len(rows), trials_per_task=1, official_commit=protocol["native_commit"],
        protocol_sha256=native.sha(OUT / "PROTOCOL.json"), arms=summary,
        evidence_vs_native=compare(rows, "evidence", "native"), evidence_vs_neutral=compare(rows, "evidence", "neutral"),
        actual_usage=dict(fees), served_models=dict(served_models), provider_statuses=dict(statuses), actual_cost_cny=None,
        reused_responses_included_in_logical_cost=True, complete_native_paths_replayed=3*len(rows),
        scope="Fresh common-prefix native trials on public development tasks; one draw per task. No cross-task RSI in this experiment.",
        per_task=rows)
    native.save(OUT / "SCORES.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("collect", "audit"))
    if cli.parse_args().phase == "collect":
        rows = sealed_trajectories()["tasks"]
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            for task_id in pool.map(collect_task, rows):
                print(json.dumps({"judged_task": task_id}), flush=True)
    else:
        grade()
