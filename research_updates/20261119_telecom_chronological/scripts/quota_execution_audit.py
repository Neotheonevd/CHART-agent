"""Replay the actual Telecom quota substitutions and exercise the rejection guards."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
from unittest.mock import patch

from audit import case_directory
from compare_orders import DEFAULT_OUT, save
from continue_study import FULL, OUT as LEGACY, load, original, sha, verify_case, verified_inputs
from order_audit import sequence
from order_trial import OUT as REORDERED, transitions, verified
from v28_rsi import tau2_persistent_repair as quota


def capture(folder, rows, report, verify):
    outcomes = []
    replace = quota.replace_redundant_quota
    generate = quota.RecoveryAgent.generate_next_message
    called = None

    def observe_proposal(agent, *args, **kwargs):
        nonlocal called
        bridge = original.A.ROUTER.current
        start = bridge.index
        reply, state = generate(agent, *args, **kwargs)
        called = reply, start, bridge.index
        return reply, state

    def capture_replacement(history, reply, credit):
        revised = replace(history, reply, credit)
        if revised is reply:
            return revised
        tool, = reply.tool_calls
        source_index, line = credit
        assert tool.name == "get_data_usage" and tool.arguments == line
        assert not revised.tool_calls and revised.content
        assert 0 <= source_index < len(history)
        assert quota.reuse_credit(history, quota.ACTIVE.get()) == credit
        report_now = quota.UserMessage(role="user", content="My current data allowance is used up.")
        assert quota.reuse_credit([*history, report_now], quota.ACTIVE.get()) is None
        asks_transfer = quota.UserMessage(role="user", content="Please transfer me to a human agent.")
        assert replace([*history, asks_transfer], reply, credit) is reply
        different_line = reply.model_copy(deep=True)
        key = next(iter(line))
        different_line.tool_calls[0].arguments = {**line, key: "audit-other-subject"}
        assert replace(history, different_line, credit) is different_line

        bridge = original.A.ROUTER.current
        event_index = bridge.index - 1
        assert 0 <= event_index < len(rows)
        assert called is not None and called[0] is reply and called[2] == bridge.index
        part, reused, receipt = rows[event_index]
        raw = load(part / "RESULT.json")
        issued = raw.get("tool_calls") or []
        provider_quota = [v for v in issued if v["function"]["name"] == "get_data_usage"]
        calls_for_proposal = called[2] - called[1]
        matches = (calls_for_proposal > 0 and len(issued) == 1 and bool(provider_quota)
                   and receipt["role"] == "agent")
        if matches:
            assert json.loads(provider_quota[0]["function"]["arguments"]) == line
        outcomes.append(dict(visible_source_turn=source_index, source_role=history[source_index].role,
                             source_type=type(history[source_index]).__name__, logical_call=event_index+1,
                             provider_quota_call=matches, calls_for_proposal=calls_for_proposal, reply_reused=reused,
                             most_recent_response_id_sha256=receipt["response_id_sha256"],
                             wrong_line_blocks=True, contradiction_blocks=True, explicit_transfer_blocks=True))
        return revised

    with patch.object(quota, "replace_redundant_quota", capture_replacement), \
         patch.object(quota.RecoveryAgent, "generate_next_message", observe_proposal):
        proof = verify()
    assert report["reward"] == proof["reward"]
    recorded = [event for event in original.checkpoint(folder)["steps"]
                if event.get("planner_used") and event["decision"] == "reuse_account_evidence"]
    assert len(recorded) == len(outcomes) == report["planner_decisions"]["reuse_account_evidence"]
    assert [o["visible_source_turn"] for o in outcomes] == [o["source_turn"] for o in recorded]
    return outcomes


def audit(out):
    _, native, original_order, _ = verified_inputs()
    new_native, new_order = verified()
    original_scores = load(LEGACY / "PAIRS.json")
    new_scores = load(REORDERED / "CASES.json")
    grouped = (("original", original_order, original_scores, native), ("reordered", new_order, new_scores, new_native))
    results, totals = {}, {}
    with ExitStack() as guards:
        for name in ("connect", "connect_ex"):
            guards.enter_context(patch.object(socket.socket, name, side_effect=AssertionError("Offline quota audit")))
        for order, cases, scores, protocol in grouped:
            stream = original.fresh_stream()
            observed = results[order] = {}
            for r, result in zip(cases, scores, strict=True):
                assert r["case"] == result["case"] and r["index"] == result["index"]
                folder = case_directory(r, FULL) if order == "original" else REORDERED / r["case"] / FULL
                stored = result[FULL]
                cp = original.checkpoint(folder)
                if not stored["planner_decisions"].get("reuse_account_evidence"):
                    original.advance(stream, cp, r["index"], True)
                    continue
                # Both recorded chronology streams use the sibling-safe native adapter on replay.
                part = sequence(folder)
                assert len(part) == stored["calls"]
                def verify():
                    with transitions(folder) as observed_steps:
                        result = verify_case(folder, r, protocol, stream, True, folder.is_relative_to(LEGACY.parent))
                    assert len(observed_steps) == stored.get("steps", stored.get("transitions"))
                    return result
                findings = capture(folder, part, stored, verify)
                observed[r["case"]] = dict(ordinal=r["index"] + 1, trajectory_sha256=sha(folder/"LAST_TRAJECTORY.json"),
                                           official_reward=stored["reward"], findings=findings)
            events = [ev for record in observed.values() for ev in record["findings"]]
            totals[order] = dict(tasks=len(observed), replacements=len(events), from_provider=sum(
                e["provider_quota_call"] for e in events),
                proposal_model_calls=Counter(e["calls_for_proposal"] for e in events),
                evidence_kinds=Counter(e["source_type"] for e in events),
                blocks={k: sum(e[k] for e in events) for k in (
                    "wrong_line_blocks", "contradiction_blocks", "explicit_transfer_blocks")})
            print(order, totals[order], flush=True)
    detail_hash = save(out/"QUOTA_EVENTS_LOCAL.json", results)
    report = dict(native_proof=totals, quota_source_sha256=sha(Path(quota.__file__)), evidence_sha256=detail_hash,
                  new_requests=0)
    print("Quota execution audit", save(out/"QUOTA_RESULTS.json", report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    audit(cli.parse_args().out)
