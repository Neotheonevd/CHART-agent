"""Check each recorded quota credit against the official simulator at the decision."""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from compare_orders import DEFAULT_OUT, ROOT, load, save
from quota_execution_audit import audit as replay_audit, original, quota, sha
from v28_rsi.tau2_dialogue import receipt_value
from v28_rsi.tau2_evidence_graph import quota_state


OUT = ROOT / "runs/tau2_telecom_quota_state_probe_20261123"
SOURCE = DEFAULT_OUT / "causal_proof"
FIELDS = ("data_used_gb", "data_limit_gb", "data_refueling_gb")


def expected_events(source):
    events = load(source / "QUOTA_EVENTS_LOCAL.json")
    summary = load(source / "QUOTA_RESULTS.json")
    assert summary["evidence_sha256"] == sha(source / "QUOTA_EVENTS_LOCAL.json")
    assert summary["quota_source_sha256"] == sha(Path(quota.__file__))
    return [(order, case, prior["ordinal"], observation)
            for order in ("original", "reordered")
            for case, prior in sorted(events[order].items(), key=lambda item: item[1]["ordinal"])
            for observation in prior["findings"]]


def basis(history, line, turn):
    _, receipts = quota.actions_and_receipts(history[:turn + 1])
    eligible = [(i, call.name, receipt_value(text)) for i, call, text in receipts
                if all(call.arguments.get(k) == v for k, v in line.items())]
    assert eligible and eligible[-1][0] == turn
    _, origin, content = eligible[-1]
    if origin == "get_data_usage":
        assert quota_state(content, line) == "available"
        return origin, content
    assert origin == "refuel_data"
    prior = next(payload for _, name, payload in reversed(eligible[:-1]) if name == "get_data_usage")
    projected = dict(prior, data_refueling_gb=content["new_data_refueling_gb"])
    assert quota_state(prior, line) == "exhausted" and quota_state(projected, line) == "available"
    assert quota.repair_state(history[:turn + 1]).projected_quota == (turn, "available")
    return origin, projected


def state_hashes(env):
    return env.get_db_hash(), env.get_user_db_hash()


def parse_read(env, call):
    assert call.name == "get_data_usage" and call.requestor == "assistant"
    response = env.get_response(call)
    assert not response.error and response.id == call.id and response.requestor == call.requestor
    payload = receipt_value(response.content)
    assert isinstance(payload, dict) and payload["line_id"] == call.arguments["line_id"]
    return response, payload


def probe(env, history, reply, credit):
    turn, line = credit
    call, = reply.tool_calls
    assert call.arguments == line
    witness_kind, expected = basis(history, line, turn)
    before = state_hashes(env)
    clone = type(env)(env.domain_name, env.policy, type(env.tools)(env.tools.db.model_copy(deep=True)),
                      type(env.user_tools)(env.user_tools.db.model_copy(deep=True)))
    assert state_hashes(clone) == before
    assert clone.tools.db is not env.tools.db and clone.user_tools.db is not env.user_tools.db
    _, actual = parse_read(clone, call)
    assert state_hashes(clone) == before
    actual_status = quota_state(actual, line)
    assert actual_status in ("available", "exhausted")
    equal_fields = {k: Decimal(str(actual[k])) == Decimal(str(expected[k])) for k in FIELDS}

    # Alter only native usage in the copy. The model-visible prefix and policy stay fixed.
    threshold = Decimal(str(actual["data_limit_gb"])) + Decimal(str(actual["data_refueling_gb"]))
    new_usage = max(threshold, Decimal(str(actual["data_used_gb"]))) + 1
    clone.tools.set_data_usage(data_used_gb=float(new_usage), **line)
    clone.sync_tools()
    response, shifted = parse_read(clone, call)
    assert quota_state(shifted, line) == "exhausted"
    assert state_hashes(env) == before and state_hashes(clone)[0] != before[0]
    assert all(Decimal(str(shifted[k])) == Decimal(str(actual[k])) for k in FIELDS[1:])
    stream = quota.ACTIVE.get()
    remains_with_silent_drift = quota.reuse_credit(history, stream) == credit
    drops_after_read = quota.reuse_credit([*history, reply, response], stream) is None
    return dict(witness_kind=witness_kind, fresh_status=actual_status, same_fields=equal_fields,
                reused_without_new_observation=remains_with_silent_drift,
                cancelled_after_exhausted_receipt=drops_after_read,
                state_sha256=before, fresh_reply_sha256=original.digest(actual),
                exhausted_reply_sha256=original.digest(shifted))


def run(out, source, smoke=False):
    scheduled = expected_events(source)
    examined = []
    active = None
    play_step = original.API.Orchestrator.step
    replace = quota.replace_redundant_quota

    class SmokeComplete(BaseException):
        pass

    def step(orchestrator):
        nonlocal active
        prior = active
        active = orchestrator
        try:
            return play_step(orchestrator)
        finally:
            active = prior

    def trace(history, reply, credit):
        amended = replace(history, reply, credit)
        if amended is reply:
            return amended
        assert active is not None
        order, case, ordinal, observation = scheduled[len(examined)]
        assert credit[0] == observation["visible_source_turn"]
        assert original.A.ROUTER.current.index == observation["logical_call"]
        report = probe(active.environment, history, reply, credit)
        examined.append(dict(order=order, case=case, ordinal=ordinal, logical_call=observation["logical_call"],
                             native_step=active.step_count, **report))
        if smoke:
            print("Checked exact decision, isolated original read and synthetic exhausted quota", flush=True)
            raise SmokeComplete()
        return amended

    with patch.object(original.API.Orchestrator, "step", step), patch.object(quota, "replace_redundant_quota", trace):
        try:
            replay_audit(out / "replay_certificate")
        except SmokeComplete:
            assert smoke and len(examined) == 1
            return
    assert not smoke and len(examined) == len(scheduled) == 157
    for filename in ("QUOTA_RESULTS.json", "QUOTA_EVENTS_LOCAL.json"):
        assert sha(out / "replay_certificate" / filename) == sha(source / filename)
    totals = {}
    for order in ("original", "reordered"):
        results = [row for row in examined if row["order"] == order]
        totals[order] = dict(events=len(results), witness=Counter(r["witness_kind"] for r in results),
                             fresh=Counter(r["fresh_status"] for r in results),
                             exact_numeric_match=sum(all(r["same_fields"].values()) for r in results),
                             silent_drift_keeps_credit=sum(r["reused_without_new_observation"] for r in results),
                             exhausted_read_cancels_credit=sum(r["cancelled_after_exhausted_receipt"] for r in results))
    detail = save(out / "EVENTS_LOCAL.json", examined)
    result = dict(totals=totals, details_sha256=detail, source_proof_sha256=sha(source / "QUOTA_RESULTS.json"),
                  new_model_requests=0, simulator_read_calls=2*len(examined),
                  scope="Recorded Telecom replay; synthetic exhaustion changes only copied simulator state.")
    print("Quota-state probe", save(out / "RESULTS.json", result), totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.out, args.source, args.smoke)
