"""Freeze the protocol, predict all cases and reproduce every source registration offline."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

import entry

B, native, rule = entry.B, entry.native, entry.rule
sha, load, save = B.sha, B.load, B.save
OUT = B.PROJECT / "runs/who_action_transfers184_20261118_01"
CONTROL = B.PROJECT / "runs/who_selective_terminal184_20261118_02"
COHORT = B.PROJECT / "runs/who_graph_deployment184_20261118_01/PUBLIC_COHORT.json"
STRUCT = B.ARCHIVE / "runs/who_structured_full184_20261116_01"


class Gate(B.RecordedGate):
    def generate(self, folder, request, output=2048):
        if folder.name == "after":
            self.head = "direct" if request["messages"][0]["content"] == native.DIRECT_PROMPT else "facts"
        return super().generate(folder, request, output)


def pins():
    files = [*entry.HERE.glob("*.py"), Path(rule.__file__), entry.parent_file, Path(B.__file__),
             B.WORKTREE/"draft_rsi/responsibility_location.py", B.WORKTREE/"draft_rsi/outcome_review.py",
             B.WORKTREE/"draft_rsi/graph_strategy.py", B.WORKTREE/"tests/test_action_transfers.py"]
    return {p.relative_to(B.PROJECT).as_posix(): sha(p) for p in sorted(files)}


def prepare():
    assert load(CONTROL/"AUDIT.json")["passed"]
    assert sha(CONTROL/"DECISIONS.json") == load(CONTROL/"DECISIONS_FROZEN.json")["sha256"]
    rows = load(COHORT)
    assert len({r["case"] for r in rows}) == len(rows) == 184
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT/"PROTOCOL.json", dict(
        n=len(rows), arms=list(entry.ARMS), cohort=sha(COHORT), control=sha(CONTROL/"DECISIONS.json"), code=pins(),
        inputs="Original question and history, the structured DeepSeek seed and its existing selective review. "
               "Discover source links across every public case. Only localize the same actor if the parent retains its seed.",
        edges="Delegation requires one unambiguous parsed ledger, an identical decoded instruction in the immediate dispatch "
              "and its exact recipient. Track an optional Next speaker notification and the actual addressed reply. Completion "
              "requires a positive boolean, Request satisfied notification, and a recorded termination. Execution requires "
              "one fenced program followed immediately by the Computer_terminal exit and Code output record.",
        policies="local_only locates the diagnosed decision, issued directive, recipient reply or terminal result in a recorded "
                 "transfer containing the seed coordinate. state_only searches all transfers for a concrete value in the model's "
                 "action claim, the program/instruction and the observed output/reply, absent from the task question. "
                 "full reconciles both witness sets and abstains on conflicting steps. control returns the parent. All changes "
                 "register an exact native source and keep the nominated actor.",
        labels="Freeze all 736 decisions and reproduce traces before opening source annotation files. Historical public development.",
        resources="Identical DeepSeek seed, requests, responses, per-case calls and tokens across all four policies. "
                  "Additional deterministic local transcript reads documented separately. No network at inference.",
        primary="Paired full vs control across all184, broken down by public trace schema, with both component ablations.",
        physical_new_calls=0, historical_billed_cny=None))
    save(OUT/"PROTOCOL_FROZEN.json", {"sha256": sha(OUT/"PROTOCOL.json")})


def verify_protocol():
    p = load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json") == load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"] == pins() and p["cohort"] == sha(COHORT) and p["control"] == sha(CONTROL/"DECISIONS.json")
    return load(COHORT)


def shown_to_seed(row, public, source):
    field = "role" if row["group"] == "Hand-Crafted" else "name"
    path = STRUCT/row["case"]/"REQUEST.json"
    assert sha(path) == source["request_sha256"]
    body = load(path)["messages"][1]["content"]
    shown = "\n".join(f"[Step {i}] {e.get(field, 'Unknown Agent')}: {e.get('content','')}"
                      for i, e in enumerate(public["history"]))
    assert shown and shown in body


def run(audit):
    rows = verify_protocol()
    raw_control = load(CONTROL/"DECISIONS.json")
    earlier = None
    if audit:
        frozen = load(OUT/"PREDICTIONS_FROZEN.json")
        assert all(sha(OUT/key) == value for key, value in frozen.items())
        earlier = load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    records, chain_counts, resolved = [], Counter(), Counter()
    seen_chars = 0
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for name in ("connect", "connect_ex"):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError("Offline replay")))
        archive = B.Archive()
        for i, (row, reference) in enumerate(zip(rows, raw_control, strict=True)):
            cid = row["case"]
            assert cid == reference["case"]
            public, seed, seed_charge = archive.seed(row)
            assert seed_charge == reference["seed_charge"]
            shown_to_seed(row, public, archive.seeds[cid])
            gate = Gate(archive, cid, False)
            baseline = entry.parent.run_case(cid, public, seed, Path(scratch)/cid, gate)
            assert baseline == dict(decision=reference["decision"], status=reference["status"],
                                    route=reference["route"], head=reference["final_head"])
            assert gate.charges == reference["charges"] and len(gate.charges) <= 3
            links = rule.transfers(public["history"])
            chain_counts.update(c.kind for c in links)
            resolved.update(c.kind for c in links if c.reply is not None)
            proof, arms = entry.apply(cid, public, seed, baseline, links, entry.ARMS)
            # Exercise the single-arm production entry for every case in the independent audit.
            if audit:
                replay_gate = Gate(archive, cid, False)
                single = entry.run_case(cid, public, seed, Path(scratch)/(cid+"-single"), replay_gate)
                assert single == arms["full"] and replay_gate.charges == gate.charges
            seen_chars += len(public["question"]) + sum(len(e["content"]) for e in public["history"])
            record = dict(case=cid, phase=row["phase"], group=row["group"], trace_events=len(public["history"]),
                          chains=[c.shape() for c in links], proof=proof, arms=arms, baseline=baseline,
                          seed_charge=seed_charge, charges=gate.charges)
            if audit:
                assert record == earlier[i], cid
            records.append(record)
    if not audit:
        save(OUT/"PREDICTIONS.json", records)
        save(OUT/"PREDICTIONS_FROZEN.json", {n:sha(OUT/n) for n in ("PREDICTIONS.json", "PROTOCOL.json")})
    else:
        report = dict(passed=True, cases=len(records), decisions=len(records)*len(entry.ARMS),
                      matched_parent_decisions_and_ledgers=len(records), verified_single_entry=len(records),
                      protocol_sha256=sha(OUT/"PROTOCOL.json"), predictions_sha256=sha(OUT/"PREDICTIONS.json"),
                      transfer_counts=dict(chain_counts), transfers_with_received_reply=dict(resolved),
                      public_input_characters=seen_chars, public_trace_events=sum(r["trace_events"] for r in records),
                      eligible_retained=sum(r["proof"] is not None for r in records),
                      logical_calls=sum(1+len(r["charges"]) for r in records),
                      logical_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in records),
                      model="deepseek-flash", physical_new_calls=0, new_spend_cny=0, historical_billed_cny=None)
        save(OUT/"AUDIT.json", report)
    print(json.dumps(dict(stage="audit" if audit else "seal", n=len(records), transfers=chain_counts,
                          exact_response=resolved, changes={a:sum(r["arms"][a]["status"]=="committed" for r in records) for a in entry.ARMS})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "predict", "audit"))
    phase = parser.parse_args().phase
    if phase == "prepare":
        prepare()
    else:
        run(phase == "audit")
