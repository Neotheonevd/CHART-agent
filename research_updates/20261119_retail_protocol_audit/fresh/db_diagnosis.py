"""Locate final-state differences with the official grader after scoring. Never read by the agents."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import socket
from unittest.mock import patch

import run_pair as run


def fields(actual, expected):
    differences = []
    for collection in sorted(actual.keys() | expected.keys()):
        left, right = actual[collection], expected[collection]
        for key in sorted(left.keys() | right.keys()):
            got, want = left.get(key), right.get(key)
            if got == want:
                continue
            # Records are keyed locally by synthetic IDs. Only stable digests and schema fields leave the machine.
            handle = sha256((collection+"/"+key).encode()).hexdigest()[:16]
            if got is None or want is None:
                differences.append(dict(table=collection,id_hash=handle,field="(record)",kind="extra" if want is None else "missing"))
                continue
            for name in sorted(got.keys() | want.keys()):
                x, y = got.get(name), want.get(name)
                if x == y:
                    continue
                kind = "different_value"
                if isinstance(x,list) and isinstance(y,list):
                    as_bag = lambda seq: Counter(json.dumps(item,sort_keys=True,ensure_ascii=False) for item in seq)
                    kind = "order_only" if as_bag(x)==as_bag(y) else "different_list_members"
                elif x is None or y is None:
                    kind = "missing_value" if x is None else "extra_value"
                item = dict(table=collection,id_hash=handle,field=name,kind=kind)
                if name == "address" and isinstance(x,dict) and isinstance(y,dict):
                    item["address_fields"] = sorted(k for k in x.keys()|y.keys() if x.get(k)!=y.get(k))
                differences.append(item)
    return differences


def audit(arm):
    _,_,dev = run.setup()
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.registry import registry
    tasks = {row["id"]:Task.model_validate(row) for row in run.read(dev.DATA/"tasks.json")}
    data = run.read(run.OUT/arm/"AUDIT.json")
    base = run.OUT/arm/"full40"/run.ARMS[arm]
    records = []
    for index, row in enumerate(data["per_task"]):
        if row["success"]:
            continue
        task = tasks[row["task"]]
        sim = SimulationRun.model_validate(run.read(base/f"{index:03d}"/"TRAJECTORY.json"))
        environments = []
        def capture(**options):
            env = registry.get_env_constructor("retail")(**options)
            environments.append(env)
            return env
        graded = EnvironmentEvaluator.calculate_reward(capture,task,sim.messages)
        assert graded.db_check.model_dump() == sim.reward_info.db_check.model_dump()
        predicted, expected = environments
        changes = fields(predicted.tools.db.model_dump(mode="json"), expected.tools.db.model_dump(mode="json"))
        assert bool(changes) != graded.db_check.db_match
        writes = []
        for msg in sim.messages:
            if msg.role == "assistant":
                writes.extend(call.name for call in msg.tool_calls or [] if call.name.startswith(("modify_","cancel_","exchange_","return_")))
        missed = [c.action.name for c in sim.reward_info.action_checks or [] if not c.action_match]
        records.append(dict(task=task.id,db_match=graded.db_check.db_match,missed_action_names=missed,
                            actual_write_attempts=writes,failed_assertions=sum(not n.met for n in sim.reward_info.nl_assertions or []),
                            predicted_db_sha=predicted.get_db_hash(),expected_db_sha=expected.get_db_hash(),differences=changes))
    report = dict(cases=data["n"],failures=len(records),failed_database=sum(not r["db_match"] for r in records),
                  failed_nl=sum(r["failed_assertions"]>0 for r in records),per_failure=records,
                  scope="Post-score official state comparison. All changes are measured on the saved SDK trajectory; no provider calls.")
    run.save(run.OUT/arm/"DB_DIAGNOSIS.json",report)
    print(arm,report["failures"],"failures,",report["failed_database"],"database mismatches,",report["failed_nl"],"failed text assertions.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=run.ARMS)
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline")):
        audit(parser.parse_args().arm)
