"""Reproduce the post-score Retail state interventions from public task actions and hashed coordinates."""
import argparse
import json
import os
from pathlib import Path
import sys


def run(args):
    release = args.release.resolve()
    sys.path.insert(0, str(args.parent.resolve() / "scripts"))
    os.environ["COREX_RETAIL_INPUT"] = str(args.inputs.resolve())
    import run_pair
    from native_recheck import offline_runtime
    from retail_evidence import digest

    recorded = json.loads((release / "NATIVE_FORKS.json").read_bytes())
    with offline_runtime():
        _, _, dev = run_pair.setup()
        dev.configure()
        from loguru import logger
        from tau2.data_model.tasks import Task
        from tau2.registry import registry
        logger.remove()
        constructor = registry.get_env_constructor("retail")
        tasks = run_pair.read(dev.DATA / "tasks.json")
        task = Task.model_validate(next(t for t in tasks if t["id"] == recorded["known_design"]))
        assert task.initial_state is None
        expected = [(a.name, a.requestor, a.arguments) for a in task.evaluation_criteria.actions]
        def database(writes):
            env = constructor()
            env.set_state(None, None, [])
            for name, requestor, arguments in writes:
                env.make_tool_call(name, requestor, **arguments)
            return digest([env.get_db_hash(), env.get_user_db_hash()])

        target = database(expected)
        assert target == recorded["target_state"]
        example = recorded["cases"]["new_test/peer"]["append_archived_extra"]
        destinations = [a for a in expected if a[0] == example["tool"]]
        assert len(destinations) == 1
        name, role, arguments = destinations[0]
        orders = {a[2]["order_id"] for a in expected}
        possible = [(name, role, {**arguments, "order_id": order}) for order in orders]
        matching = [a for a in possible if digest(a[2]) == example["arguments_hash"]]
        assert len(matching) == 1
        extra = matching[0]
        assert extra not in expected
        checks = 0
        for case in recorded["cases"].values():
            writes = []
            for event in case["omitting_one_write"]:
                pool = expected if event["matches_target_action"] else [extra]
                match = [a for a in pool if a[0] == event["tool"] and
                         digest(a[2]["order_id"]) == event["order_hash"]]
                assert len(match) == 1
                writes.append(match[0])
            def check_state(sequence, field, stored_hash):
                value = database(sequence)
                assert value == stored_hash and (value == target) == field
            check_state(writes, case["db"], case["original_state"])
            checks += 1
            for i, event in enumerate(case["omitting_one_write"]):
                assert not event["errors"]
                check_state(writes[:i] + writes[i+1:], event["db_matches"], event["resulting_db"])
                checks += 1
            if "append_archived_extra" in case:
                assert not example["errors"]
                check_state([*writes, extra], example["db_matches"], example["resulting_db"])
                checks += 1
    print(f"Reproduced {checks} official Retail database states across {len(recorded['cases'])} trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    run(parser.parse_args())
