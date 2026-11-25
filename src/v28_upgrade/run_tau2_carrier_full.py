"""Run the verified carrier-action variant on the frozen Telecom 114 cohort."""

import argparse
from pathlib import Path
import shutil
import sys

import run_tau2_gap_full as full
from v28_rsi.tau2_carrier_execution import CarrierExecutionAgent
from v28_rsi.tau2_graph_gap_rsi import PlannerExperience, final_feedback


live = full.live
ROOT = full.ROOT
OUT = ROOT / "studies" / "tau2_carrier_full114_20261116"
PRIOR = ROOT / "studies" / "tau2_quota_full114_20261116"
DEVELOPMENT = ROOT / "studies" / "tau2_carrier_execution_case53_20261116"
ARM = full.ARM


def register(arms):
    from tau2.registry import registry

    def create(tools, domain_policy, llm, llm_args, **_):
        return CarrierExecutionAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                     llm_args=llm_args, profile=ARM)

    assert tuple(arms) == (ARM,)
    registry.register_agent_factory(create, ARM)


def configure():
    full.OUT = OUT
    full.MAX_CALLS = 4_500
    full.MAX_TOKENS = 28_000_000
    full.MAX_PEAK_NANOS = 4_000_000_000


def prepare():
    checkpoint = live.read(DEVELOPMENT / "RESULTS.json")
    assert checkpoint["paired_scored"] == 1
    assert checkpoint["success_paired"] == {"previous": 0, "learned": 1}
    applied = checkpoint["pairs"][0]["learned"]["applied"]
    assert any(row.get("decision") == "verify_carrier_roaming" for row in applied)
    full.register = register
    full.prepare()
    protocol = live.read(OUT / "PROTOCOL.json")
    last = live.read(PRIOR / "PROTOCOL.json")
    assert all(protocol[key] == last[key] for key in ("sample", "paired_seed", "max_steps",
                                                     "calls_per_role_per_case", "tokens_per_role_per_case"))
    protocol["scope"] = "Official Telecom 114. Same order, fresh empty experience, verified carrier execution."
    protocol["comparisons"] += " Also compare against the 94/95 quota-guard run."
    sources = (Path(__file__), PRIOR / "PROTOCOL.json", PRIOR / "RESULTS.json",
               DEVELOPMENT / "PROTOCOL.json", DEVELOPMENT / "RESULTS.json")
    protocol["pins"].update({str(path.resolve()): live.sha(path) for path in sources})
    shutil.copy2(__file__, OUT / "SOURCE_SNAPSHOT" / Path(__file__).name)
    live.durable_save(OUT / "PROTOCOL.json", protocol)


def review():
    full.review()
    output = OUT / "PAIRED.json"
    report = live.read(output)
    old = {row["index"]: row for row in live.read(PRIOR / "RESULTS.json")["rows"]}
    new = {row["index"]: row for row in live.read(OUT / "RESULTS.json")["rows"]}
    common = [i for i in sorted(new) if full.comparable(new[i]) and full.comparable(old[i])]
    assert all(new[i]["task_id"] == old[i]["task_id"] for i in common)
    report["historical_pairs"]["quota_guard"] = {
        "same_scored_cases": len(common),
        "old_success": sum(old[i]["success"] for i in common),
        "new_success": sum(new[i]["success"] for i in common),
        "gains": [i + 1 for i in common if new[i]["success"] and not old[i]["success"]],
        "losses": [i + 1 for i in common if old[i]["success"] and not new[i]["success"]],
    }
    report["repair_actions"] = {}
    for case in (OUT / ARM).glob("*/EXPERIENCE.json"):
        actions = [entry for entry in live.read(case)["steps"] if entry.get("decision") in
                   ("execute_carrier_roaming", "verify_carrier_roaming", "apply_quota_gap")]
        if actions:
            report["repair_actions"][str(int(case.parent.name) + 1)] = actions
    live.durable_save(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "resume", "review"))
    args = parser.parse_args()
    configure()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "review":
        review()
    else:
        replay = full.replay
        replay.METHODS = replay.CERI = (ARM,)
        live.Transport = full.BudgetedTransport
        replay.execute(full=True, resume=args.phase == "resume", destination=OUT, revision=sys.modules[__name__])
        review()
