"""Post-score native deletion counterfactuals and matched-task historical references."""

import argparse
from collections import Counter
from pathlib import Path

from agent_policy import study
from grade import SimulationRun
from trial import OUT, ROOT, SEED, get_environment, get_tasks, native, verify
import audit_airline_contracts as reconstruction


def plan():
    verify()
    if (OUT / "SCORES.json").exists() or any(OUT.glob("cases/*/*.reward.json")):
        raise RuntimeError("Diagnosis must be registered before scoring")
    native.save(OUT / "DIAGNOSIS_PLAN.json", dict(
        sha256=native.sha(Path(__file__)), reconstruction_sha256=native.sha(Path(reconstruction.__file__)),
        scope="Check all 50 fresh baseline episodes. Reconstruct every observed tool result; remove each assistant write individually and replay the same later action arguments and conversation. Record beneficial and harmful single deletions, changed downstream tool responses, and differences between missed DB and communication goals. No label or counterfactual enters any policy.",
        source="Align each of the four distributed historical archives on task contents and the current trial seed; show all trial seeds plus differing model/user/commit metadata.",
        exposure="The frozen historical policy and early activation counts were known; new task rewards were not available. Oracle per-task choices only diagnose the limits of suppressing one already attempted write."))


def archived(tasks):
    pinned = native.load(ROOT / "runs/tau2_airline_transfer800_20261118_01/PROTOCOL.json")["sources"]
    archives = {}
    env = get_environment()
    for filename, expected_sha in pinned.items():
        path = native.NATIVE / "data/tau2/results/final" / filename
        assert native.sha(path) == expected_sha
        raw = native.load(path)
        info = raw["info"]
        restored = {t["id"]: native.N.Task.model_validate(t) for t in raw["tasks"]}
        assert restored == tasks and info["environment_info"]["policy"] == env.get_policy()
        by_seed = {}
        for sim in raw["simulations"]:
            group = by_seed.setdefault(sim["seed"], {})
            assert sim["task_id"] not in group
            group[sim["task_id"]] = sim["reward_info"]["reward"]
        assert len(by_seed) == 4 and all(set(v) == set(tasks) for v in by_seed.values())
        archives[filename] = dict(agent=info["agent_info"]["llm"], user=info["user_info"]["llm"],
            run_commit=info["git_commit"], archive_sha256=expected_sha,
            same_tasks_and_policy=True, matched_seed=SEED, matched_seed_successes=sum(by_seed[SEED].values()),
            successes_by_seed={s:sum(v.values()) for s,v in by_seed.items()}, total_n=200)
    return archives


def diagnose():
    protocol = verify()
    plan_record = native.load(OUT / "DIAGNOSIS_PLAN.json")
    assert plan_record["sha256"] == native.sha(Path(__file__))
    assert plan_record["reconstruction_sha256"] == native.sha(Path(reconstruction.__file__))
    scores = native.load(OUT / "SCORES.json")
    tasks = {t.id:t for t in get_tasks()}
    msg = native.N.messages
    constructors = (get_environment, msg.AssistantMessage, msg.UserMessage, msg.ToolMessage)
    counts, missing, outcomes = Counter(), Counter(), []
    for row in protocol["tasks"]:
        task = tasks[row["task"]]
        folder = OUT / "cases" / task.id
        sealed = native.load(folder / "native.json")
        rewarded = native.load(folder / "native.reward.json")["official"]
        if not sealed["simulation"] or not rewarded or not rewarded["db_check"]:
            counts["without_db_breakdown"] += 1
            continue
        sim = SimulationRun.model_validate(sealed["simulation"])
        db = int(rewarded["db_check"]["db_match"])
        comm = int(rewarded["reward_breakdown"]["COMMUNICATE"])
        reward = int(rewarded["reward"])
        gold_env = get_environment()
        reconstruction.initial(gold_env, task, True)
        for action in task.evaluation_criteria.actions or []:
            try:
                gold_env.make_tool_call(tool_name=action.name, requestor=action.requestor, **action.arguments)
            except Exception:
                # This is also the upstream evaluator's explicit behavior for a failing reference action.
                pass
        gold_state = reconstruction.bank_state(gold_env)
        original, changes = reconstruction.rebuild(sim, task, None, gold_state, constructors)
        assert original == bool(db) and not changes and db * comm == reward
        counts[f"db{db}_comm{comm}"] += 1
        successful = {m.id for m in sim.messages if isinstance(m, msg.ToolMessage) and not m.error}
        attempts = [(i,j,c) for i,m in enumerate(sim.messages) if isinstance(m,msg.AssistantMessage)
                    for j,c in enumerate(m.tool_calls or []) if c.name in study.policy.WRITES]
        performed = {c.name for _,_,c in attempts if c.id in successful}
        required = {a.name for a in task.evaluation_criteria.actions or [] if a.name in study.policy.WRITES}
        if not db:
            if not performed:
                counts["db_failure_without_successful_write"] += 1
            missing.update(required - performed)
        checks = []
        for i,j,c in attempts:
            new_db, changed = reconstruction.rebuild(sim, task, (i,j), gold_state, constructors)
            checks.append(dict(message=i, ordinal=j, tool=c.name, executed_without_tool_error=c.id in successful,
                               fixed_suffix_reward=int(new_db)*comm, later_feedback_changes=changed))
        outcomes.append(dict(task=task.id, native_reward=reward, db=db, communication=comm,
                             missing_expected_write_names=sorted(required-performed), deletions=checks))
    positive = [r["task"] for r in outcomes if any(x["fixed_suffix_reward"] > r["native_reward"] for x in r["deletions"])]
    negative = [r["task"] for r in outcomes if any(x["fixed_suffix_reward"] < r["native_reward"] for x in r["deletions"])]
    result = dict(n=scores["n"], scores_sha256=native.sha(OUT/"SCORES.json"),
        plan_sha256=native.sha(OUT/"DIAGNOSIS_PLAN.json"), counts=dict(counts), missing_write_names_on_db_failures=dict(missing),
        individual_deletions=sum(len(r["deletions"]) for r in outcomes), tasks_helped_by_any_one_deletion=positive,
        tasks_harmed_by_any_one_deletion=negative, archives=archived(tasks), per_task=outcomes, new_model_calls=0)
    native.save(OUT / "DIAGNOSIS.json", result)
    print({k:v for k,v in result.items() if k not in ("archives", "per_task")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "apply"))
    plan() if cli.parse_args().phase == "plan" else diagnose()
