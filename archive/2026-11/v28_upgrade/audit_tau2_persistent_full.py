"""Paired outcome and evidence-reuse audit of the persistent repair run."""

import json
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter
from tau2.data_model.message import Message, UserMessage

from v28_rsi.additive_io import durable_save
from v28_rsi.tau2_dialogue_planner_feedback import visible_messages
from v28_rsi.tau2_persistent_repair import PlannerExperience, repair_state, reuse_credit

ROOT = Path(__file__).resolve().parent / "studies"
CURRENT = ROOT / "tau2_persistent_full114_20261115"
PREVIOUS = ROOT / "tau2_directional_recovery_20261115"
ARMS = ("ceri_graph_a", "ceri_graph_ab", "ceri_graph_abc")
ADAPTER = TypeAdapter(list[Message])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def result_rows(folder):
    return {row["index"]: row for path in folder.glob("*/RESULT.json") if (row := read(path))}


def history(folder, index):
    path = folder / f"{index:03d}" / "TRAJECTORY.json"
    return ADAPTER.validate_python(read(path)["messages"]) if path.exists() else []


def num_reads(messages):
    return sum(call.name == "get_data_usage" for m in messages
               for call in getattr(m, "tool_calls", None) or ())


def audit():
    rows = {arm: result_rows(CURRENT / arm) for arm in ARMS}
    final = (CURRENT / "RESULTS.json").exists() and all(len(v) == 114 for v in rows.values())
    aligned = sorted(set.intersection(*(set(v) for v in rows.values())))
    valid = [i for i in aligned if all(v[i]["scored"] for v in rows.values())]
    old = result_rows(PREVIOUS / ARMS[-1])
    h_valid = [i for i in valid if i in old and old[i]["scored"]]
    l_valid = [i for i in sorted(rows[ARMS[-1]]) if rows[ARMS[-1]][i]["scored"]
               and i in old and old[i]["scored"]]
    tool_counts = {arm: {i: num_reads(history(CURRENT / arm, i)) for i in valid} for arm in ARMS}
    reuse = {}
    funnel = Counter()
    hash_disagreements = []
    old_policy = PlannerExperience(ARMS[-1])
    folder = CURRENT / ARMS[-1]
    for i, row in sorted(rows[ARMS[-1]].items()):
        artifact = read(folder / f"{i:03d}" / "EXPERIENCE.json")
        hits = [step for step in artifact["steps"] if step.get("decision") == "reuse_account_evidence"]
        if hits:
            reuse[i+1] = {
                "withheld_proposals": len(hits), "sources": [hit["source_turn"] for hit in hits],
                "replacement_questions": [hit["replacement"] for hit in hits],
                "scored": row["scored"], "success": row["success"],
                "actual_lookups": {arm: count[i] for arm, count in tool_counts.items()} if i in valid else None,
                "bottom_success": rows[ARMS[1]][i]["success"] if i in valid else None,
            }
        if row["scored"] and old_policy.diagnostic_routes.get("verified_line", {}).get("reuse_quota"):
            public = visible_messages(history(folder, i))
            # Count distinct tasks at each gate, using only the already
            # active policy and evidence available before each decision.
            markers = set()
            for turn, message in enumerate(public):
                if message.role != "assistant" or turn == 0 or not isinstance(public[turn-1], UserMessage):
                    continue
                prefix = public[:turn]
                state = repair_state(prefix)
                if state.revision.goal == "mms":
                    markers.add("mms")
                if state.revision.goal == "mms" and state.revision.outcome == "failed":
                    markers.add("mms_failed")
                    if state.projected_quota:
                        markers.add("projected_quota_after_failed_mms")
                    if reuse_credit(prefix, old_policy):
                        markers.add("eligible_credit")
            if hits:
                markers.add("retained_credit_changed_action")
            funnel.update(markers)
        if row["scored"]:
            old_policy.observe(i, artifact["feedback"])
        if row.get("policy_after") != old_policy.policy_hash:
            hash_disagreements.append(i+1)
    def compare(indices, left, right):
        return {"n": len(indices), "left": sum(left[i]["success"] for i in indices),
                "right": sum(right[i]["success"] for i in indices),
                "gains": [i+1 for i in indices if right[i]["success"] and not left[i]["success"]],
                "losses": [i+1 for i in indices if left[i]["success"] and not right[i]["success"]]}

    report = {
        "final": final, "completed": {a: len(v) for a, v in rows.items()},
        "scored": {a: sum(x["scored"] for x in v.values()) for a, v in rows.items()},
        "common_scored": len(valid),
        "success": {a: sum(v[i]["success"] for i in valid) for a, v in rows.items()},
        "actual_quota_reads": {a: sum(v.values()) for a, v in tool_counts.items()},
        "actual_reads_on_reuse_pairs": {a: sum(v[i] for i in valid if i+1 in reuse)
                                         for a, v in tool_counts.items()},
        "quota_difference_vs_bottom": {i+1: tool_counts[ARMS[1]][i] - tool_counts[ARMS[-1]][i]
                                       for i in valid
                                       if tool_counts[ARMS[1]][i] != tool_counts[ARMS[-1]][i]},
        "fixed_vs_learning": compare(valid, rows[ARMS[0]], rows[ARMS[-1]]),
        "bottom_vs_learning": compare(valid, rows[ARMS[1]], rows[ARMS[-1]]),
        "old_vs_new_joint_three": compare(h_valid, old, rows[ARMS[-1]]),
        "old_vs_new_learning_only": compare(l_valid, old, rows[ARMS[-1]]),
        "reuse_cases": reuse, "funnel_cases": dict(funnel),
        "reconstructed_lineage": old_policy.lineage,
        "policy_reconstruction_disagreements": hash_disagreements,
    }
    activation = next((row["task"] for row in old_policy.lineage
                       if row.get("route") == "reuse_quota" and row.get("state") == "activated"), None)
    if activation is not None:
        after = [i for i in valid if i > activation]
        reused_pairs = [i for i in after if i+1 in reuse]
        report["after_activation"] = {
            "activation_case": activation+1,
            "bottom_vs_learning": compare(after, rows[ARMS[1]], rows[ARMS[-1]]),
            "on_reuse_pairs": compare(reused_pairs, rows[ARMS[1]], rows[ARMS[-1]]),
            "actual_quota_reads": {arm: sum(count[i] for i in after)
                                   for arm, count in tool_counts.items()},
        }
    durable_save(CURRENT / ("EVIDENCE_REUSE_AUDIT.json" if final else "EVIDENCE_REUSE_PROGRESS.json"), report)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False))
