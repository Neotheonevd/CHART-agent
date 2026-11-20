"""Measure where the frozen transfer representation covers an annotated action, after scoring."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/"who_action_transfers_20261118"))
import study as s


def action_sites(link):
    if link.kind == "delegation":
        yield link.author, link.source, "ledger"
        yield link.author, link.delivery, "sent_instruction"
        if link.reply is not None:
            yield link.recipient, link.reply, "worker_reply"
    elif link.kind == "execution":
        yield link.author, link.source, "program"
        yield link.recipient, link.reply, "output"
    else:
        yield link.author, link.source, "satisfaction_decision"


def main():
    finished = s.load(s.OUT/"DONE.json")
    assert finished["passed"] and finished["scores"] == s.sha(s.OUT/"SCORES.json")
    scores = s.load(s.OUT/"SCORES.json")
    assert scores["predictions_sha256"] == s.sha(s.OUT/"PREDICTIONS.json")
    rows = s.verify_protocol()
    cases = {r["case"]:r for r in scores["per_case"]}
    old = {r["case"]:r for r in s.load(s.CONTROL/"FAILURE_COVERAGE.json")["per_case"]}
    origins = {r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    data = []
    for row, rec in zip(rows,s.load(s.OUT/"PREDICTIONS.json"),strict=True):
        cid = row["case"]
        assert cid == rec["case"] and s.sha(origins[cid]["source"]) == origins[cid]["source_sha256"]
        public_file = s.B.FACTS/"cases"/cid/"PUBLIC.json"
        assert s.sha(public_file) == row["public_sha256"]
        public = s.load(public_file)
        links = s.rule.transfers(public["history"])
        assert [c.shape() for c in links] == rec["chains"]
        gold = s.load(origins[cid]["source"])
        step, actor = int(gold["mistake_step"]), str(gold["mistake_agent"])
        pairs = {(a,n,k) for t in links for a,n,k in action_sites(t)}
        hit_roles = sorted(k for a,n,k in pairs if n == step and a == actor)
        proof = rec["proof"] or {"local":[],"cross":[]}
        control = cases[cid]["arms"]["control"]
        earlier = old[cid]
        assert earlier["final_joint"] == control["joint"] and earlier["final_agent"] == control["agent"]
        chosen = s.rule.select(proof,"full")
        changed = cases[cid]["arms"]["full"]["changed"]
        local_correct = control["agent"] and any(w["step"] == step for w in proof["local"])
        cross_correct = control["agent"] and any(w["step"] == step for w in proof["cross"])
        change_note = None
        if changed:
            # Relate the annotated location to the independently frozen chosen transfer, without exposing contents.
            chosen_link, = [t for t in links if t.shape() == chosen["chain"]]
            change_note = dict(parent_step=rec["baseline"]["decision"]["step"], chosen_step=chosen["step"],
                          named_actor_correct=control["agent"], inside_selected_transfer=chosen_link.covers(step),
                          correct_in_another_transfer=bool(hit_roles and not chosen_link.covers(step)))
        data.append(dict(case=cid, control_joint=control["joint"], control_actor=control["agent"],
                         old_three_miss_with_actor=bool(not earlier["final_joint"] and earlier["coverage"]=="outside_three" and earlier["coordinates"]=="actor"),
                         annotated_action_roles=hit_roles, offered_in_local=local_correct, offered_in_state_search=cross_correct,
                         no_retained_seed=rec["proof"] is None, changed=change_note))
    def summarize(sub):
        return dict(n=len(sub), represented=sum(bool(x["annotated_action_roles"]) for x in sub),
                    offered_by_any_witness=sum(x["offered_in_local"] or x["offered_in_state_search"] for x in sub),
                    role_counts=dict(Counter(k for r in sub for k in r["annotated_action_roles"])))
    groups = dict(all=data, joint_misses=[r for r in data if not r["control_joint"]],
                  correct_actor_wrong_step=[r for r in data if r["control_actor"] and not r["control_joint"]],
                  old_three_miss_with_actor=[r for r in data if r["old_three_miss_with_actor"]])
    result = dict(passed=True, post_score=True, retrospective_coverage_only=True, score_sha256=finished["scores"],
                  prior_failure_diagnostics=s.sha(s.CONTROL/"FAILURE_COVERAGE.json"),
                  summary={k:summarize(v) for k,v in groups.items()}, changes={r["case"]:r["changed"] for r in data if r["changed"]},
                  per_case=data)
    s.save(s.OUT/"TRANSFER_COVERAGE.json", result)
    print(json.dumps(dict(summary=result["summary"], changes=result["changes"])))


if __name__ == "__main__":
    main()
