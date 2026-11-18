"""Independently check original controls and decisions, then apply the official string parser."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s

load, save, sha = s.load, s.save, s.sha


def audited_paths(out, rows):
    for name in ("PLANS", "PREDICTIONS"):
        seal = load(out / (name + "_FROZEN.json"))
        assert seal["sha256"] == sha(out / (name + ".json")) and seal["protocol"] == sha(out / "PROTOCOL.json")
    assert load(out / "PREDICTIONS_FROZEN.json")["plans"] == sha(out / "PLANS.json")
    plans = load(out / "PLANS.json")
    results = load(out / "PREDICTIONS.json")
    assert [r["case"] for r in rows] == [r["case"] for r in plans] == [r["case"] for r in results]
    original = {head: load(root / "PREDICTIONS.json") for head, (root, _) in s.CONTROLS.items()}
    source_audits = {head: load(root / "OFFLINE_AUDIT.json") for head, (root, _) in s.CONTROLS.items()}
    terminal_types, graph_edges, route_counts = Counter(), 0, Counter()
    for row, pre, post in zip(rows, plans, results, strict=True):
        cid = row["case"]
        assert pre["seed"] == post["seed"] and pre["phase"] == post["phase"] == row["phase"]
        plan = pre["plan"]
        if plan:
            folder = s.FACTS / "cases" / cid / "route_parent"
            reader = json.loads(load(folder / "judge/REQUEST.json")["messages"][1]["content"])
            group, = reader["read_groups"]
            raw = load(folder / "judge/RESULT.json")
            receipt, _ = s.native.flow.verify_receipt(raw.get(group), reader["candidate_steps"],
                                                      reader["common_sources"], reader["read_groups"][group])
            judge = json.loads(load(folder / "after/REQUEST.json")["messages"][1]["content"])
            assert judge["reader_receipt"] == receipt and judge["candidate_steps"] == reader["candidate_steps"]
            public = load(folder.parent / "PUBLIC.json")
            history = [{"name": e.get("name") or e.get("role") or "Unknown Agent", "content": e["content"]}
                       for e in public["history"]]
            terminal = s.native.flow.terminal_events(history)
            evidence = s.rule.route_evidence(judge["candidate_steps"], receipt, judge["source_windows"], terminal)
            assert evidence == plan["evidence"] and plan["heads"] == {arm: s.rule.review_head(arm, evidence) for arm in s.rule.ARMS}
            graph_edges += bool(evidence["edge"])
            if evidence["terminal"]:
                terminal_types[evidence["terminal"]["kind"]] += 1
            route_counts[plan["heads"]["terminal_routed"]] += 1
        for head, (_, control) in s.CONTROLS.items():
            actual = post["arms"][head + "_only"]
            old = original[head][cid][control]
            decision = old["decision"]
            assert actual["decision"] == ({"agent": decision["agent"], "step": decision["step"]} if decision else None)
            assert actual["status"] == old["status"] and len(actual["charges"]) == len(old["charges"])
            for charge, was in zip(actual["charges"], old["charges"], strict=True):
                assert (charge["stage"], charge["request"], charge["tokens"]) == (was["stage"], was["request_hash"], was["logical_tokens"])
        for arm, path in post["arms"].items():
            head = plan["heads"][arm] if plan else "facts"
            reference = post["arms"][head + "_only"]
            assert all(path[k] == reference[k] for k in ("status", "charges", "decision", "head"))
            assert path["charges"][:len(pre["prefix"])] == pre["prefix"]
            assert [c["stage"] for c in path["charges"]] == list(s.STAGES[:len(path["charges"])])
            used = 0
            for c in path["charges"]:
                assert used + c["reserve"] <= 200000 and c["tokens"] <= c["reserve"]
                used += c["tokens"]
    for head, (_, arm) in s.CONTROLS.items():
        calls = sum(1 + len(r["arms"][head + "_only"]["charges"]) for r in results)
        tokens = sum(r["seed"]["tokens"] + sum(c["tokens"] for c in r["arms"][head + "_only"]["charges"]) for r in results)
        assert (calls, tokens) == (source_audits[head]["logical_calls"][arm], source_audits[head]["logical_tokens"][arm])
    count = sum(r["plan"] is not None for r in plans)
    audit = dict(passed=True, n=len(rows), final_comparisons=count, viable_edges=graph_edges,
                 terminal_types=dict(terminal_types), primary_final_heads=dict(route_counts),
                 three_control_paths_checked=3*len(rows), original_predictions_and_charges_match=True,
                 all_plans_sealed_before_final=True, new_calls=0,
                 physical_post_seed_sources=load(out / "PREDICTIONS_FROZEN.json")["unique_physical_sources"],
                 logical_post_seed_requests_by_arm={a:sum(len(r["arms"][a]["charges"]) for r in results) for a in s.rule.ARMS},
                 predictions_sha256=sha(out / "PREDICTIONS.json"), plans_sha256=sha(out / "PLANS.json"))
    save(out / "OFFLINE_AUDIT.json", audit)
    return results, plans, audit


def parse_exports(out, results, meta):
    pin = load(s.SEPARATE / "SCORES.json")["original_scorer_sha256"]
    scorer = s.PROJECT.parent / "datasets/Agents_Failure_Attribution/Automated_FA/evaluate.py"
    assert sha(scorer) == pin
    spec = importlib.util.spec_from_file_location("who_original_scoring", scorer)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = {}
    for arm in s.rule.ARMS:
        parsed[arm] = {}
        for group in sorted({r["group"] for r in meta.values()}):
            selected = [r for r in results if meta[r["case"]]["group"] == group]
            lines = []
            for r in selected:
                decision = r["arms"][arm]["decision"]
                if decision is not None:
                    name = meta[r["case"]]["filename"]
                    lines.append(f"Prediction for {name}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            path = out / f"OFFICIAL_{arm}_{group}.txt"
            path.write_text("\n".join(lines), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                values = mod.read_predictions(str(path))
            parsed[arm].update({r["case"]: values.get(meta[r["case"]]["filename"], {}) for r in selected})
    return parsed, pin


def paired(rows, arm, other):
    win = [r["case"] for r in rows if r["arms"][arm]["joint"] and not r["arms"][other]["joint"]]
    loss = [r["case"] for r in rows if r["arms"][other]["joint"] and not r["arms"][arm]["joint"]]
    n = len(win) + len(loss)
    p = min(1.0, 2*sum(comb(n, i) for i in range(min(len(win), len(loss)) + 1))/2**n)
    return dict(wins=win, losses=loss, ties=len(rows)-n, exact_two_sided_p=p)


def summary(rows):
    arms = (*s.rule.ARMS, "previous_learned")
    return dict(n=len(rows), arms={arm:{k:sum(r["arms"][arm][k] for r in rows)
                    for k in ("agent", "step", "joint", "parsed", "calls", "tokens")} for arm in arms},
                primary_vs={other:paired(rows, "terminal_routed", other) for other in arms if other != "terminal_routed"})


def main(out):
    rows = s.verify(out)
    preds, plans, audit = audited_paths(out, rows)
    meta = {r["case"]: r for r in load(s.FACTS / "COHORT.json")}
    parsed, scorer_pin = parse_exports(out, preds, meta)
    orig_direct = {r["case"]: r for r in load(s.FACTS / "SCORES.json")["per_case"]}
    orig_sep = {r["case"]: r for r in load(s.SEPARATE / "SCORES.json")["per_case"]}
    last = {r["case"]: r for r in load(s.ROUTER / "SCORES.json")["per_case"]}
    results = []
    for pred, pre in zip(preds, plans, strict=True):
        cid = pred["case"]
        info = meta[cid]
        assert sha(info["source"]) == info["source_sha256"]
        truth = load(info["source"])
        by_arm = {}
        for arm, path in pred["arms"].items():
            value = parsed[arm][cid]
            who = value.get("predicted_agent") == str(truth["mistake_agent"])
            when = value.get("predicted_step") == str(truth["mistake_step"])
            by_arm[arm] = dict(agent=who, step=when, joint=who and when, parsed=bool(value), head=path["head"],
                calls=1+len(path["charges"]), tokens=pred["seed"]["tokens"]+sum(c["tokens"] for c in path["charges"]))
        for head, (_, control) in s.CONTROLS.items():
            expected = orig_sep[cid][control] if head == "separate" else orig_direct[cid][control]
            assert all(by_arm[head + "_only"][k] == expected[k] for k in ("agent", "step", "joint", "parsed"))
        assert pred["phase"] == last[cid]["phase"]
        by_arm["previous_learned"] = {k:last[cid]["arms"]["learned"][k] for k in ("agent","step","joint","parsed","calls","tokens")}
        evidence = pre["plan"]["evidence"] if pre["plan"] else {}
        terminal = evidence.get("terminal") or {}
        results.append(dict(case=cid, group=info["group"], phase=pred["phase"], edge=bool(evidence.get("edge")),
                            terminal_kind=terminal.get("kind"), arms=by_arm))
    groups = {"all":results}
    groups.update({phase:[r for r in results if r["phase"] == phase] for phase in ("calibration", "evaluation")})
    groups.update({g:[r for r in results if r["group"] == g] for g in ("Algorithm-Generated","Hand-Crafted")})
    report = dict(passed=True, summary={g:summary(rs) for g,rs in groups.items()}, per_case=results,
                  exposed_public_development=True, independent_sampling=False, new_calls=0, actual_cost_cny=None,
                  audit_sha256=sha(out/"OFFLINE_AUDIT.json"), predictions_sha256=audit["predictions_sha256"],
                  plans_sha256=audit["plans_sha256"], protocol_sha256=sha(out/"PROTOCOL.json"), scorer_sha256=scorer_pin)
    save(out / "SCORES.json", report)
    save(out / "DONE.json", dict(passed=True, scores_sha256=sha(out/"SCORES.json"), audit_sha256=report["audit_sha256"]))
    print(json.dumps(dict(audit=audit, joint={g:{a:d["joint"] for a,d in x["arms"].items()} for g,x in report["summary"].items()})))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=s.DEFAULT)
    main(ap.parse_args().out.resolve())
