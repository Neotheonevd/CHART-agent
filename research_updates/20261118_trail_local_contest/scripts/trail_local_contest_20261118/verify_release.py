"""Recompute published TRAIL metrics, edits and receipt totals without raw prompts or dependencies."""

import argparse
from collections import Counter
import json
from pathlib import Path


CATEGORIES = ("Language-only","Tool-related","Poor Information Retrieval","Incorrect Memory Usage",
    "Tool Output Misinterpretation","Incorrect Problem Identification","Tool Selection Errors","Formatting Errors",
    "Instruction Non-compliance","Tool Definition Issues","Environment Setup Errors","Rate Limiting",
    "Authentication Errors","Service Errors","Resource Not Found","Resource Exhaustion","Timeout Issues",
    "Context Handling Failures","Resource Abuse","Goal Deviation","Task Orchestration")


def close(a,b):
    assert abs(a-b) < 1e-11, (a,b)


def verify(directory):
    report = json.loads((directory/"SCORES.json").read_bytes())
    receipts = json.loads((directory/"RECEIPTS.json").read_bytes())
    rows = report["per_case"]
    assert len(rows) == len({r["case"] for r in rows}) == report["n"]
    for arm, scores in report["scores"].items():
        sums, tp, support, predicted = (Counter() for _ in range(4))
        for row in rows:
            truth = {tuple(v) for v in row["label_pairs"]}
            result = row["arms"][arm]
            guess = {tuple(v) for v in result["pairs"]}
            common = truth & guess
            locs = {v[0] for v in truth}
            joint = len(common)/len(truth) if truth else 0
            precision = len(common)/len(guess) if guess else 0
            loc = len(locs & {v[0] for v in guess})/len(locs) if locs else 0
            close(result["joint"],joint)
            close(result["location"],loc)
            close(result["pair_precision"],precision)
            sums.update(dict(location_category_joint=joint,location_accuracy=loc,pair_precision=precision))
            gt, pred = {v[1] for v in truth}, {v[1] for v in guess}
            support.update(gt)
            predicted.update(pred)
            tp.update(gt & pred)
        for key,total in sums.items():
            close(total/len(rows),scores[key])
        weight = sum(support[c] for c in CATEGORIES)
        f1 = sum(support[c]*2*tp[c]/(support[c]+predicted[c]) for c in CATEGORIES if support[c]+predicted[c])
        close(f1/weight if weight else 0,scores["weighted_category_f1"])
    for name, paired in report["paired"].items():
        left,right = name.split("_vs_")
        counts = Counter()
        wins,losses = [],[]
        for row in rows:
            a,b = row["arms"][left],row["arms"][right]
            old,new = {tuple(v) for v in b["pairs"]},{tuple(v) for v in a["pairs"]}
            gold = {tuple(v) for v in row["label_pairs"]}
            counts.update(dict(added_hits=len((new-old)&gold),removed_hits=len((old-new)&gold),
                               added_false=len((new-old)-gold),removed_false=len((old-new)-gold),
                               changed_tasks=int(old != new)))
            if a["joint"] > b["joint"]:
                wins.append(row["case"])
            elif a["joint"] < b["joint"]:
                losses.append(row["case"])
        assert all(paired[k] == v for k,v in counts.items())
        assert wins == paired["wins"] and losses == paired["losses"] and paired["ties"] == len(rows)-len(wins)-len(losses)
    assert len(receipts) == len({v["response_id_sha256"] for v in receipts}) == report["physical"]["calls"]
    assert set(v["status"] for v in receipts) == {"COMPLETE"}
    sums = Counter()
    for receipt in receipts:
        sums.update(receipt["usage"])
    assert dict(sums) == report["physical"]["tokens"]
    print(json.dumps(dict(fold=report["fold"],tasks=len(rows),verified_arms=len(report["scores"]),
                          calls=len(receipts),tokens=sums["total_tokens"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="+")
    for folder in p.parse_args().results:
        verify(folder)
