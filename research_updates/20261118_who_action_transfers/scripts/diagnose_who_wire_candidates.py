"""After scoring, determine which recorded candidates contained the official responsible pair."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_dynamic_wire_20261118")))
import wire_study as s


def primary_candidates(row,public,record,source):
    full=record["arms"]["retained80"]
    review=full["review"]
    opts=dict(final=full["decision"],review_incumbent=None,review_alternative=None)
    if review and "incumbent" in review:
        opts.update(review_incumbent=review["incumbent"],review_alternative=review["candidate"])
    cards=s.b.registry(public)
    for stage in s.io.PLAIN:
        req=s.io.Request.build(stage,s.io.public_messages(public,row["group"],stage))
        content=json.loads(source.body(req))["choices"][0]["message"]["content"].strip()
        opts[stage]=s.b.policy.independent_nomination.register(s.io.parse_plain(content,row["filename"]),cards)
    return opts


def main():
    from archive_exchange import Sources
    rows,records=s.verify(),s.frozen()
    done,scores=(s.load(s.OUT/n) for n in ("DONE.json","SCORES.json"))
    assert done["passed"] and done["score_sha256"]==s.sha(s.OUT/"SCORES.json")
    sys.path.insert(0,str(s.e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    scorer,pin=official.parser()
    assert pin==scores["official_scorer_sha256"]
    with s.offline(),tempfile.TemporaryDirectory(dir=s.OUT) as tmp:
        source=Sources()
        inputs={r["case"]:r for r in s.load(s.b.B.FACTS/"COHORT.json")}
        available={r["case"]:primary_candidates(r,s.public_case(r),v,source) for r,v in zip(rows,records,strict=True)}
        groups={k:official.exported(scorer,Path(tmp),k,rows,{c:v[k] for c,v in available.items()})
                for k in next(iter(available.values()))}
        counts=Counter()
        ledger=[]
        for row,scored in zip(rows,scores["per_case"],strict=True):
            cid=row["case"]
            assert cid==scored["case"]
            entry=inputs[cid]
            assert s.sha(entry["source"])==entry["source_sha256"]
            gold=scorer.read_actual_data(entry["source"])
            matches={k:tuple((v[cid].get("predicted_agent"),v[cid].get("predicted_step")))==tuple(gold)
                     for k,v in groups.items()}
            assert matches["final"]==scored["arms"]["retained80"]["joint"]
            if matches["final"]:
                continue
            seen=available[cid]["review_alternative"] is not None
            current=matches["review_incumbent"] or matches["review_alternative"]
            other=matches["indexed"] or matches["original"]
            counts["misses"]+=1
            counts["with_final_review"]+=seen
            counts["correct_in_final_pair"]+=current
            counts["reviewed_but_correct_pair_absent"]+=seen and not current
            counts["did_not_reach_final_review"]+=not seen
            counts["blind_view_contains_gold_pair"]+=other
            counts["blind_view_only"]+=other and not current
            counts["in_neither"]+=not other and not current
            ledger.append(dict(case=cid,review_ran=seen,matched_sources=[k for k,v in matches.items() if v]))
    assert counts["correct_in_final_pair"]+counts["reviewed_but_correct_pair_absent"]+counts["did_not_reach_final_review"]==counts["misses"]
    assert counts["correct_in_final_pair"]+counts["blind_view_only"]+counts["in_neither"]==counts["misses"]
    s.save(s.OUT/"CANDIDATE_COVERAGE.json",dict(after_official_score=True,scorer_sha256=pin,counts=dict(counts),
           score_sha256=done["score_sha256"],prediction_sha256=s.sha(s.OUT/"PREDICTIONS.json"),cases=ledger,
           interpretation="Coverage of actually observed coordinate pairs. An additional view is an upper bound on availability, "
                          "not a selector or an earned hit. All 184 development cases retained in the underlying evaluation."))
    print(dict(counts))


if __name__=="__main__":
    main()
