"""After sealing predictions, locate the first unresolved stage on every incorrect deployed attribution."""

from collections import Counter
from pathlib import Path
import tempfile

import cohort

s=cohort.s
OUT=s.ROOT/"runs/who_adjudication_attrition184_20261118_01"


def analyze():
    rows,_=cohort.verify()
    origin=cohort.OUT
    audit,done,scores=(s.load(origin/(n+".json")) for n in ("AUDIT","DONE","SCORES"))
    assert done["passed"] and done["score_sha256"]==s.sha(origin/"SCORES.json")
    assert scores["audit_sha256"]==done["audit_sha256"]==s.sha(origin/"AUDIT.json")
    assert scores["predictions_sha256"]==audit["predictions_sha256"]==s.sha(origin/"PREDICTIONS.json")
    case_inputs={r["case"]:r for r in s.load(cohort.a.b.B.FACTS/"COHORT.json")}
    expected={r["case"]:r["arms"][cohort.DEFAULT]["joint"] for r in scores["per_case"]}
    prior=s.load(origin/"PREDICTIONS.json")
    src=cohort.fixed.official_parser()
    scorer,pin=src.parser()
    assert pin==scores["official_scorer_sha256"]
    columns={k:{} for k in ("seed","alternative","native","before_terminal","final")}
    chosen={}
    gold={}
    for row,record in zip(rows,prior,strict=True):
        case=row["case"]
        assert case==record["case"]
        cell=record["arms"][cohort.DEFAULT]
        meta=cell["diagnosis"]
        chosen[case]=meta
        for k in ("seed","alternative","native"):
            columns[k][case]=meta.get(k)
        columns["before_terminal"][case]=cell["before_terminal"]
        columns["final"][case]=cell["decision"]
        source=case_inputs[case]
        assert s.sha(source["source"])==source["source_sha256"]
        gold[case]=scorer.read_actual_data(source["source"])
    with tempfile.TemporaryDirectory(dir=cohort.rules.HERE) as tmp:
        parsed={k:src.exported(scorer,Path(tmp),k,rows,options) for k,options in columns.items()}
    def evaluate(case,name):
        who,step=gold[case]
        v=parsed[name].get(case,{})
        return v.get("predicted_agent")==who and v.get("predicted_step")==step
    per_case=[]
    for r in rows:
        case=r["case"]
        correct={k:evaluate(case,k) for k in columns}
        assert expected[case]==correct["final"]
        d=chosen[case]
        if correct["final"]:
            stage="correct_final"
        elif correct["seed"]:
            stage="correct_seed_lost"
        elif not correct["alternative"]:
            stage="neither_seed_nor_proposal_correct"
        elif correct["native"]:
            stage="correct_local_choice_lost_downstream"
        elif "head" not in d:
            stage="correct_proposal_did_not_reach_final_review"
        elif d.get("skip"):
            stage="correct_proposal_stopped_before_final_request"
        elif "model_signal" not in d:
            stage="correct_proposal_no_completed_final_vote"
        elif d["model_signal"] in (True,"alternative"):
            stage="correct_proposal_supported_but_not_registered"
        else:
            stage="correct_proposal_not_supported_by_model"
        per_case.append(dict(case=case,phase=r["phase"],group=r["group"],correct=correct,category=stage,
                         offered=columns["alternative"][case] is not None,head=d.get("head"),
                         relation=d.get("relation"),status=d.get("skip") or d.get("effective_status")))
    subsets={"all":per_case,**{g:[r for r in per_case if g in (r["phase"],r["group"])]
                                   for g in ("evaluation","calibration","Algorithm-Generated","Hand-Crafted")}}
    totals={}
    for k,items in subsets.items():
        counts=Counter(v["category"] for v in items)
        reachable=sum(v["correct"]["final"] or v["correct"]["seed"] or v["correct"]["alternative"] for v in items)
        assert reachable+counts["neither_seed_nor_proposal_correct"]==len(items)
        totals[k]=dict(n=len(items),correct=sum(v["correct"]["final"] for v in items),
            any_correct_seed_proposal_or_final=reachable,failures=dict(counts),
            nominated=sum(v["offered"] for v in items),correct_proposals=sum(v["correct"]["alternative"] for v in items))
    OUT.mkdir(exist_ok=False)
    result=dict(passed=True,protocol_sha256=audit["protocol_sha256"],predictions_sha256=audit["predictions_sha256"],
        scoring_sha256=done["score_sha256"],script_sha256=s.sha(Path(__file__)),official_parser_sha256=pin,
        interpretation="Post-score partition of errors. Oracle combining seed, explicit offered alternative and already deployed outcome is a coverage ceiling on these traces, not a new method or independent accuracy. A missing native commit is an unobserved local selection, not an authored rejection.",summary=totals,per_case=per_case)
    s.save(OUT/"FAILURES.json",result)
    print(totals,flush=True)


if __name__=="__main__":
    analyze()
