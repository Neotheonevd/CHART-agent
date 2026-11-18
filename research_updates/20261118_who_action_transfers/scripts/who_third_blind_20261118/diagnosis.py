"""Explain where the seven known nominations and the panel's switches went after all scores were sealed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import slot_trial as slot

trial, s, a = slot.trial, slot.s, slot.a
load, save, sha = s.load, s.save, s.sha
OUT = s.ROOT/"runs/who_third_blind_diagnosis184_20261118_01"


def build():
    rows,_=slot.verify()
    for study in (trial.OUT,slot.OUT):
        assert load(study/"DONE.json")["score_sha256"]==sha(study/"SCORES.json")
    source={r["case"]:r for r in load(a.b.B.FACTS/"COHORT.json")}
    panel=load(trial.OUT/"PANEL.json")
    totals=load(trial.OUT/"MECHANISMS.json")
    known=set(totals["prior_uncovered"])
    marks=totals["selected"]["panel_indexed_blind_alone"]["paired"]
    differences=marks["wins"]+marks["losses"]
    evaluator,pin=trial.nom.fixed.official_parser().parser()
    views={v:[] for v in trial.policy.VIEWS}
    with s.offline():
        bank=trial.wire.PhysicalBytes(a.parent.parent.ProposalSources())
        for row in rows:
            case=row["case"]
            if case not in panel:
                continue
            public=s.public_case(row);record=panel[case]
            actual=evaluator.read_actual_data(source[case]["source"])
            for view in views:
                req=a.io.Request.build(view,a.io.public_messages(public,row["group"],view))
                raw=bank.body(req)
                assert record["fees"][view]["response"]==sha256(raw).hexdigest() and req.key==record["fees"][view]["request"]
                parsed=a.io.parse_plain(json.loads(raw)["choices"][0]["message"]["content"],row["filename"]) or {}
                actor=parsed.get("predicted_agent")==actual[0]
                step=parsed.get("predicted_step")==actual[1]
                registered=record["assessments"][view]
                views[view].append(dict(case=case,earlier_uncovered=case in known,parsed=bool(parsed),
                    actor_correct=actor,step_correct=step,both_correct=actor and step,
                    registered=bool(registered["named"]),nominated_third=bool(registered["selected"]),
                    rationale_support=bool(registered["supported"])))
    sections={}
    for view,obs in views.items():
        sections[view]={}
        for name,group in (("all_eligible",obs),("prior_seven",[r for r in obs if r["earlier_uncovered"]])):
            sections[view][name]=dict(n=len(group),**{k:sum(r[k] for r in group) for k in
                ("parsed","actor_correct","step_correct","both_correct","registered","nominated_third","rationale_support")})
    pred=load(slot.OUT/"PREDICTIONS.json")["original"]
    scored={r["case"]:r for r in load(slot.OUT/"SCORES.json")["designs"]["original"]["per_case"]}
    cases={r["case"]:r for r in pred}
    costs,transfer={},{}
    schedules=load(slot.OUT/"SCHEDULES.json")["original"]
    for name in slot.method.CONDITIONS:
        costs[name]=dict(calls=sum(v["final"]["calls"] for v in schedules[name].values()),
            tokens=sum(v["final"]["tokens"] for v in schedules[name].values()),
            statuses=dict(Counter((r["arms"][name]["event"] or {}).get("status","not_triggered") for r in pred)))
        transfer[name]={}
        for c in differences:
            r=cases[c]["arms"][name];e=r["event"] or {}
            transfer[name][c]=dict(panel="win" if c in marks["wins"] else "loss",
                native=scored[c]["arms"]["reference83"]["joint"],result=scored[c]["arms"][name]["joint"],
                status=e.get("status","not_triggered"),stage=e.get("stage"),
                physically_substituted=e.get("status")=="replaced",registered=(e.get("registered") or {}).get("status"))
    matched={}
    for method,keep in (("paid_final","paid_final_keep"),("paid_final_third","paid_final_keep"),
                        ("paid_reader","paid_reader_keep"),("closed_final","closed_final_keep")):
        matched[method]=dict(reference=keep,identical_request_sequences=sum(r["arms"][method]["fees"]==r["arms"][keep]["fees"] for r in pred),
            switches_from_keep=sum(r["arms"][method]["decision"]!=r["arms"][keep]["decision"] for r in pred),
            paired=trial.nom.fixed.official_parser().pairs(list(scored.values()),method,keep))
    return dict(passed=True,panel_target_diagnosis=sections,panel_checks=views,resource_use=costs,panel_switch_transfer=transfer,
        matched_registration_controls=matched,known_examples=sorted(known),official_scorer_sha256=pin,
        panel_sha256=sha(trial.OUT/"PANEL.json"),comparisons_sha256=sha(slot.OUT/"SCORES.json"),
        script_sha256=sha(Path(__file__)),new_remote_calls=0,
        interpretation="All grouping by official correctness occurs after both sets of predictions and their audits were frozen. Counting an actor or step separately describes the remaining error; it is not a jointly correct output.")


if __name__=="__main__":
    j=build()
    OUT.mkdir(exist_ok=True)
    dest=OUT/"DIAGNOSIS.json"
    if dest.exists() and load(dest)!=j:
        raise ValueError("A different post-score attribution is already stored")
    save(dest,j)
    print(j["panel_target_diagnosis"],flush=True)
