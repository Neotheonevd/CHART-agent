"""Freeze, run and score a matched post-review intervention on two independent response draws."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from observe import observe
import source_retention as rule
from trace_banks import HERE, KIT, OUT, ROOT, deployed, inference_boundary, load, seal, sha
from execution import run
from grading import grade_decisions, paired

DEVELOPMENT = ("archive","fresh")
PROSPECTIVE = ("newA","newB")


def pins():
    return {n:sha(HERE / n) for n in ("run_trial.py","trace_banks.py","observe.py","source_retention.py")}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol = dict(arms=list(rule.MODES),primary="full versus control, official-text joint on each of two fresh 184-case draws",
        development=list(DEVELOPMENT),prospective=list(PROSPECTIVE),unit="same public case seen in training across repeated, independent API draws; no unseen tasks",
        exposure="Known fresh losses AG46, AG76, AG95, HC52 and both development banks' correction/retention cases informed the mechanism; neither new bank was observed at freeze.",
        entry="One unchanged baseline execution per draw. Inspect only observed decision boundaries, actual returned evidence and public event bodies. Bind every retained seed back to its real initial provider return and register its exact source through the original checkpoint.",
        policy="For a forward switch, test whether a cited earlier claim is explicitly inherited and tied to an observed outcome, whether a click still shows the original search page and item, or whether an unevaluated third step overrides a materially defended original. Leave backward switches, unbound sources and independently replaced states on the original path.",
        controls="Same exact request/return sequence for every arm in a draw. Remove one evidence test at a time, remove the outcome requirement for inherited claims, or keep all bound forward seeds unconditionally. Run both complete independent draws and publish signed paired changes, including null and negative results.",
        decision="Qualify as a reproducible improvement only for positive paired differences on both new draws; give individual component activation and losses, and compare against the unconditional guard. No independent SOTA claim follows from repeatedly using the same public tasks.",
        baseline_protocol=sha(KIT / "inputs/protocol.json"),public_sha256=sha(KIT / "inputs/public.json"),
        cohort_sha256=sha(KIT / "inputs/cohort.json"),released_implementation=sha(KIT / "CHECKSUMS.json"),
        upstream_revision="6089b6e347e4b14fd541837662843dad59765077",code=pins())
    pin=seal(OUT / "PROTOCOL.json",protocol)
    seal(OUT / "PROTOCOL_FROZEN.json",dict(sha256=pin))
    print("Frozen",pin,flush=True)


def verify():
    doc = load(OUT / "PROTOCOL.json")
    assert load(OUT / "PROTOCOL_FROZEN.json")["sha256"] == sha(OUT / "PROTOCOL.json")
    assert doc["code"] == pins() and doc["public_sha256"] == sha(KIT / "inputs/public.json")
    assert doc["released_implementation"] == sha(KIT / "CHECKSUMS.json")
    assert doc["baseline_protocol"] == sha(KIT / "inputs/protocol.json") and doc["cohort_sha256"] == sha(KIT / "inputs/cohort.json")
    return doc


def register(book, row, public, fee, ref, kind):
    a = deployed.study.a
    seed = deployed.study.entry.admitted_seed(book,row,public,fee)
    target = {k:seed[k] for k in ("agent","step")}
    assert target["step"] == ref["step"]
    i,l,r = (ref[k] for k in ("step","start","end"))
    assert rule.locator(public["history"],i,l,r) == ref
    bound, history, _, _ = a.e.native.bootstrap(row["case"],public,seed)
    action = dict(start=l,end=min(r,l+220),kind=kind)
    reason = {"inherited_claim":"The later actor explicitly carries forward the attributed earlier claim.",
              "unchanged_page":"The clicked result was already visible and the action returned the same results page.",
              "defended_incumbent":"The source remained material in the review, and the later nomination was never its competitor.",
              "keep_every_forward_seed":"The unconditional comparison preserves a registered initial source."}[kind]
    winner,status,cite = a.b.nom.commit(bound,history,target,action,reason)
    if status=="committed":
        assert winner==target and cite["sha256"] == rule.locator(public["history"],i,action["start"],action["end"])["sha256"]
    return winner,cite


def predict(name, records, reference):
    out = OUT / name
    rows, public = load(KIT / "inputs/cohort.json"), load(KIT / "inputs/public.json")
    expected = {r["case"]:r for r in load(reference / "predictions.json")}
    schedule = load(reference / "schedule.json")
    assert len(expected)==len(records)==len(rows)==184
    answers=[]
    with ExitStack() as stack, inference_boundary(KIT,KIT,"replay"):
        books={p:stack.enter_context(closing(sqlite3.connect((reference / (p+".sqlite")).as_uri()+"?mode=ro",uri=True))) for p in schedule}
        for row in rows:
            c=row["case"]; obs=records[c]; base=expected[c]["decision"]; h=public[c]["history"]
            assert expected[c]["charges"]==obs["charges"] and obs["stages"]["terminal"]==base
            deployed.study.a.e.native.reject_gold(public[c])
            proofs=rule.signals(public[c],obs,base,deployed.study.a)
            arms={};bound={}
            seed=obs["stages"]["seed"]
            eligible = bool(base and seed and seed["step"]<base["step"] and
                all(0<=x["step"]<len(h) and x["agent"]==(h[x["step"]].get("name") or h[x["step"]].get("role")) for x in (seed,base)))
            for arm in rule.MODES:
                choice=rule.choose(proofs,arm)
                if arm=="keep_every_forward_seed" and eligible and h[seed["step"]]["content"].strip():
                    text=h[seed["step"]]["content"];start=len(text)-len(text.lstrip())
                    choice=("keep_every_forward_seed",rule.locator(h,seed["step"],start,min(len(text),start+220)))
                if choice:
                    kind,ref=choice
                    if kind not in bound:
                        bound[kind]=register(books[row["phase"]],row,public[c],obs["charges"][0],ref,kind)
                    winner,citation=bound[kind]
                    arms[arm]=dict(decision=winner or base,rule=kind,citation=citation)
                else:
                    arms[arm]=dict(decision=base,rule=None,citation=None)
            answers.append(dict(case=c,group=row["group"],phase=row["phase"],arms=arms,proofs=proofs,charges=obs["charges"]))
    out.mkdir(exist_ok=True)
    prediction=seal(out / "PREDICTIONS.json",answers)
    seal(out / "FROZEN.json",dict(predictions_sha256=prediction,reference_predictions=sha(reference / "predictions.json"),
         protocol=sha(OUT / "PROTOCOL.json"),schedule_sha256=sha(reference / "schedule.json")))
    print(name,"sealed",len(answers),"predictions per arm",flush=True)


def development(name):
    verify()
    folder=OUT / name
    assert load(folder / "TRACE_FROZEN.json")["observations_sha256"]==sha(folder / "observations.json")
    reference=KIT / ("output/replay" if name=="archive" else "output/fresh-replay")
    predict(name,load(folder / "observations.json"),reference)


def live(name,env_path):
    verify()
    if env_path:
        from dotenv import dotenv_values
        values=dotenv_values(env_path,encoding="utf-8-sig")
        if (values.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") not in {"https://api.deepseek.com","https://api.deepseek.com/v1"}:
            raise ValueError("The requested provider endpoint differs from the frozen protocol")
        os.environ["DEEPSEEK_API_KEY"]=values["DEEPSEEK_API_KEY"]
    ref=OUT / name / "reference"
    ref.mkdir(parents=True,exist_ok=True)
    records={}
    with observe(deployed.study.a,records):
        run(KIT,KIT / "source/corex-rsi",ref,"live")
    for row in load(ref / "predictions.json"):
        obs=records[row["case"]]
        assert obs["charges"]==row["charges"]
        obs["stages"]["terminal"]=row["decision"]
        obs["citations"]["terminal"]=row["citation"]
    seal(OUT / name / "observations.json",records)
    predict(name,records,ref)


def grade(name):
    verify()
    if name in PROSPECTIVE:
        for other in PROSPECTIVE:
            assert load(OUT / other / "FROZEN.json")["predictions_sha256"]==sha(OUT / other / "PREDICTIONS.json")
    folder=OUT / name
    assert load(folder / "FROZEN.json")["predictions_sha256"]==sha(folder / "PREDICTIONS.json")
    items=load(folder / "PREDICTIONS.json")
    rows=load(KIT / "inputs/cohort.json")
    scores={}
    for arm in rule.MODES:
        dest=folder / "scoring" / arm
        dest.mkdir(parents=True,exist_ok=True)
        values={r["case"]:r["arms"][arm]["decision"] for r in items}
        seal(dest / "predictions.json",[dict(case=r["case"],decision=values[r["case"]]) for r in rows])
        scores[arm]=grade_decisions(KIT,dest,rows,values)
    counts={arm:s["groups"] for arm,s in scores.items()}
    contrasts={arm:paired(rows,scores["control"],s) for arm,s in scores.items()}
    ablations={k:paired(rows,v,scores["full"]) for k,v in scores.items() if k!="full"}
    activations={arm:dict(Counter((r["arms"][arm]["rule"] or "unchanged") for r in items)) for arm in rule.MODES}
    calls=sum(len(r["charges"]) for r in items)
    tokens=sum(f["tokens"] for r in items for f in r["charges"])
    out=dict(groups=counts,paired_vs_control=contrasts,full_vs_removal=ablations,activations=activations,
        n=len(rows),calls=calls,tokens=tokens,actual_cost_cny=None,
        fresh_remote_calls=calls if name in PROSPECTIVE else 0,source_frozen_sha256=sha(folder / "FROZEN.json"))
    seal(folder / "SCORES.json",out)
    print(name,{arm:counts[arm]["all"]["official_text"]["joint"] for arm in rule.MODES},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    sub.add_parser("prepare")
    sub.add_parser("development").add_argument("draw",choices=DEVELOPMENT)
    l=sub.add_parser("live");l.add_argument("draw",choices=PROSPECTIVE);l.add_argument("--env",type=Path)
    sub.add_parser("score").add_argument("draw",choices=(*DEVELOPMENT,*PROSPECTIVE))
    args=p.parse_args()
    if args.stage=="live":live(args.draw,args.env)
    elif args.stage=="prepare":prepare()
    elif args.stage=="development":development(args.draw)
    else:grade(args.draw)
