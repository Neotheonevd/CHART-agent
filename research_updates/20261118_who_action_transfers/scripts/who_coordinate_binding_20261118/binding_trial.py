"""Run a final speaker/step validation and budgeted recovery through the original source registrar."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_decision_delivery_20261118"))
import trial as parent
from selective_worktree_rules import coordinate_binding as policy
from v28_rsi._vendor.corex_anchor_v2 import norm_name

B,entry,sha,load,save=parent.B,parent.entry,parent.sha,parent.load,parent.save
prior_file=HERE.parent/"who_independent_nomination_20261118/study.py"
spec=importlib.util.spec_from_file_location("binding_plain_archive",prior_file)
nom=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=nom
spec.loader.exec_module(nom)
OUT=B.PROJECT/"runs/who_coordinate_binding184_20261118_01"


def pins():
    paths=[Path(__file__),prior_file,Path(policy.__file__),Path(parent.__file__),
           Path(policy.independent_nomination.__file__),Path(policy.distinguishing_actions.__file__),
           B.WORKTREE/"tests/test_coordinate_binding.py"]
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in paths}


def pin_inputs():
    inputs={n:sha(parent.OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json","AUDIT.json","DONE.json")}
    for name,folder in nom.SOURCE.items():
        for n in ("COHORT.json","PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS_FROZEN.json"):
            inputs[name+"/"+n]=sha(folder/n)
    return inputs


def prepare():
    assert len(parent.verify())==184
    assert load(parent.OUT/"AUDIT.json")["predictions_sha256"]==sha(parent.OUT/"PREDICTIONS.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(code=pins(),inputs=pin_inputs(),cohort=sha(entry.p.COHORT),n=184,arms=list(policy.ARMS),
        primary="Compare full final validation against the frozen 78/184 candidate across every public case. "
                "Both who and when must match under the official parser. Measure local-only and independent-only "
                "arms, require corroboration, preserve reported step with its observed speaker, and recover a bound seed.",
        mechanism="Retain every already registered final pair. For a missing answer or mismatched speaker, compare "
                  "the owner at the reported step with the action singled out among the diagnosed actor's turns. "
                  "For a specifically length-truncated response only, two complete JSON fields and a complete first "
                  "diagnostic sentence may offer evidence; neither coordinate is silently shifted. Register accepted "
                  "changes against source characters and the producer of the nominated event. Abstain on unresolved pairs.",
        allocation="After the original runtime, open the numbered and then the original-format independent response "
                   "only for an unbound output and only if its full admission reservation fits the existing "
                   "3 post-seed calls and 200000 post-seed tokens per case. The initial request is separately counted. "
                   "All comparison arms share the charged observations in the matched comparison. Also independently "
                   "re-run a deployable local-only policy using exactly the original per-case charges.",
        exposure="Seven missing or physically incompatible outputs were identified using original speaker records only. "
                 "This is a reused public development cohort. Official attribution labels do not enter validation, "
                 "candidate selection or allocation. Freeze all outputs and check independent entry before scoring.",
        provider="Archived DeepSeek replies, zero new network requests. Median spend cannot be inferred from logical tokens."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    p=load(OUT/"PROTOCOL.json")
    assert load(OUT/"PROTOCOL_FROZEN.json")["sha256"]==sha(OUT/"PROTOCOL.json")
    assert p["code"]==pins() and p["inputs"]==pin_inputs() and p["cohort"]==sha(entry.p.COHORT)
    return parent.verify()


def registry(public):
    return {i:dict(recorded_speaker=norm_name(e.get("name") or e.get("role") or "unknown"))
            for i,e in enumerate(public["history"])}


class Evidence:
    def __init__(self, archive):
        self.archive=archive
        self.plain={}

    def wire(self, row, seed, fee):
        if seed:
            return None
        journal=Path(self.archive.seeds[row["case"]]["journal"])
        record,=load(journal)["receipts"]
        file=journal.parent/record["wire_response_file"]
        assert fee["response"]==sha(file)==record["response_sha256"]
        return policy.prefix(load(file))

    def read(self, row, public, cards, prior_charges):
        acquired=[]
        seen=[]
        options=[]
        for view in ("indexed","original"):
            if len(prior_charges)+len(acquired)>=3:
                seen.append(dict(view=view,status="call_limit"))
                continue
            if view not in self.plain:
                self.plain[view]=nom.PlainArchive(view)
            archive=self.plain[view]
            request=archive.request(row,public)
            if not nom.fits(prior_charges+acquired,request[1]):
                seen.append(dict(view=view,status="reservation_limit",reserve=request[1]))
                continue
            cand,reason,status,charge=archive.receive(row,request,cards)
            assert charge["request"]==request[2] and charge["tokens"]<=charge["reserve"]
            acquired.append(charge)
            proposal=(policy.offer(public["history"],cards,cand["step"],policy.transfers.diagnostic(reason)[0],
                                  view,require_witness=False) if cand else None)
            if proposal:
                assert (proposal["agent"],proposal["step"])==(cand["agent"],cand["step"])
            options.append(proposal)
            seen.append(dict(view=view,status=status,proposal=clean(proposal),request=charge["request"]))
        return options,acquired,seen


def clean(offer):
    if not offer:
        return None
    return {k:v for k,v in offer.items() if k!="reason"}


def decide(row,public,seed,base,charge,cost,source,arms):
    entry.native.reject_gold(public)
    entry.native.reject_gold(seed)
    case=row["case"]
    cards=registry(public)
    status=policy.describe(base,cards)
    history=public["history"]
    result={a:dict(decision=base,citation=None,status="parent") for a in arms}
    if status=="bound" or all(a in ("parent","frozen76") for a in arms):
        return result,[],dict(initial=status)
    partial=source.wire(row,seed,cost)
    views=policy.local(history,cards,seed or partial)
    plain,added,reads=(source.read(row,public,cards,charge) if any(a not in policy.LOCAL_ARMS for a in arms) else ([],[],[]))
    registered={}
    for arm in arms:
        if arm in ("parent","frozen76"):
            continue
        offer=policy.choose(arm,views,plain)
        if not offer:
            result[arm]=dict(decision=None,citation=None,status="unresolved")
            continue
        coord={k:offer[k] for k in ("agent","step")}
        assert policy.bound(coord,cards)
        key=entry.native.digest(clean(offer))
        if key not in registered:
            # A missing seed has no incumbent to invent. Bootstrap the source registrar with the actual,
            # newly supported nomination and its observed rationale. No original record is overwritten.
            original=seed or {**coord,"reason":offer["reason"]}
            bound,raw,_,card=entry.native.bootstrap(case,public,original)
            assert card[coord["step"]]["recorded_speaker"]==coord["agent"]
            value,reg,ref=nom.commit(bound,raw,coord,offer["action"],offer["reason"])
            if value:
                assert value==coord and ref["sha256"]==offer["source_sha256"]
            registered[key]=dict(decision=value,citation=ref,status=reg)
        result[arm]=registered[key]
    return result,added,dict(initial=status,partial_fields_used=bool(partial),
                local={k:clean(v) for k,v in views.items()},independent=reads)


def run_case(row,public,seed,cost,folder,transport,source,arm="full"):
    if arm=="frozen76":
        base=entry.parent.run_case(row["case"],public,seed,folder,transport)["decision"]
        return dict(decision=base,citation=None,status="parent"),[]
    base=parent.run_case(row["case"],public,seed,folder,transport)["decision"]
    results,added,_=decide(row,public,seed,base,transport.charges,cost,source,[arm])
    return results[arm],added


def execute(audit):
    rows=verify()
    prior=load(parent.OUT/"PREDICTIONS.json")
    if audit:
        assert all(sha(OUT/n)==h for n,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
        frozen=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    records=[]
    with ExitStack() as guards,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for key in ("connect","connect_ex"):
            guards.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline assurance")))
        archive=B.Archive()
        source=Evidence(archive)
        separate=Evidence(archive) if audit else None
        for i,(row,old) in enumerate(zip(rows,prior,strict=True)):
            case=row["case"]
            assert old["case"]==case
            public,seed,cost=archive.seed(row)
            entry.p.shown_to_seed(row,public,archive.seeds[case])
            transport=entry.p.Gate(archive,case,False)
            v76=entry.parent.run_case(case,public,seed,Path(scratch)/case,transport)["decision"]
            base=parent.decide(case,public,seed,v76,["phase_aware"])["phase_aware"]["decision"]
            assert base==old["arms"]["phase_aware"]["decision"] and v76==old["base"]
            assert transport.charges==old["charges"] and cost==old["seed_charge"]
            answers,added,proof=decide(row,public,seed,base,transport.charges,cost,source,policy.ARMS)
            answers["frozen76"]["decision"]=v76
            post=transport.charges+added
            assert len(post)<=3 and sum(v["tokens"] for v in post)<=200000
            record=dict(case=case,phase=row["phase"],group=row["group"],base=base,arms=answers,proof=proof,
                        seed_charge=cost,charges=transport.charges,additional=added)
            if audit:
                assert record==frozen[i],case
                if seed:
                    _,_,_,original=entry.native.bootstrap(case,public,seed)
                    assert {k:v["recorded_speaker"] for k,v in original.items()}=={k:v["recorded_speaker"] for k,v in registry(public).items()}
                for arm in ("full","local_only"):
                    gate=entry.p.Gate(archive,case,False)
                    val,fees=run_case(row,public,seed,cost,Path(scratch)/(case+arm),gate,separate,arm)
                    assert val==answers[arm] and gate.charges==transport.charges
                    assert fees==(added if arm=="full" else [])
            records.append(record)
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PREDICTIONS.json","PROTOCOL.json")})
        print("Sealed 184 complete policy comparisons.")
        return
    old_calls=sum(1+len(r["charges"]) for r in records)
    old_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in records)
    extra=[c for r in records for c in r["additional"]]
    report=dict(passed=True,n=len(records),exact_parent_ledgers=184,independent_entries={"full":184,"local_only":184},
        initial_states=dict(Counter(r["proof"]["initial"] for r in records)),
        partial_usable=sum(r["proof"].get("partial_fields_used",False) for r in records),
        independent_status=dict(Counter(v["status"] for r in records for v in r["proof"].get("independent",[]))),
        added_calls=len(extra),added_tokens=sum(c["tokens"] for c in extra),local_calls=old_calls,local_tokens=old_tokens,
        logical_calls=old_calls+len(extra),logical_tokens=old_tokens+sum(c["tokens"] for c in extra),
        physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None,
        predictions_sha256=sha(OUT/"PREDICTIONS.json"),protocol_sha256=sha(OUT/"PROTOCOL.json"))
    save(OUT/"AUDIT.json",report)
    print(json.dumps(report))


def grade():
    rows=verify()
    assert all(sha(OUT/n)==h for n,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["independent_entries"]=={"full":184,"local_only":184} and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    sys.path.insert(0,str(HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    records=load(OUT/"PREDICTIONS.json")
    data,_,_,pin,summary=official.benchmark(OUT,rows,records,policy.ARMS,"full","frozen76")
    for item in load(parent.OUT/"SCORES.json")["per_case"]:
        assert all(data[item["case"]]["arms"]["parent"][k]==item["arms"]["phase_aware"][k] for k in ("actor","step","joint"))
    for name,g in summary.items():
        items=[r for r in data.values() if name in ("all",r["phase"],r["group"])]
        g["vs_frozen76"]=g.pop("vs_parent")
        g["vs_parent"]={a:official.pairs(items,a,"parent") for a in policy.ARMS if a!="parent"}
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=pin,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print(json.dumps(dict(arms=summary["all"]["arms"],paired=summary["all"]["primary_vs"]["parent"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase=="prepare":
        prepare()
    elif phase=="score":
        grade()
    else:
        execute(phase=="audit")
