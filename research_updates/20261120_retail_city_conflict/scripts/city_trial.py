"""Four paired native Retail agents, saved prefixes and independently sampled dialogues."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("COREX_CITY_ROOT",HERE.parents[1])).resolve()
PREV=Path(os.environ.get("COREX_ADDRESS_CODE",ROOT/"scripts/retail_pending_address_20261119")).resolve()
BASE=Path(os.environ.get("COREX_SCOPE_CODE",ROOT/"scripts/retail_scope_20261119")).resolve()
PARENT=Path(os.environ.get("CERI_RETAIL_PARENT",ROOT/"runs/tau2_retail_scope114_20261119_01")).resolve()
ORIGINAL=Path(os.environ.get("COREX_CITY_ORIGINAL",ROOT/"runs/tau2_retail_pending_address_20261120_01")).resolve()
OUT=Path(os.environ.get("COREX_CITY_OUT",ROOT/"runs/tau2_retail_city_conflict_20261120_01")).resolve()
sys.path[:0]=[str(HERE),str(PREV),str(BASE)]
import retail_trial as prior
from city_agent import ARMS,factory
from city_evidence import conflicts
native,store=prior.native,prior.store
GROUPS={"saved_validation":"fresh_validation","saved_test":"fresh_test","new_validation":"fresh_validation","new_test":"fresh_test"}
CODE=("city_agent.py","city_evidence.py","city_trial.py","test_cities.py","account.py")
PREFIX="research_updates/20261120_retail_city_conflict/"


def base_protocol():
    native.OUT=PARENT
    return native.plan()


def dependencies():
    return {n:store.sha(path) for n,path in {
        "parent_protocol":PARENT/"PROTOCOL.json","parent_memory":PARENT/"MEMORY.json",
        "scope":PREV/"scope.py","address_agent":PREV/"address_agent.py",
        "retail_trial":PREV/"retail_trial.py","native_evidence":BASE/"retail_evidence.py",
        "runner":BASE/"study.py","bank":BASE/"retail_bank.py"}.items()}


def prepare():
    import unittest
    import test_cities
    assert unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_cities)).wasSuccessful()
    parent=base_protocol()
    previous=store.read(ORIGINAL/"PROTOCOL.json")
    assert store.sha(ORIGINAL/"PROTOCOL.json")==store.read(ORIGINAL/"PROTOCOL_FROZEN.json")["sha256"]
    assert previous["collaborator"]==parent["peer"] and previous["official"]==parent["official"]
    cases={g:previous["cases"][p] for g,p in GROUPS.items()}
    assert len(set(cases["new_validation"]))==37 and len(set(cases["new_test"]))==40
    assert not set(cases["new_validation"])&set(cases["new_test"])
    p=dict(official=parent["official"],peer=parent["peer"],dependencies=dependencies(),
           code={n:store.sha(HERE/n) for n in CODE},cases=cases,arms=list(ARMS),known_design=["111"],
           original_seals={g:store.sha(ORIGINAL/p/"SEALED.json") for g,p in GROUPS.items() if g.startswith("saved")},
           original_protocol=store.sha(ORIGINAL/"PROTOCOL.json"),data=parent["data"],
           model=parent["model"],seed=parent["seed"],max_steps=parent["max_steps"],max_output=parent["max_output"],
           max_calls_per_role=parent["max_calls_per_role"],max_tokens_per_role=parent["max_tokens_per_role"],aggregate=parent["aggregate"],
           mechanism="At an unsent pending item or address write, link a customer's stated city and profile-destination reference to the same order, and to actual profile and order city receipts for that customer. Reopen the decision once if the stored values agree with each other and conflict with the stated city. A proposed address that already reconciles the conflict bypasses review. No private address, hidden task criteria, or city-specific rule is injected.",
           controls="Frozen peer; identical trigger+one general review; review with named customer claim and location; review with both customer and source-bound contradictory receipts. Same action space and caps. A review can ask, keep the action, change the action, or inspect another visible fact. The original confirmation policy remains in effect. A policy review is a new logical call. This study tests a written query rule rather than attributing its effect to learned skills.",
           design="Two earlier prefix cohorts of 37/40 plus independently sampled 37/40 official dialogues. In each saved cohort only the frozen peer's exact request-response ancestry is preloaded. Diverging continuations get new model calls. Fresh groups start with empty response banks. No sharing between cohorts. Distinct official samples=77; official test IDs have seen previous development.",
           primary="Judge strict success using all native database/dialogue conditions, keeping all scheduled cases. Promote only for strictly higher reward counts than peer and neutral on BOTH fresh cohorts after removing the single known design case 111. Require a separate net benefit over customer-only before attributing a reward gain to showing the conflicting profile receipt. Count failures, repeated questions, reviewed orders and successful address operations before the closing item change. Report known case and scheduled-denominator results irrespective of outcome; source binding is separately checked against the original message chain.",
           sharing="Only source coordinates, official order action names, hashed identifiers and aggregate/provider token metrics are released. Original conversations and provider replies are local.")
    store.save(OUT/"PROTOCOL.json",p)
    store.save(OUT/"PROTOCOL_FROZEN.json",{"sha256":store.sha(OUT/"PROTOCOL.json")})
    native.retail_bank.setup_db(OUT)
    print("registered",[(g,len(ids)) for g,ids in cases.items()],flush=True)


def plan(remote=False):
    p=store.read(OUT/"PROTOCOL.json")
    assert store.sha(OUT/"PROTOCOL.json")==store.read(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["dependencies"]==dependencies() and p["code"]=={n:store.sha(HERE/n) for n in CODE}
    if remote:
        raw=(OUT/"PROTOCOL.json").read_bytes()
        expect=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        assert store.read(OUT/"GITHUB_protocol.json")["checked_blobs"][PREFIX+"PROTOCOL.json"]==expect
    return p


def setup(group,offline):
    global GROUP,OFFLINE,SPEC
    GROUP,OFFLINE,SPEC=group,offline,plan()
    base=base_protocol()
    base["cohorts"]={**base["cohorts"],group:SPEC["cases"][group]}
    native.initialize(base,group,offline)
    native.OUT=OUT
    from tau2.registry import registry
    for mode in ARMS[1:]:
        def make(tools,domain_policy,llm,llm_args,_mode=mode,**_):
            return factory(_mode,tools,domain_policy,llm,llm_args)
        registry.register_agent_factory(make,"retail_scope_city_"+mode)


def arm(mode):
    return mode if mode=="peer" else "city_"+mode


def old_bank(case):
    old=ORIGINAL/GROUPS[GROUP]
    assert store.sha(old/"SEALED.json")==SPEC["original_seals"][GROUP]
    previous=old/"cases"/case/"peer"
    assert store.sha(previous/"RESULT.json")==store.read(old/"SEALED.json")["cases"][case+"/peer"]["sha256"]
    assert store.sha(previous/"CALLS.json")==store.read(previous/"RESULT.json")["calls_sha256"]
    chain="root"
    for c in store.read(previous/"CALLS.json"):
        key=c["slot"]
        assert c["parent"]==chain and key==native.evidence.digest([chain,c["role"],c["request"]])
        src=previous.parent/"bank"/key
        dst=OUT/GROUP/"cases"/case/"bank"/key
        dst.mkdir(parents=True,exist_ok=True)
        assert store.sha(src/"response.json")==c["response"]
        for name in ("request.json","response.json","DISPATCH.json"):
            if not (dst/name).exists():
                shutil.copyfile(src/name,dst/name)
            assert store.sha(src/name)==store.sha(dst/name)
        chain=native.evidence.digest([key,c["response"]])


def simulate(case):
    if GROUP.startswith("saved"):
        old_bank(case)
    folder=OUT/GROUP/"cases"/case
    others=sorted(ARMS[1:],key=lambda a:native.evidence.digest([GROUP,case,a]))
    with TemporaryDirectory(dir=OUT) as scratch:
        for mode in ("peer",*others):
            loc=folder/arm(mode)
            if (loc/"UNAVAILABLE.json").is_file():
                continue
            if not (loc/"RESULT.json").is_file():
                try:
                    native.episode(native.TASKS[case],arm(mode),Path(scratch))
                except RuntimeError:
                    ledger=loc/"API_LEDGER.json"
                    unknown=[q for q in store.read(ledger)["receipts"] if q.get("status") in ("UNKNOWN","IN_FLIGHT")] if ledger.is_file() else []
                    failed=[p.name for p in (folder/"bank").glob("*") if (p/"DISPATCH.json").is_file() and not (p/"response.json").is_file()]
                    if not unknown or not failed:
                        raise
                    store.save(loc/"UNAVAILABLE.json",dict(reason="unresolved_dispatch",slots=sorted(failed),ledger=store.sha(ledger)))
                    continue
            outcome=store.read(loc/"RESULT.json")
            assert outcome["conversation_sha256"]==store.sha(loc/"MESSAGES.json") and outcome["calls_sha256"]==store.sha(loc/"CALLS.json")
            if mode=="peer" and GROUP.startswith("saved"):
                original=ORIGINAL/GROUPS[GROUP]/"cases"/case/"peer"
                for name in ("MESSAGES","ACTIONS","CALLS","GRADE","RESULT"):
                    assert store.sha(loc/(name+".json"))==store.sha(original/(name+".json"))
    return case


def run(group,workers):
    spec=plan(True)
    cases=spec["cases"][group]
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(group,False)) as pool:
        futures=[pool.submit(simulate,case) for case in cases]
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%10==0 or i==len(cases):
                print(group,i,"/",len(cases),flush=True)
    records={}
    for c in cases:
        for m in ARMS:
            loc=OUT/group/"cases"/c/arm(m)
            result=loc/"RESULT.json" if (loc/"RESULT.json").is_file() else loc/"UNAVAILABLE.json"
            records[c+"/"+m]=dict(file=result.name,sha256=store.sha(result))
    store.save(OUT/group/"SEALED.json",records)


def replay(group):
    from native_recheck import offline_runtime
    expected=store.read(OUT/group/"SEALED.json")
    original_bank=native.retail_bank.Bank
    class Bank(original_bank):
        def __init__(self,root,*args):
            super().__init__(OUT,*args)
            assert self.replay
    with offline_runtime(), TemporaryDirectory(dir=OUT) as scratch, patch.object(native.retail_bank,"Bank",Bank):
        setup(group,True)
        native.OUT=Path(scratch)
        for ref,row in expected.items():
            case,m=ref.split("/")
            old=OUT/group/"cases"/case/arm(m)
            assert store.sha(old/row["file"])==row["sha256"]
            if row["file"]!="RESULT.json":
                continue
            native.episode(native.TASKS[case],arm(m),Path(scratch))
            dest=Path(scratch)/group/"cases"/case/arm(m)
            for n in ("RESULT","ACTIONS","CALLS","GRADE","MESSAGES"):
                assert store.sha(old/(n+".json"))==store.sha(dest/(n+".json")),(group,case,m,n)
    store.save(OUT/group/"REPLAYED.json",expected)
    print("offline native",group,len(expected),flush=True)


if __name__=="__main__":
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("stage",choices=("prepare","live","replay"))
    pa.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    pa.add_argument("--workers",type=int,choices=range(1,13),default=7)
    a=pa.parse_args()
    if a.stage=="prepare":
        prepare()
    else:
        for g in a.groups:
            if a.stage=="live":
                run(g,a.workers)
            else:
                # Registry factories are process-local; each cohort gets its own registry.
                if len(a.groups)==1:
                    replay(g)
                else:
                    import subprocess
                    subprocess.run([sys.executable,"-I","-B","-X","utf8",str(Path(__file__).resolve()),"replay","--groups",g],check=True)
