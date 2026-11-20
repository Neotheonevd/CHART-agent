"""Audit the shared native results or generate independent Retail validation and test dialogues."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(release):
    protocol=read(release/"PROTOCOL.json")
    raw=(release/"PROTOCOL.json").read_bytes()
    root="research_updates/20261120_retail_city_conflict/"
    register=read(release/"REGISTRATION.json")
    for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json",*("scripts/"+n for n in protocol["code"])):
        contents=(release/name).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(contents)).encode()+b"\0"+contents).hexdigest()==register["checked_blobs"][root+name]
    assert hashlib.sha256(raw).hexdigest()==read(release/"PROTOCOL_FROZEN.json")["sha256"]
    return protocol


def check(release):
    p=verified(release)
    scores=read(release/"RESULTS.json")
    cases=read(release/"CASES.json")
    ledger=read(release/"RECEIPTS.json")
    frozen=read(release/"FROZEN.json")
    assert frozen["protocol"]==file_hash(release/"PROTOCOL.json")
    assert set(cases)==set(scores["groups"])==set(p["cases"])
    for g,ids in p["cases"].items():
        seal=release/g/"SEALED.json"
        assert file_hash(seal)==frozen["groups"][g]==scores["independent_native"][g]
        assert set(cases[g])==set(ids)
        assert set(read(seal))=={c+"/"+m for c in ids for m in p["arms"]}
        for m in p["arms"]:
            summary=scores["groups"][g][m]
            rows=[cases[g][c][m] for c in ids]
            assert len(rows)==summary["scheduled"] and sum(not r["unavailable"] for r in rows)==summary["scored"]
            assert sum(r["success"] for r in rows)==summary["success"]
            assert sum(cases[g][c][m]["success"] for c in ids if c not in p["known_design"])==summary["excluding_design"]
            assert summary["activated"]==[c for c in ids if cases[g][c][m]["reviews"]]
            assert summary["wins_vs_peer"]==[c for c in ids if cases[g][c][m]["success"] and not cases[g][c]["peer"]["success"]]
            assert summary["losses_vs_peer"]==[c for c in ids if not cases[g][c][m]["success"] and cases[g][c]["peer"]["success"]]
            for field in ("reviews","questions","duplicate_questions","logical_calls","logical_tokens"):
                local_key={"logical_calls":"calls","logical_tokens":"tokens"}.get(field,field)
                assert summary[field]==sum(r.get(local_key,0) for r in rows)
            assert summary["destination_before_item"]==sum(q["destination_before_item"] for r in rows for q in r["events"])
            for r in rows:
                if not r["unavailable"]:
                    assert r["success"]==(abs(r["reward"]-1)<=1e-6)
                for q in r["events"]:
                    assert max(q["customer"],q["profile"],q["order"])<q["at"]
    physical=Counter()
    ids=set()
    for key,r in ledger.items():
        assert key==r["group"]+"/"+r["case"]+"/"+r["slot"]
        assert r["case"] in cases[r["group"]]
        if r["status"]!="complete":
            assert r["status"]=="unknown"
            physical["unknown"]+=1
            continue
        assert r["id_hash"] not in ids
        ids.add(r["id_hash"])
        assert r["tokens"]==r["prompt"]+r["completion"]
        physical[r["origin"]+"_complete"]+=1
        for k in ("prompt","completion","tokens"):
            physical[r["origin"]+"_"+k]+=r[k]
    assert dict(physical)==scores["unique_physical"]
    print("Verified",sum(len(r) for r in cases.values()),"paired episodes across",len(p["arms"]),"arms")


def main(a):
    release=a.release.resolve()
    if a.stage=="check":
        check(release)
        return
    if not all((a.parent,a.address,a.inputs,a.work)):
        raise ValueError("Supply --parent --address --inputs and --work for a new native run")
    p=verified(release)
    work=a.work.resolve()
    for path in (release,a.parent.resolve(),a.address.resolve(),a.inputs.resolve()):
        if work==path or work.is_relative_to(path):
            raise ValueError("Choose a separate work directory")
    work.mkdir(exist_ok=True,parents=True)
    for source,dest in (("PROTOCOL.json","PROTOCOL.json"),("PROTOCOL_FROZEN.json","PROTOCOL_FROZEN.json"),
                        ("REGISTRATION.json","GITHUB_protocol.json")):
        raw=(release/source).read_bytes()
        if (work/dest).exists():
            assert (work/dest).read_bytes()==raw
        else:
            (work/dest).write_bytes(raw)
    os.environ.update(COREX_CITY_OUT=str(work),COREX_CITY_ROOT=str(work),COREX_SCOPE_CODE=str(a.parent.resolve()/"scripts"),
        CERI_RETAIL_PARENT_SCRIPTS=str(a.parent.resolve()/"scripts"),CERI_RETAIL_PARENT=str(a.parent.resolve()),
        COREX_RETAIL_SCOPE_OUT=str(a.parent.resolve()),COREX_RETAIL_INPUT=str(a.inputs.resolve()),
        COREX_RETAIL_OUT=str(work),COREX_ADDRESS_CODE=str(a.address.resolve()/"scripts"))
    if a.settings:
        os.environ["COREX_ENV_FILE"]=str(a.settings.resolve())
    sys.path.insert(0,str(release/"scripts"))
    import city_trial as native
    native.plan(True)
    if a.stage=="init":
        print("Registered official sample, four controller versions and parent memory verified")
    elif a.stage in ("live","replay"):
        if a.stage=="live":
            native.native.retail_bank.setup_db(work)
        for group in ("new_validation","new_test"):
            subprocess.run([sys.executable,"-I","-B","-X","utf8",str(release/"scripts/city_trial.py"),
                            a.stage,"--groups",group,"--workers",str(a.workers)],check=True)
    else:
        scores={}
        for g in ("new_validation","new_test"):
            manifest=read(work/g/"SEALED.json")
            assert manifest==read(work/g/"REPLAYED.json")
            scores[g]={}
            for m in p["arms"]:
                n=0
                for c in p["cases"][g]:
                    saved=manifest[c+"/"+m]
                    loc=work/g/"cases"/c/native.arm(m)/saved["file"]
                    assert file_hash(loc)==saved["sha256"]
                    if saved["file"]=="RESULT.json":
                        n+=read(loc)["success"]
                scores[g][m]=dict(success=n,scheduled=len(p["cases"][g]))
        native.store.save(work/"INDEPENDENT_SCORES.json",scores)
        print(json.dumps(scores))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("check","init","live","replay","score"))
    cli.add_argument("--release",type=Path,default=Path(__file__).resolve().parents[1])
    for field in ("parent","address","inputs","work","settings"):
        cli.add_argument("--"+field,type=Path)
    cli.add_argument("--workers",type=int,choices=range(1,13),default=6)
    main(cli.parse_args())
