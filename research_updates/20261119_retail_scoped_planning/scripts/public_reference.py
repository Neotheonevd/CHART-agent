"""Verify the author's full 114x4 public Nablo trajectories, then re-index the predeclared Retail subsets."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import urllib.request

from study import OUT,plan,store

REPO="kargarisaac/tau2-retail-nablo-react-trajectories"
REVISION="f14b4793c7570a452ab9c479e90b77338f542490"
BASE="https://huggingface.co"
NAME="trajectories/deepseek-v4-flash_nablo-react_retail_base114x4.json"
DEST=OUT/"external/nablo"


def get(url):
    request=urllib.request.Request(url,headers={"User-Agent":"CoREx-benchmark-repro/1.0"})
    with urllib.request.urlopen(request,timeout=120) as response:
        return response.read()


def acquire():
    DEST.mkdir(parents=True,exist_ok=True)
    pinned=DEST/"REVISION.json"
    if not pinned.exists():
        store.save(pinned,dict(revision=REVISION))
    rev=store.read(pinned)["revision"]
    assert rev==REVISION
    url=BASE+"/datasets/"+REPO+"/resolve/"+rev+"/"
    checks=get(url+"SHA256SUMS")
    hashes={b.lstrip("*./"):a for a,b in (line.split(None,1) for line in checks.decode().splitlines() if line.strip())}
    for n in ("submission.json",NAME):
        path=DEST/n
        if not path.exists():
            data=get(url+n)
            assert hashlib.sha256(data).hexdigest()==hashes[n]
            path.parent.mkdir(exist_ok=True,parents=True)
            temp=path.with_suffix(".download")
            temp.write_bytes(data)
            temp.replace(path)
        assert store.sha(path)==hashes[n]
    store.save(DEST/"SOURCE.json",dict(repo=REPO,revision=rev,sha256=hashes,manifest_sha256=hashlib.sha256(checks).hexdigest()))
    print("verified",rev,[(n,(DEST/n).stat().st_size) for n in ("submission.json",NAME)],flush=True)


def normalize(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"))


def grade_reference():
    source=store.read(DEST/"SOURCE.json")
    assert all(store.sha(DEST/n)==source["sha256"][n] for n in ("submission.json",NAME))
    p=plan(); package=store.read(DEST/NAME);meta=store.read(DEST/"submission.json")
    tasks=store.read(store.OFFICIAL/"data/tau2/domains/retail/tasks.json")
    original={t["id"]:t for t in tasks}
    archived={t["id"]:t for t in package["tasks"]}
    assert set(original)==set(archived) and len(archived)==114
    task_pins={k:dict(source=hashlib.sha256(normalize(v).encode()).hexdigest(),official=hashlib.sha256(normalize(original[k]).encode()).hexdigest())
               for k,v in archived.items()}
    # Tau's Results exporter may emit optional/default fields absent from the raw official JSON.
    store.setup()
    from tau2.data_model.tasks import Task
    for k,v in archived.items():
        assert Task.model_validate(v).model_dump(mode="json")==Task.model_validate(original[k]).model_dump(mode="json"),k
    cases={}
    for sim in package["simulations"]:
        case=sim["task_id"]
        trial=sim["trial"]
        assert case in original and trial not in cases.setdefault(case,{})
        reward=sim["reward_info"]["reward"]
        cases[case][trial]=dict(success=abs(reward-1)<=1e-6,reward=reward,end=sim["termination_reason"])
    assert set(cases)==set(original) and {len(v) for v in cases.values()}=={4}
    official=meta["results"]["retail"]
    subset={"base114":list(original),"official_test40":p["cohorts"]["test_A"],"validation37":p["cohorts"]["validation"],"fit37":p["cohorts"]["fit"]}
    scores={}
    for name,ids in subset.items():
        good=[sum(r["success"] for r in cases[k].values()) for k in ids]
        scores[name]={"tasks":len(ids),"strict_across_trials":sum(good),
            "pass_pow":{str(k):sum(comb(n,k)/comb(4,k) for n in good)/len(ids) for k in range(1,5)}}
    for k in range(1,5):
        assert abs(100*scores["base114"]["pass_pow"][str(k)]-official["pass_"+str(k)])<0.006
    out=dict(source=source,card=BASE+"/datasets/"+REPO+"/blob/"+source["revision"]+"/README.md",
        task_object_exact_after_official_parse=True,task_hashes=task_pins,subsets=scores,case_trials=cases,
        public_protocol="Nablo custom PydanticAI ReAct; DeepSeek V4 Flash agent in thinking mode, Flash non-thinking customer and Flash NL judge; four public trials on v1.0.1, base114. The present protocol turns thinking off and follows the collaborator's matched official runtime. The numbers on common tasks are descriptive external references, not a matched-method superiority test.")
    store.save(OUT/"PUBLIC_REFERENCE.json",out)
    print({k:(v["strict_across_trials"],v["tasks"],v["pass_pow"]) for k,v in scores.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("acquire","score"))
    args=parser.parse_args()
    if args.stage=="acquire":
        acquire()
    else:
        from native_recheck import offline_runtime
        with offline_runtime():
            grade_reference()
