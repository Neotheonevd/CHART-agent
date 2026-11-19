"""Validate disclosed pairwise effects, per-arm accounting and separate fresh versus reused provider returns."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def check(root):
    protocol=load(root/"PROTOCOL.json")
    assert sha(root/"PROTOCOL.json")==load(root/"PROTOCOL_FROZEN.json")["sha256"]
    tasks=[r["task"] for r in protocol["tasks"]]
    assert len(tasks)==len(set(tasks))==50
    archived_ids=set()
    fresh_ids=set()
    for study in protocol["studies"]:
        report=load(root/study/"RESULTS.json")
        ledger=load(root/study/"RECEIPTS_HASHED.json")
        assert sha(root/study/"RECEIPTS_HASHED.json")==report["receipts_sha256"]
        assert report["protocol"]==sha(root/"PROTOCOL.json")
        assert [r["task"] for r in report["per_task"]]==tasks
        keys={(r["task"],r["slot"]):r for r in ledger}
        assert len(keys)==len(ledger)
        used=set()
        for fee in ledger:
            assert fee["study"]==study and fee["status"]=="COMPLETE" and fee["model"]==protocol["model"]
            assert fee["usage"]["prompt_tokens"]+fee["usage"]["completion_tokens"]==fee["usage"]["total_tokens"]
            record_set=archived_ids if fee["source"]=="prior_native" else fresh_ids
            assert fee["response_id_sha256"] not in record_set
            record_set.add(fee["response_id_sha256"])
        for arm in protocol["arms"]:
            a=report["arms"][arm]
            counts=Counter()
            for row in report["per_task"]:
                d=row["arms"][arm]
                if d["reward"] is not None:
                    assert d["reward"]==d["db"]*d["communication"] and d["reward"] in (0,1)
                counts.update(scored=int(d["reward"] is not None),successes=int(d["reward"]==1),
                              db=int(d["db"]==1),communication=int(d["communication"]==1),triggered=int(bool(d["intervention"])))
                fees=[keys[row["task"],s] for s in d["used_slots"]]
                used.update((row["task"],s) for s in d["used_slots"])
                assert len(fees)==d["calls"] and sum(f["usage"]["total_tokens"] for f in fees)==d["tokens"]
                assert Counter(f["role"] for f in fees)==d["roles"]
                assert all(n<=protocol["role_caps"][role] for role,n in d["roles"].items())
                assert d["tokens"]<=protocol["token_cap"] and d["steps"]<=protocol["max_steps"]
                assert len(d["review_slots"])==int(bool(d["intervention"]))
                counts.update(logical_calls=d["calls"],logical_tokens=d["tokens"])
            assert all(a[k]==v for k,v in counts.items()) and a["scheduled"]==50
            if arm=="evidence":
                continue
            pair=report["full_vs"][arm]
            wins=[]; losses=[]; compared=0
            for row in report["per_task"]:
                x,y=[row["arms"][m]["reward"] for m in ("evidence",arm)]
                if x is None or y is None: continue
                compared+=1
                if x>y: wins.append(row["task"])
                if x<y: losses.append(row["task"])
            n=len(wins)+len(losses)
            p=min(1,2*sum(comb(n,j) for j in range(min(len(wins),len(losses))+1))/2**n)
            assert pair==dict(paired=compared,wins=wins,losses=losses,ties=compared-n,descriptive_two_sided_sign_p=p)
        assert used==set(keys)
        for src,total in report["physical"].items():
            batch=[r for r in ledger if r["source"]==src]
            assert len(batch)==total["calls"] and sum(r["usage"]["total_tokens"] for r in batch)==total["tokens"]
        print(study,{k:v["successes"] for k,v in report["arms"].items()},"fresh provider returns",report["physical"]["new"]["calls"])
    assert archived_ids.isdisjoint(fresh_ids)
    assert not any(r["source"]=="prior_native" for r in load(root/"fresh/RECEIPTS_HASHED.json"))
    print("Verified both complete studies;",len(fresh_ids),"new distinct returns and",len(archived_ids),"previous returns.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    check(parser.parse_args().root)
