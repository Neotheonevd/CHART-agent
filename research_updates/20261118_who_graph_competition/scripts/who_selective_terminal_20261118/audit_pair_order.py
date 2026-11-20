"""Compare the serialized provider bodies after reversing the two candidate inputs."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"who_graph_competition_20261118"))
import study as s


def main():
    rows=s.verify(s.OUT)
    _,saved=s.frozen_plans(s.OUT)
    a=s.h.Archive()
    result=[]
    for row,plan in zip(rows,saved,strict=True):
        if plan["status"]!="request_ready":
            continue
        cid=row["case"]
        folder,public,seed,_,outcome_request=a.source(row)
        _,_,_,cards=s.native.bootstrap(cid,public,seed)
        nomination,reason,_,_=a.indexed.receive(row,a.indexed.request(row,public),cards)
        raw,_=a.reply(folder,"outcome",outcome_request)
        target=a.api.outcome(public,raw)
        candidate=dict(**nomination,reason=reason)
        bodies=[]
        for pair in ((seed,candidate),(candidate,seed)):
            packet=s.h.pair_read.build(public,target,*pair,row["public_sha256"],a.api.scope)
            request=a.reader_request(public,packet)
            body,reserve=a.prepare("reader",request)
            assert s.native.digest(body)==plan["request"] and reserve==plan["reserve"]
            bodies.append(json.dumps(body,ensure_ascii=False).encode("utf-8"))
        assert bodies[0]==bodies[1]
        result.append(dict(case=cid,request=plan["request"],serialized_sha256=hashlib.sha256(bodies[0]).hexdigest()))
    proof=dict(passed=True,n=len(result),same_serialized_bodies=len(result),cases=result,new_calls=0)
    s.save(s.OUT/"PAIR_ORDER_AUDIT.json",proof)
    print(json.dumps(dict(passed=True,same_serialized_bodies=len(result))))


if __name__=="__main__":
    main()
