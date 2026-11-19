"""Compare independent first-turn draws with identical request bytes before any Retail rule can run."""
from hashlib import sha256
import json

import run_pair as run


def answer(response):
    assert len(response["choices"])==1
    choice=response["choices"][0]
    msg=choice["message"]
    tools=[]
    for t in msg.get("tool_calls") or []:
        function=t["function"]
        arguments=function["arguments"]
        try:
            arguments=json.loads(arguments)
        except (ValueError,TypeError):
            pass
        tools.append(dict(name=function["name"],arguments=arguments))
    return dict(content=msg.get("content"),tool_calls=tools,finish_reason=choice.get("finish_reason"))


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def check():
    settings=run.verify()
    rows=[]
    for i,task in enumerate(settings["sample"]):
        sets=[]
        for arm,agent in run.ARMS.items():
            slot=run.OUT/arm/"full40"/agent/f"{i:03d}"/"sdk"/"001"
            req,resp=run.read(slot/"request.json"),run.read(slot/"response.json")
            sets.append((req,resp))
        ((a,x),(b,y))=sets
        assert a["role"]==b["role"]=="user" and x["id"]!=y["id"]
        pair=dict(task=task,same_request=a["request_sha256"]==b["request_sha256"],
                  first_response_equal=answer(x)==answer(y),same_fingerprint=x.get("system_fingerprint")==y.get("system_fingerprint"),
                  native_request=a["request_sha256"],verification_request=b["request_sha256"],
                  native_visible_response_sha=digest(answer(x)),verification_visible_response_sha=digest(answer(y)))
        rows.append(pair)
    stats=dict(shared_first_request=sum(r["same_request"] for r in rows),
               distinct_initial_user_response_on_shared_request=sum(r["same_request"] and not r["first_response_equal"] for r in rows),
               distinct_fingerprint=sum(not r["same_fingerprint"] for r in rows))
    run.save(run.OUT/"FIRST_REPLY.json",dict(cases=len(rows),**stats,per_task=rows))
    print(stats)


if __name__=="__main__":
    check()
