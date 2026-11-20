"""Render public Who&When messages and meter each actual response on a single case path."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from v28_rsi.core import canonical, digest, reject_gold


TEMPLATE = Path(__file__).with_name("who_public_prompts.json")
NATIVE = ("before", "judge", "after")
PLAIN = ("indexed", "original")
STAGES = ("seed", *NATIVE, *PLAIN)
POST_CALLS = 3
POST_TOKENS = 200000


@lru_cache(maxsize=1)
def template():
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def public_messages(public, group, stage):
    reject_gold(public)
    if group not in ("Hand-Crafted", "Algorithm-Generated") or stage not in ("seed", *PLAIN):
        raise ValueError("Unknown Who&When group or presentation")
    if not isinstance(public.get("history"),list) or not public["history"]:
        raise ValueError("A nonempty public trajectory is required")
    field = "role" if group == "Hand-Crafted" else "name"
    lines = []
    for i,event in enumerate(public["history"]):
        if not isinstance(event,dict) or not isinstance(event.get("content"),str):
            raise ValueError("Invalid public event")
        prefix = "" if stage == "original" else f"[Step {i}] "
        lines.append(f"{prefix}{event.get(field,'Unknown Agent')}: {event['content']}")
    t = template()
    body = (t["before_question"] + public["question"] + t["before_reference"] + public["reference_task_answer"] +
            t["before_events"] + "\n".join(lines) + t["after_seed" if stage == "seed" else "after_plain"])
    return {"messages":[{"role":"system","content":t["system"]},{"role":"user","content":body}]}


def parse_plain(text, filename):
    """Apply the official exported-block grammar to this one diagnosis, including echoed block boundaries."""
    exported = "Prediction for "+filename+":\n"+text+"\n"
    result = None
    for block in re.finditer(r"Prediction for ([^:]+\.json):(.*?)(?=Prediction for|\Z)",exported,re.S):
        if block[1].strip() != filename:
            continue
        agent = re.search(r"Agent Name:\s*([\w_]+)",block[2],re.I)
        step = re.search(r"Step Number:\s*(\d+)",block[2],re.I)
        if agent and step:
            result = {"predicted_agent":agent[1],"predicted_step":step[1]}
    return result


@dataclass(frozen=True)
class Request:
    stage: str
    body: dict
    reserve: int
    key: str

    @classmethod
    def build(cls, stage, request):
        if stage not in STAGES:
            raise ValueError("Unknown request stage")
        messages=request["messages"]
        if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or set(m)!={"role","content"} or
                m["role"] not in ("user","assistant","system") or not isinstance(m["content"],str) for m in messages):
            raise ValueError("Expected plain-text chat messages")
        maximum=2048 if stage in NATIVE else 1024
        body=dict(model="deepseek-flash",messages=messages,max_tokens=maximum,stream=False,thinking={"type":"disabled"})
        if stage not in PLAIN:
            body["response_format"]={"type":"json_object"}
        if stage in NATIVE:
            body["temperature"]=0
        return cls(stage,body,len(canonical(messages).encode("utf8"))+256+maximum,digest(body))


class BudgetStop(Exception):
    """A proposed request could not be admitted. Nothing was dispatched for this slot."""


class UnresolvedExchange(Exception):
    """The provider transaction requires resolution before the case can continue."""


@dataclass(frozen=True)
class Reply:
    wire: dict
    raw_sha256: str
    content: str
    parsed: dict | None
    charge: dict


class Session:
    def __init__(self, exchange):
        self.exchange=exchange
        self.accepted=[]
        self.failed=None

    @property
    def post(self):
        return [r.charge for r in self.accepted if r.charge["stage"]!="seed"]

    def admits(self, req):
        if self.failed:
            raise UnresolvedExchange("A previous exchange is unresolved")
        seen=[r.charge["stage"] for r in self.accepted]
        if req.stage in seen or (req.stage == "seed") != (not seen):
            raise ValueError("A case has one initial diagnosis followed by distinct review slots")
        return req.stage == "seed" or (len(self.post)<POST_CALLS and sum(c["tokens"] for c in self.post)+req.reserve<=POST_TOKENS)

    def ask(self,req):
        if not self.admits(req):
            raise BudgetStop("Review would exceed the case reservation")
        self.failed=dict(request=req.key,reserve=req.reserve,stage=req.stage)
        raw=self.exchange(len(self.accepted),req)
        try:
            wire=json.loads(raw)
            total=wire["usage"]["total_tokens"]
            if type(total) is not int or total<0:
                raise ValueError("Invalid provider usage")
            self.failed["tokens"]=total
            if total>req.reserve or wire["model"] != req.body["model"] or not isinstance(wire["id"],str) or not wire["id"].strip():
                raise ValueError("Provider identity, model or usage mismatch")
            choice=wire["choices"][0]
            content=choice["message"]["content"]
            if not isinstance(content,str):
                raise ValueError("Provider did not return message text")
        except (IndexError,KeyError,TypeError,ValueError) as exc:
            raise UnresolvedExchange("Response envelope could not be verified") from exc
        obj=None
        if req.stage not in PLAIN:
            try:
                parsed=json.loads(content)
            except (ValueError,RecursionError):
                parsed=None
            if isinstance(parsed,dict):
                obj=parsed
        fingerprint=hashlib.sha256(raw).hexdigest()
        charge=dict(stage=req.stage,request=req.key,response=fingerprint,reserve=req.reserve,tokens=total)
        reply=Reply(wire,fingerprint,content,obj,charge)
        self.accepted.append(reply)
        self.failed=None
        return reply
