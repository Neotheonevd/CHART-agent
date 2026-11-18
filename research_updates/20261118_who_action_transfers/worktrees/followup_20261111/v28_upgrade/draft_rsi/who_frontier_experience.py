"""Price an actual pending request using only material already displayed to that request."""
from fractions import Fraction
import json
import re


def words(text):
    return re.findall(r"[\w-]+",text.casefold())


def request_facts(req,initial,*,observe_grounding=True):
    stage=req.stage
    grounded=0
    if stage=="before":
        label=("unbound" if initial["unbound"] else "bound")+("_cross" if initial["transfer"] else "_local")
        chance=Fraction(1+int(initial["unbound"])+int(bool(initial["transfer"])),6)
    elif stage=="judge":
        payload=json.loads(req.body["messages"][-1]["content"])
        fact=payload["disputed_state"]
        query=" ".join(words(fact["search_term"]))
        if query and (len(query)>=4 or any(ch.isdigit() for ch in query)):
            steps=set()
            for group in payload["read_groups"].values():
                for item in group.values():
                    text=" "+" ".join(words(item["text"]))+" "
                    if " "+query+" " in text:
                        steps.add(item["step"])
            alt=payload["candidate_steps"]["alternative"]
            grounded=int(alt in steps)+int(fact["consumer_step"]!=alt and fact["consumer_step"] in steps)
        label=("none","one","two")[grounded] if observe_grounding else "unconditioned"
        chance=(Fraction(1,12),Fraction(1,3),Fraction(2,3))[grounded] if observe_grounding else Fraction(1,3)
    elif stage=="after":
        payload=json.loads(req.body["messages"][-1]["content"])
        receipt=payload.get("reader_receipt") or {}
        handoff=receipt.get("handoff",{}).get("status")
        confirmed=handoff in ("neutral_proposal","reselected","overwritten")
        label=("confirmed" if confirmed else "other") if observe_grounding else "unconditioned"
        chance=Fraction(3 if confirmed and observe_grounding else 2,4)
    else:
        label="independent"
        chance=Fraction(3,4)
    expected=(req.reserve+3)//4+{"before":8000,"judge":4500}.get(stage,0)
    remaining={"before":3,"judge":2}.get(stage,1)
    return dict(stage=stage,bucket=stage+"_"+label,prior=chance,nominal=expected,minimum_calls=remaining,
                grounded_endpoints=grounded)


class RemainingValue:
    def __init__(self):
        self.table={}

    def rate(self,feature,*,learn=True,cost_only=False):
        b=self.table.get(feature["bucket"],{}) if learn else {}
        value=(4*feature["prior"]+b.get("changes",0))/(4+b.get("observations",0))
        degree=4*feature["nominal"]
        cost=feature["nominal"]*Fraction(degree+b.get("actual",0),degree+b.get("nominal",0))
        return Fraction(1,1)/cost if cost_only else value/cost

    def teach(self,decisions,changed):
        """Each attended stage sees costs from that stage through completion. Censored jobs never teach."""
        remaining=0
        for features,used in reversed(decisions):
            remaining+=used
            v=self.table.setdefault(features["bucket"],dict(observations=0,changes=0,actual=0,nominal=0))
            v["observations"]+=1
            v["changes"]+=int(changed)
            v["actual"]+=remaining
            v["nominal"]+=features["nominal"]

    def export(self):
        return {k:dict(v) for k,v in self.table.items()}
