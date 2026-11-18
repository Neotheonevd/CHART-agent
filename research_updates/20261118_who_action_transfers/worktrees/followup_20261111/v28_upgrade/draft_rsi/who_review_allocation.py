"""Use source feasibility and observed returns to decide where a bounded review can help."""
from collections import Counter
from fractions import Fraction
import hashlib

from .outcome_review import anchors


def quotable(source):
    return isinstance(source,dict) and isinstance(source.get("text"),str) and len(source["text"].strip())>=4


def reader_exclusion(packet):
    pair=packet["candidate_steps"]
    incumbent,alt=pair["incumbent"],pair["alternative"]
    for group in packet["read_groups"].values():
        sources={**packet["common_sources"],**group}
        steps={v["step"] for v in sources.values() if quotable(v)}
        directed={v["step"] for v in group.values() if quotable(v)}
        if not {incumbent,alt}<=steps or not directed:
            continue
        for start in steps:
            for end in steps:
                if start>=end:
                    continue
                if (start==alt or end==alt) and directed.intersection((start,end)):
                    return None
                if start==incumbent and any(start<=i<=end for i in directed):
                    # An unchanged/bypassed input can reverse the direction of the producer.
                    return None
    return "no_source_supported_reader_path"


def final_exclusion(head,packet,receipt):
    pair=packet["candidate_steps"]
    available={v["step"] for v in packet["source_windows"].values() if quotable(v)}
    if not set(pair.values())<=available:
        return "missing_candidate_window"
    if head=="facts":
        if not receipt or receipt["direction"]!="alternative":
            return "reader_cannot_authorize_switch"
        if receipt.get("handoff",{}).get("status")=="preserved":
            return "preserved_handoff"
    return None


def actor(event):
    return event.get("name") or event.get("role") or "Unknown Agent"


def descriptors(public,seed,speaker):
    """Detect a cross-actor reference that is absent from the task, with original offsets on both turns."""
    step=seed["step"]
    history=public["history"]
    source=history[step]["content"]
    cand=anchors(source)
    excluded=set(anchors(public["question"]))|set(anchors(public["reference_task_answer"]))
    wanted={k for k in cand.keys()-excluded if k[0]=="literal" and 4<=cand[k][1]-cand[k][0]<=220}
    hits=[]
    for i in range(step+1,len(history)):
        if actor(history[i])==actor(history[step]):
            continue
        later=anchors(history[i]["content"])
        for key in wanted & later.keys():
            l,r=cand[key]
            a,z=later[key]
            hits.append((i,l,r,a,z))
    edge=None
    if hits:
        i,l,r,a,z=min(hits,key=lambda v:(v[0],v[1],v[3]))
        edge=dict(step=step,other=i,start=l,end=r,other_start=a,other_end=z,
                  source_sha256=hashlib.sha256(source[l:r].encode()).hexdigest(),
                  other_sha256=hashlib.sha256(history[i]["content"][a:z].encode()).hexdigest())
    return dict(unbound=seed["agent"]!=speaker,transfer=edge)


class Experience:
    """Count validated alternative evidence and actual expense. No correctness labels enter the updater."""
    def __init__(self):
        self.groups={}
        self.prices={}

    @staticmethod
    def key(features):
        return ("unbound" if features["unbound"] else "bound")+("_transfer" if features["transfer"] else "_single")

    def observe(self,features,observation):
        if not observation or not observation["before_reserve"] or observation["denied"]:
            return
        group=self.groups.setdefault(self.key(features),Counter())
        group["seen"]+=1
        group["verified"]+=bool(observation["alternative_evidence"])
        price=self.prices.setdefault(observation["route"],Counter())
        price["seen"]+=1
        price["used"]+=observation["post_tokens"]
        price["nominal"]+=self.nominal(observation["before_reserve"])

    @staticmethod
    def nominal(before_reserve):
        return 6000+(before_reserve+3)//4

    def priority(self,features,reserve,value_memory=True,price_memory=True,contract="expanded"):
        # Two observable reasons to revisit an attribution increase the starting probability.
        initial=Fraction(1+int(features["unbound"])+int(bool(features["transfer"])),4)
        g=self.groups.get(self.key(features),{})
        value=(initial*4+g.get("verified",0))/(4+g.get("seen",0)) if value_memory else initial
        nominal=self.nominal(reserve)
        price=self.prices.get(contract,{})
        # The variable pre-read estimate is scaled by the history of expansion. The fixed Reader cost
        # remains so costly and inexpensive inputs are not rescaled by a common constant.
        if price_memory:
            ratio=Fraction(24000+price.get("used",0),24000+price.get("nominal",0))
            cost=6000+(nominal-6000)*ratio
        else:
            cost=nominal
        return value/cost

    def export(self):
        return dict(groups={k:dict(v) for k,v in self.groups.items()},prices={k:dict(v) for k,v in self.prices.items()})
