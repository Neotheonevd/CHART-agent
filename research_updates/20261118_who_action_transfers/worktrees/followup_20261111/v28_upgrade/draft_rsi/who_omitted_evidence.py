"""Find a rival event omitted by the compressed proposer using independently addressable text."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import re

from .outcome_review import anchors


CORRECTION = re.compile(r"\b(?:wrong|incorrect|inaccurate|mistaken|contradicts?|mismatch|"
                        r"mistakenly|actually|correction|failed|error|exception|not found|could not find|"
                        r"cannot find|couldn['’]t find|does not match|not available|unable to)\b", re.I)
CONTEXTS = ("claim", "correction", "both")


def fingerprint(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def keyed(text):
    return {k:span for k,span in anchors(text).items()
            if 4<=span[1]-span[0]<=220 and len(k[1])>=4}


@dataclass(frozen=True)
class Witness:
    step: int
    start: int
    end: int
    sha256: str
    kind: str
    observer: int | None
    observation_start: int
    observation_end: int
    observation_sha256: str


def observations(history,reason):
    yield "claim",None,reason,0
    for i,event in enumerate(history):
        text=event["content"]
        for marker in CORRECTION.finditer(text):
            left=max(0,marker.start()-100)
            left=max(left,text.rfind("\n",left,marker.start())+1)
            right=min(len(text),marker.end()+170)
            line_end=text.find("\n",marker.end(),right)
            if line_end>=0:
                right=line_end
            yield "correction",i,text[left:right],left


def locate(history,seed,ordinary,expanded):
    """Only new source bytes count. A downstream objection cannot cite itself or a later turn."""
    added=expanded.get("additional_original_windows",[])
    if not added:
        return []
    visible=defaultdict(set)
    for e in ordinary["original_events"]:
        for q in e["excerpts"]:
            visible[e["step"]].update(keyed(q["text"]))
    for e in ordinary["terminal_observations"].values():
        visible[e["step"]].update(keyed(e["text"]))
    irrelevant=set(keyed(ordinary["task"]))|set(keyed(ordinary["reference_task_answer"]))
    refs=defaultdict(list)
    for kind,observer,text,offset in observations(history,seed["reason"]):
        for key,(l,r) in keyed(text).items():
            if key not in irrelevant:
                refs[key].append((kind,observer,l+offset,r+offset,fingerprint(text[l:r])))
    candidates=defaultdict(list)
    for chunk in added:
        i,off,raw=chunk["step"],chunk["offset"],chunk["text"]
        if i==seed["step"]:
            continue
        assert history[i]["content"][off:off+len(raw)]==raw
        for key,(l,r) in keyed(raw).items():
            if key in refs and key not in visible[i]:
                candidates[key].append((i,l+off,r+off,fingerprint(raw[l:r])))
    possible=defaultdict(set)
    for i,event in enumerate(history):
        for key in candidates.keys() & keyed(event["content"]).keys():
            possible[key].add(i)
    marks={}
    for key,locations in candidates.items():
        for kind,observer,l,r,receipt in refs[key]:
            earlier={i for i in possible[key] if observer is None or i<observer}
            if len(earlier)!=1:
                continue
            owner,=earlier
            for i,start,end,source_hash in locations:
                if i!=owner:
                    continue
                mark=Witness(i,start,end,source_hash,kind,observer,l,r,receipt)
                slot=(i,kind)
                rank=(key[0]!="literal",start-end,start,observer if observer is not None else -1,l)
                if slot not in marks or rank<marks[slot][0]:
                    marks[slot]=(rank,mark)
    return [mark for _,mark in sorted(marks.values(),key=lambda item:(item[1].step,item[1].kind))]


def group(marks):
    kinds={m.kind for m in marks}
    if len(kinds)==2:
        return "both"
    return next(iter(kinds),"none")


def learn(pairs):
    """Choose between real proposer contracts using only original-source corroboration."""
    votes={key:{"expanded":0,"compact":0} for key in CONTEXTS}
    for sample in pairs:
        key=sample["group"]
        if key=="none" or "budget_stop" in sample or sample["expanded"]==sample["compact"]:
            continue
        supported=set(sample["supported"])
        sides=[arm for arm in ("expanded","compact") if sample[arm] in supported]
        if len(sides)==1:
            votes[key][sides[0]]+=1
    return {k:{**row,"use_expansion":row["compact"]-row["expanded"]<2} for k,row in votes.items()}


def registerable(marks,candidate,receipt,sources,history):
    """Admit a rival when a real downstream observation and a validated directed read agree on its event."""
    if not receipt or receipt.get("direction")!="alternative" or receipt.get("relation") not in ("changed_input","own_decision"):
        return None
    if receipt.get("handoff",{}).get("status")=="preserved":
        return None
    anchor="producer" if receipt["relation"]=="changed_input" else "consumer"
    handle=receipt.get(anchor)
    source=sources.get(handle,{})
    quote=receipt.get(anchor+"_quote")
    if source.get("step")!=candidate or not isinstance(quote,str) or len(quote.strip())<4 or quote not in source["text"]:
        return None
    for m in marks:
        if (m.kind=="correction" and m.step==candidate and m.observer is not None and m.observer>candidate):
            phrase=history[candidate]["content"][m.start:m.end]
            if phrase.casefold() in quote.casefold() or quote.casefold() in phrase.casefold():
                return m
    return None
