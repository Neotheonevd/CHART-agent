"""Resolve impossible actor/step pairs by competing the two coordinates against original events."""
import json
import re

from . import action_transfers as transfers
from . import distinguishing_actions
from . import independent_nomination
from . import transfer_retrieval


ARMS=("full","local_only","independent_only","require_agreement","step_owner","restore_seed","parent","frozen76")
LOCAL_ARMS={"local_only","step_owner","restore_seed","parent","frozen76"}


def prefix(wire):
    """Use complete fields only when a length-limited response ended inside its rationale string."""
    if len(wire.get("choices",[]))!=1:
        return None
    choice=wire["choices"][0]
    text=choice.get("message",{}).get("content")
    if choice.get("finish_reason")!="length" or not isinstance(text,str):
        return None
    try:
        json.loads(text)
        return None
    except json.JSONDecodeError as error:
        if not error.msg.startswith("Unterminated string"):
            return None
        stop=error.pos
    before=text[:stop]
    cut=re.search(r',\s*"reason"\s*:\s*\Z',before)
    if not cut:
        return None
    try:
        fields=json.loads(before[:cut.start()]+"}",object_pairs_hook=transfers.unique_object)
        if set(fields)!={"agent","step"} or type(fields["step"]) is not int or not isinstance(fields["agent"],str):
            return None
        raw=re.match(r'"((?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[\da-fA-F]{4})){1,1500})',text[stop:])
        if not raw:
            return None
        reason=json.loads('"'+raw[1]+'"')
        sentence=re.search(r"[.!?](?=\s|$)",reason)
        if not sentence:
            return None
        return {**fields,"reason":reason[:sentence.end()]}
    except (ValueError, TypeError):
        return None


def bound(coord, cards):
    return bool(coord and type(coord.get("step")) is int and coord["step"] in cards
                and cards[coord["step"]]["recorded_speaker"]==coord.get("agent"))


def describe(coord,cards):
    if not coord:
        return "missing"
    return "bound" if bound(coord,cards) else "speaker_conflict"


def named_actor(reason,cards):
    labels={v["recorded_speaker"] for v in cards.values()}
    matches=[]
    for actor in labels:
        terms=[re.escape(t) for t in re.split(r"[_\s-]+",actor) if t]
        m=re.search(r"(?<!\w)"+r"[_\s-]+".join(terms)+r"(?!\w)",reason,re.I) if terms else None
        if m and m.start()<110:
            matches.append((m.start(),-len(m[0]),actor))
    return min(matches)[2] if matches else None


def offer(history,cards,step,reason,origin,witness=None,require_witness=True):
    if step not in cards or not reason:
        return None
    source=history[step]["content"]
    if witness is None:
        witness=independent_nomination.witness(source,reason)
    supported=bool(witness)
    if not witness:
        text=source.lstrip()
        start=len(source)-len(text)
        if require_witness or not text:
            return None
        witness=dict(start=start,end=start+min(180,len(text)),kind="recorded_event")
    l,r=witness["start"],witness["end"]
    if not 0<=l<r<=len(source) or r-l>220:
        return None
    return dict(agent=cards[step]["recorded_speaker"],step=step,action=witness,reason=reason,
                origin=origin,supported=supported,source_sha256=transfers.digest(source[l:r]))


def ranked(history,cards,actor,reason):
    steps=[s for s,c in cards.items() if c["recorded_speaker"]==actor]
    texts=[history[s]["content"] for s in steps]
    if len(steps)==1:
        return offer(history,cards,steps[0],reason,"reason_within_actor")
    hit=transfer_retrieval.Index(texts).rank(reason)
    if not hit:
        return None
    i=hit["index"]
    cert=distinguishing_actions.certify(texts,steps,i,reason)
    if not cert["passed"]:
        return None
    marks=[r["distinguishing"] for r in cert["rivals"]]
    l,r=min(marks,key=lambda e:e["query_span"][0])["field_span"]
    return offer(history,cards,steps[i],reason,"reason_within_actor",
                 dict(start=l,end=r,kind="distinguishing_term"))


def local(history,cards,seed):
    none=dict(local=None,step_owner=None,restored=None)
    if not seed or seed.get("step") not in cards:
        return none
    reason=transfers.diagnostic(seed.get("reason",""))[0]
    if not reason:
        return none
    step=seed["step"]
    raw=offer(history,cards,step,reason,"recorded_step_owner",require_witness=False)
    restored=raw if bound(seed,cards) else None
    named=named_actor(reason,cards)
    if restored and restored["supported"]:
        best=restored
    elif raw and raw["supported"] and named==raw["agent"]:
        best=raw
    else:
        best=ranked(history,cards,named or seed.get("agent"),reason)
    return dict(local=best,step_owner=raw,restored=restored)


def coordinate(value):
    return (value["agent"],value["step"]) if value else None


def choose(arm,views,plain):
    if arm not in ARMS:
        raise ValueError("Unknown binding policy")
    if arm in ("parent","frozen76"):
        return None
    if arm in ("local_only","step_owner","restore_seed"):
        return views[{"local_only":"local","step_owner":"step_owner","restore_seed":"restored"}[arm]]
    remote=[v for v in plain if v is not None]
    local_choice=views["local"]
    if arm=="independent_only":
        choices=remote
    else:
        choices=remote+([local_choice] if local_choice else [])
    support={}
    for value in choices:
        support.setdefault(coordinate(value),[]).append(value)
    corroborated=[group for group in support.values() if len(group)>=2 and any(v["supported"] for v in group)]
    if len(corroborated)==1:
        return next(v for v in corroborated[0] if v["supported"])
    if arm=="require_agreement":
        return None
    if local_choice and arm=="full":
        return local_choice
    if len(support)==1:
        return next((v for v in choices if v["supported"]),None)
    return None
