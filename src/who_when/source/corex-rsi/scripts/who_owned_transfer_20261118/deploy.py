"""Selective review with a two-view nominee and one distinguishing owned-action certificate."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_transfer_retrieval_20261118"))
import experiment as x
from selective_worktree_rules import distinguishing_actions as cert


def encoded_offsets(raw):
    """Map each character of a JSON string value to its exact range in the source ledger."""
    decoded=json.loads(raw)
    bounds=[1]
    i=1
    while i<len(raw)-1:
        if raw[i]!="\\":
            i+=1
        elif raw[i+1]!="u":
            i+=2
        else:
            code=int(raw[i+2:i+6],16)
            i+=6
            if 0xD800<=code<=0xDBFF and raw[i:i+2]=="\\u" and 0xDC00<=int(raw[i+2:i+6],16)<=0xDFFF:
                i+=6
        bounds.append(i)
    if len(bounds)!=len(decoded)+1:
        raise ValueError("Ambiguous decoded-to-original ledger span")
    return decoded,bounds


def original_span(history, episode, step, span):
    chain=episode.chain
    text=history[step]["content"]
    a,b=span
    if chain.kind=="delegation" and step==chain.source:
        left,right=chain.span
        decoded,bounds=encoded_offsets(text[left:right])
        assert decoded.strip()==episode.own
        offset=len(decoded)-len(decoded.lstrip())
        start,end=left+bounds[offset+a],left+bounds[offset+b]
        assert json.loads('"'+text[start:end]+'"')==episode.own[a:b]
        return start,end
    offset=0
    if chain.kind=="execution" and step==chain.source:
        offset=chain.span[0]
    elif chain.kind=="execution" and step==chain.reply:
        match=x.p.rule.RESULT.match(text)
        assert match
        suffix=text[match.end():]
        offset=match.end()+len(suffix)-len(suffix.lstrip())
    elif chain.kind=="delegation" and step==chain.delivery:
        offset=len(text)-len(text.lstrip())
    assert text[offset:offset+len(episode.own)]==episode.own
    return offset+a,offset+b


def run_case(cid, public, seed, folder, transport):
    base=x.p.entry.parent.run_case(cid,public,seed,folder,transport)
    result=dict(decision=base["decision"],status="parent",citation=None,certificate=None)
    if not seed or not base["decision"] or base["decision"]!={k:seed[k] for k in ("agent","step")}:
        return result
    history=public["history"]
    groups=x.observed(public)
    family,offers=x.rule.offers(history,groups,seed)
    selected=x.rule.select("fixed_agreement",family,offers,None)
    if not selected or selected["step"]==seed["step"]:
        return result
    episodes=groups[seed["agent"],family]
    winner,=[i for i,e in enumerate(episodes) if e.chain.shape()==selected["chain"]]
    ep=episodes[winner]
    dispatched=family=="delegation_author" and selected["step"]==ep.chain.delivery
    steps=[e.chain.delivery if dispatched else e.step for e in episodes]
    assert steps[winner]==selected["step"]
    issue,_=x.p.rule.diagnostic(seed["reason"])
    owned=cert.certify([e.own for e in episodes],steps,winner,issue)
    result["certificate"]=owned
    if not owned["passed"]:
        return result
    # Prefer a term that separates more of the competing operations. Keep all per-rival proofs.
    witnesses=[r["distinguishing"] for r in owned["rivals"]]
    support={}
    for w in witnesses:
        support[w["term"]]=support.get(w["term"],0)+1
    best=min(witnesses,key=lambda w:(-support[w["term"]],w["query_span"][0],w["field_span"][0]))
    step=selected["step"]
    left,right=original_span(history,ep,step,best["field_span"])
    if right-left>220:
        result["status"]="support_span_exceeds_registration_limit"
        return result
    text=history[step]["content"]
    start=max(0,left-min(50,220-(right-left)))
    end=min(len(text),start+220)
    assert start<=left<right<=end
    choice={**selected,"action":dict(start=start,end=end,kind="distinguishing_owned_action")}
    decision,status,citation=x.p.entry.commit(cid,public,seed,choice)
    if decision:
        result.update(decision=decision,citation=dict(**citation,distinguishing_span=[left,right],
                      raw_term_sha256=cert.digest(text[left:right]),term_sha256=best["term"]))
    result["status"]=status
    return result
