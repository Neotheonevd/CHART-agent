"""Compare planning and delivery when they refer to the same registered instruction."""
from . import browser_responsibility as navigation
from . import action_transfers as transfer


ARMS=("phase_aware","protect_all_copies","no_copy_test","all_observed_attempts","parent")


def classify(reason):
    _,act=transfer.diagnostic(reason)
    if transfer.STOP.search(act):
        return "decision"
    return transfer.coordinator_phase(act)


def rank_owned(events,seed,include_unassessed=False):
    """The relaxed comparator requires an owned-action witness. It never needs a feedback-text ranking."""
    actor=seed.get("agent")
    if actor not in ("WebSurfer","Orchestrator"):
        return None
    pool=[e for e in events if include_unassessed or e.review is not None]
    if len(pool)<2:
        return None
    worker=actor=="WebSurfer"
    owned=[e.page.argument if worker else e.chain.payload for e in pool]
    documents=[text+"\n"+e.page.title if worker else text for text,e in zip(owned,pool)]
    issue=transfer.diagnostic(seed["reason"])[0]
    winner=navigation.retrieval.Index(documents).rank(issue)
    if winner is None:
        return None
    i=winner["index"]
    steps=[e.chain.reply if worker else e.chain.delivery for e in pool]
    cert=navigation.distinguishing.certify(owned,steps,i,issue)
    if not cert["passed"]:
        return None
    evidence=min((r["distinguishing"] for r in cert["rivals"]),key=lambda w:w["query_span"][0])
    return pool[i],steps[i],evidence["field_span"]


def propose(history,question,seed,current,include_unassessed=False):
    if not current:
        return None
    events=navigation.attempts(history)
    direct,_=navigation.direct_evidence(history,question,events)
    def unique(values):
        return values[0] if len({(v["agent"],v["step"]) for v in values})==1 else None
    pending=[v for v in direct if (v["topic"] or v["checked"]) and v["repair_step"] is None]
    if pending:
        return unique(pending)
    repeated=navigation.repeat_evidence(history,events,seed)
    if repeated:
        return unique(repeated)
    if current!={"agent":seed.get("agent"),"step":seed.get("step")}:
        return None
    hit=rank_owned(events,seed,include_unassessed)
    if not hit:
        return None
    episode,step,(l,r)=hit
    if seed["agent"]=="WebSurfer":
        offset=episode.page.action_span[0];side="worker"
    else:
        text=history[step]["content"]
        offset=len(text)-len(text.lstrip());side="planner"
    return navigation.candidate(history,episode,side,step,offset+l,offset+r,"ranked_feedback",
                                evidence_field="owned_action")


def same_instruction(history,current,candidate):
    if candidate is None or current is None or current["agent"]!=candidate["agent"] or candidate["kind"]!="ranked_feedback":
        return None
    shape=candidate["chain"]
    if (shape["kind"]!="delegation" or current["step"]==candidate["step"]
            or {current["step"],candidate["step"]}!={shape["source"],shape["delivery"]}):
        return None
    chain=transfer.planner_transfer(history,shape["source"])
    if chain is None or chain.shape()!=shape or chain.author!=current["agent"]:
        return None
    return dict(source=chain.source,delivery=chain.delivery,payload_sha256=shape["payload_sha256"],
                target_phase="decision" if candidate["step"]==chain.source else "dispatch")


def choose(history,seed,current,candidate,arm):
    if arm not in ARMS:
        raise ValueError("Unknown decision/delivery arm")
    if arm=="parent" or not candidate:
        return None,None
    copy=same_instruction(history,current,candidate)
    if not copy:
        return candidate,None
    diagnosis=classify(seed["reason"])
    proof={**copy,"diagnosed_phase":diagnosis}
    protect=arm=="protect_all_copies" or (arm in ("phase_aware","all_observed_attempts") and diagnosis!=copy["target_phase"])
    return (None if protect else candidate),{**proof,"veto":protect}
