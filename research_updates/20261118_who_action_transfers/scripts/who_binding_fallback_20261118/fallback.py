"""Keep a source-supported revision, then recover the recorded speaker of a still-proposed event."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_coordinate_binding_20261118"))
import binding_trial as b

ARMS=("supported_then_project","early_repair","one_read","projection_only","no_projection","parent","frozen76")


def step_projection(row,public,seed,base):
    cards=b.registry(public)
    if not base or type(base.get("step")) is not int or base["step"] not in cards:
        return None
    i=base["step"]
    source=public["history"][i]["content"]
    actor=cards[i]["recorded_speaker"]
    if not source.strip():
        return None
    reason=seed.get("reason","") if seed else ""
    reason=b.policy.transfers.diagnostic(reason)[0] or "The reported event has an identifiable original speaker."
    offer=b.policy.offer(public["history"],cards,i,reason,"reported_step_after_abstention",require_witness=False)
    if not offer:
        return None
    coordinate=dict(agent=actor,step=i)
    original=seed or {**coordinate,"reason":reason}
    bound,history,_,actual=b.entry.native.bootstrap(row["case"],public,original)
    assert actual[i]["recorded_speaker"]==actor
    # The quote locates the event. This projection alone cannot validate the proposed step.
    value,status,cite=b.nom.commit(bound,history,coordinate,offer["action"],reason)
    if value is None:
        return None
    assert value==coordinate and cite["sha256"]==offer["source_sha256"]
    return dict(decision=value,citation=cite,status=status)


class OneView:
    def __init__(self,source):
        self.source=source

    def wire(self,row,seed,cost):
        return self.source.wire(row,seed,cost)

    def read(self,row,public,cards,prior):
        if len(prior)>=3:
            return [],[],[]
        if "indexed" not in self.source.plain:
            self.source.plain["indexed"]=b.nom.PlainArchive("indexed")
        reader=self.source.plain["indexed"]
        request=reader.request(row,public)
        if not b.nom.fits(prior,request[1]):
            return [],[],[]
        cand,reason,status,charge=reader.receive(row,request,cards)
        proposed=(b.policy.offer(public["history"],cards,cand["step"],b.policy.transfers.diagnostic(reason)[0],
                                 "indexed",require_witness=False) if cand else None)
        if proposed:
            assert (proposed["agent"],proposed["step"])==(cand["agent"],cand["step"])
        return [proposed],[charge],[dict(view="indexed",status=status)]


def decide(row,public,seed,base,charges,fee,source,arm):
    if arm not in ARMS:
        raise ValueError("Unknown final binding policy.")
    registration=b.registry(public)
    state=b.policy.describe(base,registration)
    unchanged=dict(decision=base,citation=None,status="parent")
    if arm in ("parent","frozen76") or state=="bound":
        return unchanged,[],"retained"
    if arm=="projection_only":
        answer=step_projection(row,public,seed,base)
        return answer or dict(decision=None,citation=None,status="unresolved"),[],"project_known_step"
    compact=arm in ("early_repair","one_read")
    if compact and state=="speaker_conflict":
        submitted="local_only"
    elif compact and state=="missing" and b.policy.bound(seed,registration):
        # A prior reviewer can fail after a valid initial attribution. Preserve it only with textual support.
        local=b.policy.local(public["history"],registration,seed)["restored"]
        submitted="restore_seed" if local and local["supported"] else "full"
    else:
        submitted="full"
    reader=OneView(source) if arm=="one_read" else source
    answers,extra,_=b.decide(row,public,seed,base,charges,fee,reader,[submitted])
    answer=answers[submitted]
    route=submitted
    if arm!="no_projection" and answer["decision"] is None and state=="speaker_conflict":
        projected=step_projection(row,public,seed,base)
        if projected:
            answer=projected
            route+="_then_original_speaker"
    return answer,extra,route


def run_case(row,public,seed,fee,folder,transport,source,arm="early_repair"):
    if arm=="frozen76":
        base=b.entry.parent.run_case(row["case"],public,seed,folder,transport)["decision"]
    else:
        base=b.parent.run_case(row["case"],public,seed,folder,transport)["decision"]
    return decide(row,public,seed,base,transport.charges,fee,source,arm)
