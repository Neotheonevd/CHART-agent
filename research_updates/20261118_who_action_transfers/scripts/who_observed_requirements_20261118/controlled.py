"""Intervene on a single scope value in real, source-matched search templates without network access."""
from collections import Counter
import json
from urllib.parse import quote_plus

import observed_case as entry

nav=entry.nav
tr=nav.tr


def ledger(dest,instruction,rejected):
    reason="This returned an unrelated catalog entry." if rejected else "The requested catalog entry was obtained."
    flags=dict(is_request_satisfied=False,is_in_loop=rejected,is_progress_being_made=not rejected)
    data={k:dict(answer=v,reason=reason) for k,v in flags.items()}
    data.update(next_speaker={"answer":dest},instruction_or_question={"answer":instruction})
    return tr.LEDGER+"\n"+json.dumps(data,ensure_ascii=True)


def msg(role,text):
    return dict(role=role,content=text)


def search(arg,title,clicked=False):
    command=f"I clicked '{arg}'." if clicked else f"I typed '{arg}' into the browser search bar."
    # The synthetic recorded destination is inert. For a click it exposes the changed domain or title.
    host=nav.slots(title).get("host",("scope-fixture.invalid",None))[0] if clicked else "scope-fixture.invalid"
    path="/catalog" if clicked else "/search?q="+quote_plus(arg)
    return command+f"\n\nHere is a screenshot of [{title}](https://{host}{path})."


def history(order,arg,title,repair=None,redirect=False):
    following=repair[0] if repair else "Review the catalog evidence."
    h=[msg(tr.THOUGHT,ledger("WebSurfer",order,False)),msg("Orchestrator (-> WebSurfer)",order),
       msg(tr.THOUGHT,"Next speaker WebSurfer"),msg("WebSurfer",search(arg,title,redirect)),
       msg(tr.THOUGHT,ledger("WebSurfer",following,True))]
    if repair:
        h.extend([msg("Orchestrator (-> WebSurfer)",repair[0]),msg(tr.THOUGHT,"Next speaker WebSurfer"),
                  msg("WebSurfer",search(repair[1],repair[1])),msg(tr.THOUGHT,ledger("WebSurfer","Review the catalog evidence.",False))])
    return h


def replace_field(text,slot,replacement):
    expected,span=nav.slots(text)[slot]
    pattern=nav.YEAR if slot=="year" else nav.HOST
    parts=[]
    last=0
    for m in pattern.finditer(text):
        v=m[0] if slot=="year" else nav.clean_host(m[1])
        if v!=expected:
            continue
        l,r=m.span() if slot=="year" else m.span(1)
        parts.extend((text[last:l],replacement))
        last=r
    parts.append(text[last:])
    out="".join(parts)
    assert nav.slots(out)[slot][0]==replacement and span
    return out


def cases(events,case,phase):
    records=[]
    for e in events:
        if not e.page.echoed_search:
            continue
        order,arg=e.chain.payload,e.page.argument
        fields=nav.slots(order)
        args=nav.slots(arg)
        for slot in ("year","host"):
            if slot not in fields or slot not in args or fields[slot][0]!=args[slot][0]:
                continue
            original=fields[slot][0]
            alt=("2001" if original!="2001" else "2011") if slot=="year" else "alternate-scope.invalid"
            if alt==original:
                continue
            alt_order=replace_field(order,slot,alt)
            alt_arg=replace_field(arg,slot,alt)
            for expected_order,expected_arg,other_order,other_arg in ((order,arg,alt_order,alt_arg),(alt_order,alt_arg,order,arg)):
                variations=(
                    ("unchanged",expected_order,expected_arg,expected_arg,False,None,None,None),
                    ("planner_changed",other_order,other_arg,other_arg,False,None,"planner",1),
                    ("worker_changed",expected_order,other_arg,other_arg,False,None,"worker",3),
                    ("landing_changed",expected_order,expected_arg,other_arg,True,None,"after_action",None),
                    ("worker_then_repaired",expected_order,other_arg,other_arg,False,(expected_order,expected_arg),"worker",None))
                for arm,d,a,title,redirect,repair,owner,target in variations:
                    h=history(d,a,title,repair,redirect)
                    eps=nav.attempts(h)
                    assert len(eps)==1+int(repair is not None)
                    # Only the intervened coordinate is scored. Natural unrelated slots remain untouched.
                    offers,boundaries=nav.direct_evidence(h,expected_order,eps)
                    relevant=[f for f in boundaries if f["slot"]==slot and f["reply"]==3]
                    role=relevant[0]["side"] if len(relevant)==1 else None
                    selection=nav.choose(dict(direct=[v for v in offers if v["proof"]["slot"]==slot],ranked=None,repeated=[]),
                                         dict(agent="WebSurfer",step=0),{},"direct_only")
                    predicted=selection["step"] if selection else None
                    records.append(dict(case=case,phase=phase,template_reply=e.chain.reply,slot=slot,intervention=arm,
                        reversed_values=expected_order!=order,expected_owner=owner,returned_owner=role,
                        expected_step=target,returned_step=predicted,local_owner_match=role==owner,
                        unresolved_step_match=predicted==target,repair_detected=bool(relevant and relevant[0]["repair_step"] is not None),
                        generated_history_sha256=entry.native.digest(h)))
    return records


def summarize(records):
    def count(rows):
        return dict(n=len(rows),templates=len({(v["case"],v["template_reply"],v["slot"]) for v in rows}),
                    trajectories=len({v["case"] for v in rows}),
                    owner_correct=sum(r["local_owner_match"] for r in rows),final_correct=sum(r["unresolved_step_match"] for r in rows))
    return dict(all=count(records),by_intervention={k:count([r for r in records if r["intervention"]==k])
                for k in sorted({r["intervention"] for r in records})},
                by_phase={k:count([r for r in records if r["phase"]==k]) for k in ("calibration","evaluation")})
