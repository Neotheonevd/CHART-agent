"""Our trace-only TRAIL-GAIA adapter for the released Sauron verifier (paper Appendix D.3)."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import sys

from sauron.adapters.common import EventBuilder
from sauron.core.bundle import TaskBundle
from sauron.env.trace import Trace


def data_at(parent):
    parent=Path(parent)
    sys.path.insert(0,str(parent/"scripts"))
    import front
    from indexed_portable import read
    p=front.protocol(parent)
    return front,p,read(parent/"TAXONOMY.json")


def as_recorded(value):
    if isinstance(value,str):
        return value
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))


def end_time(start,duration):
    match=re.fullmatch(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?",duration or "")
    if match is None:
        return start
    h,m,s=(float(v or 0) for v in match.groups())
    return start+timedelta(hours=h,minutes=m,seconds=s)


def convert(raw,allowed):
    """Use recorded I/O and identifiers only. Loader spans outside the public benchmark projection are skipped."""
    schedule=[]; eligible=set(allowed); roots=[]; status=Counter()
    def visit(span,parent,depth):
        sid=span["span_id"]
        items=span.get("child_spans") or []
        if sid not in eligible:
            for child in items:
                visit(child,parent,depth)
            return
        a=span.get("span_attributes") or {}
        kind=a["openinference.span.kind"]
        name=span["span_name"]
        start=datetime.fromisoformat(span["timestamp"].replace("Z","+00:00"))
        end=end_time(start,span.get("duration"))
        source_status=(span.get("status_code") or "").upper()
        meta=dict(span_id=sid,parent_span_id=parent,original_parent_span_id=span.get("parent_span_id"),
                  span_name=name,span_kind=kind,depth=depth,status=source_status)
        is_tool=kind=="TOOL"
        tool=a.get("tool.name") or name if is_tool else None
        def add(field,when,role,typ):
            present=field in a and a[field] is not None
            content=as_recorded(a[field]) if present else "[No "+field+" recorded for this span.]"
            status[kind+"_"+field+("_present" if present else "_missing")]+=1
            # A successful span completion can be recorded even when the tool returned no captured value.
            failed=(True if source_status=="ERROR" else False if present and source_status=="OK" else None)
            scheduled=dict(role=role,type_=typ,content=content,timestamp=when.isoformat(),
                extra={**meta,"field":field,"recorded":present},tool_name=tool,tool_call_id=sid if is_tool else None,
                is_error=failed if typ=="tool_result" else None)
            schedule.append((when,len(schedule),scheduled))
        if name=="CodeAgent.run" and kind=="AGENT" and parent is None:
            roots.append(a)
        add("input.value",start,"assistant" if is_tool else "user" if kind=="AGENT" and parent is None else "system",
            "tool_call" if is_tool else "message")
        for child in items:
            visit(child,sid,depth+1)
        add("output.value",end,"tool" if is_tool else "assistant","tool_result" if is_tool else "message")
    for span in raw["spans"]:
        visit(span,None,0)
    builder=EventBuilder()
    for _,_,entry in sorted(schedule,key=lambda x:(x[0],x[1])):
        builder.add(**entry)
    assert {e.extra["span_id"] for e in builder.events}==eligible
    trace=Trace(builder.events,source="trail-gaia-recorded")
    prompt=""; final=""
    for a in roots:
        task=a.get("input.value")
        if isinstance(task,str):
            try:
                task=json.loads(task)
            except ValueError:
                pass
        if not prompt and isinstance(task,dict) and isinstance(task.get("task"),str):
            prompt=task["task"]
        if not final and "output.value" in a and a["output.value"] is not None:
            final=as_recorded(a["output.value"])
    return trace,prompt,final,dict(status)


SUPPLEMENTS={
    "Language-only":"A model fabricates factual information in its language output.",
    "Incorrect Memory Usage":"The agent misuses, misremembers or fails to use relevant information already in its interaction history.",
}


def rubric(taxonomy):
    out={}
    for i,category in enumerate(taxonomy["categories"]):
        description=taxonomy["definitions"].get(category) or SUPPLEMENTS[category]
        text=("The recorded trace contains no error of TRAIL category '"+category+"'. Category definition: "+description+
              ". If violated, identify the actual occurrence in the recorded events. Cite a verified evidence atom with the event ID for each supported location. "
              "A later retelling, an absent return body, or a status shared by competing explanations alone does not locate a violation.")
        out["C%02d"%i]=(category,text)
    assert len(out)==21
    return out


def iter_task_bundles(root, parent, task_ids=None, limit=None, **unused):
    root=Path(root)
    front,p,tax=data_at(parent)
    criteria=rubric(tax)
    cases=[row for row in p["cases"] if task_ids is None or row["case"] in task_ids]
    for row in cases[:limit]:
        events=front.events_for(root,row)
        trace,prompt,final,_=convert(json.loads((root/(row["case"]+".json")).read_bytes()),[e["span_id"] for e in events])
        yield [TaskBundle(task_id=row["case"],benchmark="trail_gaia",prompt=prompt,final_response=final,
                          criterion_id=key,criterion_text=criterion,trace=trace,state=None,artifacts=None,
                          gold_label=None,tool_manifest=sorted({e.tool_name for e in trace.events if e.tool_name}))
               for key,(category,criterion) in criteria.items()]


def grounded_pairs(records,trace,tax):
    event_map={e.event_id:e.extra["span_id"] for e in trace.events if e.extra["recorded"]}
    calls=defaultdict(set)
    for e in trace.events:
        if e.tool_call_id and e.extra["recorded"]:
            calls[e.tool_call_id].add(e.extra["span_id"])
    criteria=rubric(tax)
    output=set(); flow=Counter(); proof=[]
    for cid,(category,_) in criteria.items():
        if cid not in records:
            flow["missing_criterion"]+=1
            continue
        doc=records[cid]
        verdict=doc["verdict"]
        assert verdict["criterion_id"]==cid
        flow["verdict_"+verdict["verdict"]]+=1
        if verdict["verdict"]!="not_awarded" or verdict.get("evidence_missing",False):
            continue
        cited=set(verdict["evidence_ids"])
        for atom in doc.get("evidence",[]):
            if atom["evidence_id"] not in cited or atom["verification_status"]!="verified":
                continue
            ids=atom["source_locator"].get("event_ids") or []
            if not isinstance(ids,list):
                ids=[]
            ids=ids+[atom["source_locator"].get("event_id")]
            spans={event_map[e] for e in ids if isinstance(e,str) and e in event_map}
            call=atom["source_locator"].get("tool_call_id")
            if isinstance(call,str):
                spans.update(calls.get(call,()))
            if spans:
                flow["cited_atoms_with_real_source"]+=1
                output.update((sid,category) for sid in spans)
                proof.append([cid,hashlib.sha256(atom["evidence_id"].encode()).hexdigest(),sorted(spans)])
    return sorted(output),dict(flow),proof
