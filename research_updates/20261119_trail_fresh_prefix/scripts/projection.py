"""Build a candidate's numbered evidence directly from the first six fresh native responses."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import claims
import evidence
import native_methods as native
from indexed_portable import read

RENDER=evidence.public_renderer(HERE/"native_methods.py")


def payload(path):
    return json.loads(read(path)["messages"][1]["content"])


def pairs(report):
    return sorted({(e["location"],e["category"]) for e in report["errors"]})


@dataclass
class Source:
    events: list
    raw: dict
    catalogue: list
    lookup: dict
    floor: list
    intervals: list
    leads: list
    edges: list
    compared: dict
    visible: dict
    initial: dict


def sources(folder,events,raw):
    by_id={e["span_id"]:e for e in events}
    catalogue=native.catalog_for(events)
    assert catalogue==payload(folder/"shared_draft/call_00/REQUEST.json")["span_catalogue"]
    initial={}
    coordinates={}
    width=max(220,min(1450,57000//len(events)))
    for item in catalogue:
        span=item["span"]
        text=by_id[span]["content"]
        for q in item["evidence"]:
            h,quote=q["id"],q["text"]
            kind=h.rsplit("_",1)[1]
            if kind=="tail":
                start=len(text)-len(quote)
            elif kind=="signal":
                hits=list(native.SIGNAL.finditer(text))
                start=max(0,hits[len(hits)//2].start()-width//10)
            else:
                assert kind in ("all","head")
                start=0
            assert text[start:start+len(quote)]==quote
            initial[h]=span,quote
            coordinates[h]=span,start,quote
    initial_errors=native.pack_candidates(read(folder/"shared_draft/call_00/RESULT.json"),"errors",initial,native.MAX_RECORDS)
    handles={d["id"]:d["evidence_handle"] for d in initial_errors}
    local=read(folder/"shared_local/PROCESS.json")
    for q in local["reads"]:
        span,start,quote=q["span"],q["offset"],q["quote"]
        assert by_id[span]["content"][start:start+len(quote)]==quote
        coordinates[q["id"]]=span,start,quote
    for edit in local["edits"]:
        assert edit["op"] in ("add","relabel")
        handles[edit["id"]]=edit["handle"]
    fifth=payload(folder/"full/call_00/REQUEST.json")
    excerpts={x["evidence_handle"]:x for x in fifth["local_report_sources"]}
    lookup=initial.copy()
    floor=[]; intervals=[]
    for d,h in zip(fifth["draft"],handles.values(),strict=True):
        span,start,quote=coordinates[h]
        ref=excerpts[d["evidence_handle"]]
        assert d["location"]==ref["span"]==span and ref["quote_excerpt"]==quote[:400]
        lookup[d["evidence_handle"]]=span,quote
        if len(quote.strip())>=4:
            floor.append(dict(d,evidence=quote))
            intervals.append([start,start+len(ref["quote_excerpt"])])
    expert=read(folder/"full/call_00/RESULT.json")
    leads=native.pack_candidates(expert,"additional_candidates",lookup,8)
    edges=[dict(e,id=f"e{i}") for i,e in enumerate(native.semantic_edges(expert,lookup))]
    sixth=payload(folder/"full/call_01/REQUEST.json")
    assert leads==sixth["expert_candidates"] and edges==sixth["error_relations"]
    return Source(events,raw,catalogue,lookup,floor,intervals,leads,edges,read(folder/"full/call_01/RESULT.json"),
                  evidence.admitted(events,catalogue,[],native.SIGNAL),initial)


def ordered_reads(s,policy):
    _,reads=native.reader(s.compared,{e["span_id"]:e for e in s.events},s.lookup,policy,relations=s.edges)
    return reads


def descriptor(s,reads,tax):
    nodes,ends,atoms,ids=evidence.project(s.events,s.raw,s.catalogue,reads,RENDER,native.SIGNAL)
    def nominations(records):
        return [dict(node=ids[r["location"]],category=r["category"]) for r in records]
    packet=dict(**tax,nodes=nodes,observed_task_and_submission=ends,draft=nominations(s.floor),earlier_suggestions=nominations(s.leads))
    return claims.prior.policy.descriptor(dict(packet=packet,atoms=atoms,floor={"errors":s.floor}),s.events)


def public_reads(events,reads):
    index={e["span_id"]:i for i,e in enumerate(events)}
    return [[index[r["span"]],r["offset"],r["offset"]+len(r["quote"]),r["kind"]+"|"+r["mode"],bool(r["novel"])] for r in reads]


def read_feedback(s,reads,observations,actions):
    used={i for a in actions for i in [a["at"],*a["supports"]]}
    def supported(query):
        span=query["span"]
        for i in used:
            atom=observations[i]
            if span!=atom["span"]:
                continue
            lo=max(query["offset"],atom["start"])
            hi=min(query["offset"]+len(query["quote"]),atom["end"])
            if hi-lo<12:
                continue
            text=s.events[atom["node"]]["content"]
            unseen=sum(1 for k in range(lo,hi) if not text[k].isspace()
                       and all(k<a or k>=b for a,b in s.visible[span]))
            if unseen>=12:
                return True
        return False
    return [{"key":q["kind"]+"|"+q["mode"],"used_novel_source":bool(q["novel"] and supported(q))} for q in reads]


def advance(policy,feedback):
    updated={k:list(v) for k,v in policy.items()}
    for r in feedback:
        cell=updated.setdefault(r["key"],[0,0])
        cell[0]+=int(r["used_novel_source"]); cell[1]+=1
    return updated


def peer_edits(s,reads,answer,categories):
    positions={e["span_id"]:i for i,e in enumerate(s.events)}
    indexed={r["id"]:i for i,r in enumerate(reads)}
    edits=[]
    for edit in native.entries(answer,"edits")[:native.MAX_RECORDS]:
        if not isinstance(edit,dict):
            continue
        h=edit.get("evidence_handle")
        original=s.lookup.get(h) if isinstance(h,str) else None
        if original:
            h=next((r["id"] for r in reads if original[0]==r["span"] and original[1] in r["quote"]),h)
        j=indexed.get(h) if isinstance(h,str) else None
        category=edit.get("category"); where=edit.get("location"); witness=edit.get("relation_witness")
        edits.append([edit.get("op")=="add",isinstance(edit.get("reason"),str) and bool(edit["reason"].strip()),j,
            positions.get(where) if isinstance(where,str) else None, categories.index(category) if category in categories else None,
            indexed.get(witness,-1) if isinstance(witness,str) else -1])
    return {"edits":edits,"reads":public_reads(s.events,reads),
            "required":[indexed.get(r.get("paired_with")) for r in reads],"capacity":native.MAX_RECORDS}


def restore_peer(edits,draft,events,categories):
    occupied=set(map(tuple,draft))
    for add,reason,j,node,cat,witness in edits["edits"]:
        if j is None:
            continue
        span=edits["reads"][j][0]
        required=edits["required"][j]
        if add and reason and node==span and cat is not None and (required is None or witness==required) and len(occupied)<edits["capacity"]:
            occupied.add((events[span]["span_id"],categories[cat]))
    return sorted(occupied)
