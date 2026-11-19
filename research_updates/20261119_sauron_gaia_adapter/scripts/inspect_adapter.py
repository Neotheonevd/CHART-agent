"""Exercise the original Sauron API over all GAIA traces without reading annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert digest(json.loads(path.read_bytes()))==digest(value),path.name
    else:
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")


def author_source(author,registry):
    ids=json.loads(Path(registry).read_bytes())
    assert ids["repo"]=="rsanayei/Sauron" and ids["commit"]=="4b65f4e4b13735966c05bad86cf8c94e4243b9a0"
    files={p:h for p,h in ids["files"].items() if p.startswith("src/sauron/") and p.endswith(".py")}
    assert set(files)=={x.relative_to(author).as_posix() for x in (author/"src/sauron").rglob("*.py")}
    for p,h in files.items():
        data=(author/p).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==h,p
    sys.path.insert(0,str(author/"src"))
    return ids["commit"],len(files)


def inspect(args):
    revision,n=author_source(args.author,args.registry)
    from gaia_adapter import data_at,iter_task_bundles,rubric,grounded_pairs
    from sauron.verifier.tools import toolset
    from sauron.cli import cmd_run
    from sauron.config import RunConfig
    front,p,tax=data_at(args.parent)
    allowed={"trace_search","trace_get_event","trace_get_event_text","trace_window","trace_tool_calls","trace_ordering","trace_span_tree",
             "evidence_propose","evidence_list","finalize"}
    cases={}; totals=Counter()
    for group,row in zip(iter_task_bundles(args.traces,args.parent),p["cases"],strict=True):
        lead=group[0]; trace=lead.trace
        assert all(b.trace is trace and b.state is None and b.artifacts is None and b.gold_label is None for b in group)
        assert [b.criterion_id for b in group]==list(rubric(tax)) and lead.task_id==row["case"]
        verified={e["span_id"] for e in front.events_for(args.traces,row)}
        tree=trace.span_tree(limit=len(verified)+1)
        assert {r["span_id"] for r in tree}==verified
        fields=[]; count=Counter()
        for e in trace.events:
            assert trace.get_event(e.event_id)["event_id"]==e.event_id
            body="".join(trace.get_event_text(e.event_id,start,90000)["content"] for start in range(0,len(e.content),90000))
            assert body==e.content
            if e.type=="tool_call":
                out=trace.result_for_call(e.tool_call_id)
                assert out and out["tool_call_id"]==e.tool_call_id and out["extra"]["span_id"]==e.extra["span_id"]
                count["linked_tool_pairs"]+=1
            count["events"]+=1
            count[e.extra["span_kind"]+"_"+e.extra["field"]+("_recorded" if e.extra["recorded"] else "_missing")]+=1
            fields.append([e.event_id,e.extra,e.type,e.role,e.tool_call_id,e.is_error,digest(e.content)])
        assert len(trace.events)==2*len(verified)
        offered={s["function"]["name"] for s in toolset(lead,False)}
        assert offered<=allowed
        count.update(criteria=len(group),spans=len(verified),task_source_present=int(bool(lead.prompt)),
                     final_source_present=int(bool(lead.final_response)))
        witness=next(e for e in trace.events if e.extra["recorded"])
        key=group[0].criterion_id
        atom=dict(evidence_id="a0",verification_status="verified",source_locator={"event_ids":[witness.event_id]})
        verdict=dict(criterion_id=key,verdict="not_awarded",evidence_ids=["a0"])
        def found(decision,evidence):
            return grounded_pairs({key:dict(verdict=decision,evidence=evidence)},trace,tax)[0]
        assert found(verdict,[atom])==[(witness.extra["span_id"],tax["categories"][0])]
        assert not found(verdict,[{**atom,"verification_status":"rejected"}])
        assert not found({**verdict,"evidence_ids":[]},[atom])
        assert not found({**verdict,"verdict":"awarded"},[atom])
        assert not found({**verdict,"evidence_missing":True},[atom])
        count["citation_semantic_checks"]+=5
        cases[row["case"]]=dict(count,coordinate_hash=digest(fields),tools=sorted(offered))
        totals.update(count)
    dry=cmd_run(RunConfig(model="deepseek-flash",planner_model="deepseek-flash",checker_model="deepseek-flash",
                 autoplan="static",reasoning_effort="none",planner_effort="none",checker_effort="none",
                 concurrency="legacy",parallel_checks=1,cluster_workers=1),name="sauron_gaia_adapter_check",
            adapter="gaia_adapter:iter_task_bundles",adapter_kwargs={"root":str(args.traces),"parent":str(args.parent)},
            out_dir=args.work/"dry_run",dry_run=True)
    assert dry["n_tasks"]==len(cases)==117
    report=dict(author_revision=revision,verified_author_files=n,traces=len(cases),dry_run_tasks=dry["n_tasks"],
                counts=dict(totals),case_evidence=cases)
    write(args.work/"ADAPTER_CHECK.json",report)
    print("verified native author interface",len(cases),dict(totals),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("author","registry","parent","traces","work"):
        cli.add_argument("--"+f,required=True,type=Path)
    inspect(cli.parse_args())
