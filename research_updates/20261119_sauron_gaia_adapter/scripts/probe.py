"""Run the released Sauron verifier against a fixed DeepSeek endpoint on one registered GAIA trace."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from inspect_adapter import author_source,digest,write

TOOLS={"trace_search","trace_get_event","trace_get_event_text","trace_window","trace_tool_calls","trace_ordering",
       "trace_span_tree","evidence_propose","evidence_list","finalize","finalize_criterion"}
ENDPOINT="https://api.deepseek.com/chat/completions"


class StopTransport(BaseException):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


class Response(io.BytesIO):
    headers={}


def save_atomic(path,data):
    tmp=path.with_suffix(".writing")
    tmp.write_bytes(data)
    os.replace(tmp,path)


class Journal:
    def __init__(self,folder,limits,replay):
        self.folder=folder
        self.limits=limits
        self.replay=replay
        self.calls=0
        self.tokens=0
        self.within_seven=True
        self.audit=[]
        self.lock=threading.Lock()
        self.opener=urllib.request.build_opener(NoRedirect())
        if not replay:
            folder.mkdir(parents=True,exist_ok=False)
        else:
            assert folder.is_dir()

    def __call__(self,req,timeout=120):
        with self.lock:
            return self.transact(req,timeout)

    def transact(self,req,timeout):
        assert req.full_url==ENDPOINT and req.get_method()=="POST"
        body=json.loads(req.data)
        assert body["model"]=="deepseek-flash"
        tools=[t["function"]["name"] for t in body.get("tools",[])]
        assert set(tools)<=TOOLS and not any(k in body for k in ("user","metadata"))
        body.pop("reasoning_effort",None)
        body.update(temperature=0,thinking={"type":"disabled"},max_tokens=min(body["max_tokens"],4096))
        data=json.dumps(body,ensure_ascii=False,separators=(",",":")).encode()
        # UTF-8 bytes are a conservative upper bound for this tokenizer, with an allowance for chat framing.
        reserve=len(data)+4096+16*(len(body["messages"])+len(tools)+1)+1024
        if self.calls>=self.limits["calls"] or reserve+self.tokens>self.limits["tokens"] or reserve>300000:
            raise StopTransport("registered_budget")
        self.calls+=1
        self.within_seven=self.within_seven and self.calls<=7 and self.tokens+reserve<=360000
        p=self.folder/("%04d"%self.calls)
        h=hashlib.sha256(data).hexdigest()
        summary=dict(call=self.calls,request_sha256=h,reserve=reserve,tools=tools,within_seven=self.within_seven)
        if self.replay:
            saved=json.loads((p/"STATUS.json").read_bytes())
            assert saved["request_sha256"]==h and (p/"request.json").read_bytes()==data,("replay_request_differs",self.calls)
            if saved["status"]!="COMPLETE":
                self.audit.append(saved)
                raise StopTransport(saved["status"])
            wire=(p/"response.json").read_bytes()
            assert hashlib.sha256(wire).hexdigest()==saved["response_sha256"]
        else:
            p.mkdir(exist_ok=False)
            (p/"request.json").write_bytes(data)
            save_atomic(p/"STATUS.json",json.dumps({**summary,"status":"IN_FLIGHT"}).encode())
            outgoing=urllib.request.Request(ENDPOINT,data=data,method="POST",headers={
                    "Content-Type":"application/json","Authorization":req.get_header("Authorization")})
            try:
                with self.opener.open(outgoing,timeout=min(timeout,150)) as response:
                    assert response.status==200
                    wire=response.read()
            except urllib.error.HTTPError as e:
                content=e.read(4096)
                (p/"http_error.txt").write_bytes(content)
                summary.update(status="HTTP_"+str(e.code),liability=reserve)
                save_atomic(p/"STATUS.json",json.dumps(summary).encode())
                self.audit.append(summary)
                raise StopTransport(summary["status"]) from None
            except (TimeoutError,OSError) as e:
                summary.update(status="UNKNOWN",liability=reserve)
                save_atomic(p/"STATUS.json",json.dumps(summary).encode())
                self.audit.append(summary)
                raise StopTransport("UNKNOWN") from e
            save_atomic(p/"response.json",wire)
        value=json.loads(wire)
        usage=value["usage"]
        total=usage["total_tokens"]
        assert value["model"]=="deepseek-flash" and total==usage["prompt_tokens"]+usage["completion_tokens"] and total<=reserve
        self.tokens+=total
        summary.update(status="COMPLETE",liability=0,prompt=usage["prompt_tokens"],completion=usage["completion_tokens"],
                       tokens=total,response_sha256=hashlib.sha256(wire).hexdigest(),id_hash=digest(value["id"]))
        if self.replay:
            assert saved==summary
        else:
            save_atomic(p/"STATUS.json",json.dumps(summary).encode())
        self.audit.append(summary)
        return Response(wire)


def run(args):
    author_source(args.author,args.registry)
    from gaia_adapter import iter_task_bundles,grounded_pairs,data_at
    from sauron.cli import cmd_run
    from sauron.config import RunConfig
    from sauron.verifier.cluster_runtime import ClusterRuntime
    from sauron.verifier.tools import ToolDispatcher
    protocol=json.loads(args.protocol.read_bytes())
    assert args.case in protocol["cases"]
    assert protocol["source_code"]["probe.py"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert protocol["source_code"]["gaia_adapter.py"]==hashlib.sha256((HERE/"gaia_adapter.py").read_bytes()).hexdigest()
    mode="offline" if args.replay else "live"
    dest=args.work/mode/args.case
    if dest.exists():
        raise FileExistsError("A completed or partial run already occupies "+str(dest))
    dest.mkdir(parents=True)
    journal=Journal(args.work/"physical"/args.case,protocol["author_run_cap"],args.replay)
    if args.replay:
        os.environ["LITELLM_API_KEY"]="offline"
    else:
        os.environ["LITELLM_API_KEY"]=os.environ["DEEPSEEK_API_KEY"]
    os.environ["LITELLM_BASE_URL"]=ENDPOINT.removesuffix("/chat/completions")
    os.environ["SAURON_MODEL"]="deepseek-flash"
    assert not os.environ.get("LITELLM_PROJECT_ID")
    _,_,tax=data_at(args.parent)
    group,=list(iter_task_bundles(args.traces,args.parent,task_ids=[args.case]))
    trace=group[0].trace
    accepted=[]
    readonly=ToolDispatcher._dispatch
    def dispatch(self,name,arguments):
        if name not in TOOLS:
            return {"error":"Unknown read-only trace tool."}
        return readonly(self,name,arguments)
    observer=ClusterRuntime._handle_finalize
    def observed(self,arguments,finalized_by="model"):
        result=observer(self,arguments,finalized_by)
        key=result.get("finalized")
        if key:
            snapshot={"verdict":self.verdicts[key].model_dump(),"evidence":[a.model_dump() for a in self.evidence.atoms.values()]}
            accepted.append((journal.calls,journal.within_seven,key,snapshot))
        return result
    ToolDispatcher._dispatch=dispatch
    ClusterRuntime._handle_finalize=observed
    open_original=urllib.request.urlopen
    urllib.request.urlopen=journal
    status="complete"
    try:
        cfg=RunConfig(model="deepseek-flash",planner_model="deepseek-flash",checker_model="deepseek-flash",
              reasoning_effort="none",planner_effort="none",checker_effort="none",max_retries=0,json_parse_attempts=1,
              concurrency="legacy",cluster_workers=1,task_parallel=1,parallel_checks=1,max_inflight=1,
              cache_discount=1.0,autoplan="static",vision=False,mcp_config=None)
        cmd_run(cfg,name="sauron_gaia_deepseek",adapter="gaia_adapter:iter_task_bundles",
                 adapter_kwargs={"root":str(args.traces),"parent":str(args.parent),"task_ids":[args.case]},
                 out_dir=dest/"author",fresh=True)
    except StopTransport as exc:
        status=str(exc)
    finally:
        urllib.request.urlopen=open_original
        ToolDispatcher._dispatch=readonly
        ClusterRuntime._handle_finalize=observer
    summaries={}
    for condition in ("within_seven","author"):
        records={key:doc for n,within,key,doc in accepted if condition=="author" or within}
        if condition=="author" and status=="complete":
            base=dest/"author/criteria/trail_gaia"/args.case
            records={b.criterion_id:json.loads((base/(b.criterion_id+".json")).read_bytes()) for b in group}
        pairs,flow,proof=grounded_pairs(records,trace,tax)
        summaries[condition]=dict(pairs=pairs,flow=flow,proof=proof,decided_records=len(records))
    write(dest/"OBSERVER.json",[[n,within,key,doc] for n,within,key,doc in accepted])
    transferable=dict(case=args.case,status=status,calls=journal.calls,tokens=journal.tokens,
                      receipts=journal.audit,conditions=summaries)
    write(dest/"PUBLIC.json",transferable)
    if args.replay:
        assert digest(transferable)==digest(json.loads((args.work/"live"/args.case/"PUBLIC.json").read_bytes()))
    print(mode,"source-backed result",args.case,status,journal.calls,journal.tokens,
          {k:(v["decided_records"],len(v["pairs"])) for k,v in summaries.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("author","registry","parent","traces","work","protocol"):
        cli.add_argument("--"+f,required=True,type=Path)
    cli.add_argument("--case",required=True)
    cli.add_argument("--replay",action="store_true")
    run(cli.parse_args())
