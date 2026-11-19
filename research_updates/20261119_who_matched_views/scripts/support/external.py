"""Evaluate the upstream ATAP all-at-once reader and CoREx's seed on the same current Flash."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("COREX_EXTERNAL_OUT",ROOT/"runs/who_external_reader184_20261119_01")).resolve()
KIT = Path(os.environ.get("COREX_WHO_KIT",ROOT/"runs/who_reproduction_20261119_01/from_github")).resolve()
MASK = Path(os.environ.get("COREX_EXTERNAL_INPUT",ROOT/"runs/who_seed_contest184_20261119_01/no_task_answer")).resolve()
UP = Path(os.environ.get("COREX_ATAP",ROOT/"runs/who_unexplained184_20261119_01/external_atap")).resolve()
DATA = ROOT.parent/"datasets/Agents_Failure_Attribution/Who&When"
REV = "3986f31302ba92bbd7cd98da4267e39e648c72f2"
CELLS = ("A_atap","A_corex","B_atap","B_corex")
MODEL = "deepseek-flash"
MAXIMUM = 4096


def read(path):
    return json.loads(path.read_bytes())


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def write(path,value):
    raw = canonical(value)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f"Different existing result in {path}")
    else:
        pending=path.with_suffix(path.suffix+".pending")
        pending.write_bytes(raw)
        pending.replace(path)
    return checksum(raw)


def native_sources():
    return {p.relative_to(UP).as_posix():checksum(p.read_bytes()) for p in sorted((UP/"src").rglob("*.py"))}


def load_native():
    spec=importlib.util.spec_from_file_location("atap", UP/"src/__init__.py",submodule_search_locations=[str(UP/"src")])
    package=importlib.util.module_from_spec(spec)
    sys.modules["atap"]=package
    spec.loader.exec_module(package)
    global lib, engine, boundary
    lib=package
    sys.path.insert(0,str(KIT))
    from execution import inference_boundary
    boundary=inference_boundary
    os.environ["CERI_ARCHIVE_ROOT"]=str(KIT/"source/ceri-research")
    sys.path.insert(0,str(KIT/"source/corex-rsi/scripts"))
    import deploy_who_terminal_rejection
    engine=deploy_who_terminal_rejection.study.a


def make_bundle(row,record,keep_scoring_metadata=False):
    from atap.io.whoswhen import trajectory_from_record
    short="algo" if row["group"]=="Algorithm-Generated" else "hand"
    trace_id=f"whoswhen-{short}-{Path(row['filename']).stem}"
    native=trajectory_from_record(record,row["group"],trace_id=trace_id)
    if not keep_scoring_metadata:
        native.meta={}
    bundle=lib.TrajectoryBundle(native)
    lib.create("represent","canonical_events").run_one(bundle,SimpleNamespace(llm=None))
    return bundle


def redacted_record(public):
    # The native adapter requires an integer even when its scoring metadata is discarded.
    return dict(question=public["question"],history=public["history"],mistake_step=-1,mistake_agent="",
                is_correct=False)


def normalize(value):
    return dict(agent=value["agent"],step=value["step"]) if value else None


def atap(row,public,send,original=None):
    from atap.llm.openai_client import OpenAICompatibleLLMClient
    from atap.llm.base import LLMError
    record = redacted_record(public) if original is None else original
    bundle = make_bundle(row, record, keep_scoring_metadata=original is not None)

    class Client(OpenAICompatibleLLMClient):
        def __init__(self):
            self.model=MODEL
            self.temperature=0.0
            self.max_completion_tokens=MAXIMUM
            self.extra_body={"thinking":{"type":"disabled"}}
            self._legacy_max_tokens=True
            self.http_requests=0
            self.calls,self.parse_retries,self.retries=[],[],[]
            self._client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.exchange)))

        def exchange(self,**kwargs):
            extra=kwargs.pop("extra_body")
            raw=send(dict(**kwargs,**extra))
            response=json.loads(raw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response["choices"][0]["message"]["content"]))],
                                   usage=SimpleNamespace(**response["usage"]))

        def _create(self,messages,model,tag):
            return self._post_chat(messages,model,tag)

        def complete(self,messages,**kwargs):
            return self._complete(messages,**kwargs)

    client=Client()
    try:
        lib.create("attribute","all_at_once").run_one(bundle,SimpleNamespace(llm=client))
    except LLMError:
        if len(client.parse_retries)!=2:
            raise
        return None,None
    hypotheses=bundle.hypotheses()
    if not hypotheses:
        return None,None
    top=max(hypotheses,key=lambda h:h.confidence)
    final=dict(agent=top.agent,step=top.step)
    return None if client.parse_retries else final,final


def corex(row,public,send):
    ordinary=engine.io.Request.build("seed",engine.io.public_messages(public,row["group"],"seed"))
    body=dict(ordinary.body,max_tokens=MAXIMUM,temperature=0.0)
    raw=send(body)
    text=json.loads(raw)["choices"][0]["message"]["content"]
    try:
        parsed=json.loads(text)
    except ValueError:
        parsed=None
    seed=normalize(engine.e.executable_seed(SimpleNamespace(parsed=parsed),public))
    return seed,seed


class Captured(Exception):
    def __init__(self,body):
        self.body=body


def messages(method,row,public,original=None):
    def stop(body):
        raise Captured(body)
    try:
        if method=="atap":
            atap(row,public,stop,original)
        else:
            corex(row,public,stop)
    except Captured as captured:
        return captured.body
    raise ValueError(f"Upstream skipped the scheduled trajectory {row['case']}")


def reserve(body):
    assert body["model"]==MODEL and body["temperature"]==0 and body["max_tokens"]==MAXIMUM
    assert body["thinking"]=={"type":"disabled"} and not body.get("stream") and "tools" not in body
    assert all(set(m)=={"role","content"} and isinstance(m["content"],str) for m in body["messages"])
    return len(canonical(body["messages"]))+MAXIMUM+256


def plan():
    args=["git","-c","safe.directory="+UP.as_posix(),"-C",str(UP)]
    assert subprocess.check_output([*args,"rev-parse","HEAD"]).decode().strip()==REV
    subprocess.run([*args,"diff","--exit-code","HEAD","--","src","configs/whoswhen_all_at_once_fast.yaml"],check=True)
    load_native()
    import pydantic
    import yaml
    config=UP/"configs/whoswhen_all_at_once_fast.yaml"
    original_config=yaml.safe_load(config.read_bytes())
    assert original_config["stages"]=={"represent":["canonical_events"],"attribute":["all_at_once"]}
    assert original_config["llm"]==dict(type="openai",model="deepseek-v4-flash",extra_body={"thinking":{"type":"disabled"}})
    public=read(MASK/"inputs/public.json")
    cohort=read(MASK/"inputs/cohort.json")
    index={}
    assert len(cohort)==len(public)==184
    for row in cohort:
        c=row["case"]
        assert public[c]["reference_task_answer"]==""
        upstream=read(DATA/row["group"]/row["filename"])
        assert not upstream.get("is_correct")
        ata=messages("atap",row,public[c])
        assert ata==messages("atap",row,public[c],upstream)
        ours=messages("corex",row,public[c])
        item={name:dict(request=checksum(canonical(body)),reserve=reserve(body)) for name,body in (("atap",ata),("corex",ours))}
        item["shared_first_call_ceiling"]=max(item["atap"]["reserve"],item["corex"]["reserve"])
        index[c]=item
    requests=write(OUT/"REQUESTS.json",index)
    protocol=dict(cells=list(CELLS),model=MODEL,temperature=0,thinking="disabled",maximum_completion=MAXIMUM,
        cohort=checksum((MASK/"inputs/cohort.json").read_bytes()),public=checksum((MASK/"inputs/public.json").read_bytes()),
        source=REV,source_files=native_sources(),config=checksum(config.read_bytes()),code=checksum(Path(__file__).read_bytes()),
        pydantic=pydantic.__version__,requests=requests,
        primary="Official Who&When text scorer joint on the first physical request for both methods, 184/184 scheduled. Two independent draws with no cross-method or cross-draw reuse. Also grade the native ATAP per-case scorer. Report paired wins/losses and uncertainty by official question family.",
        resources="Equal model, hidden reference answers, temperature, thinking mode, per-case first-call allowance, output limit and common maximum reservation. The upstream renderer and CoREx format their own messages. Their realized input lengths and native output format differ. Request and receipt hashes, stage outputs, tokens and API interruptions are retained.",
        secondary="If ATAP's native parser requests format repair, keep its first result as a primary miss; allow its two native format repairs for a separately reported native score. An uncertain physical request is never retried. The native full CoREx scheduler is a separate, different-resource comparison.",
        scope="These 184 previously studied traces test current-backbone external comparability and a single-read diagnostic mechanism. ATAP is a public baseline and is not presented as EMFA or as universal SOTA.",
        upper_limit="2 draws * 184 * (1 CoREx + 1 ATAP + at most 2 native ATAP parse repairs) = 1472 physical dispatches. Each first stage max 4096 completion tokens.",actual_cny=None)
    pin=write(OUT/"PROTOCOL.json",protocol)
    write(OUT/"PROTOCOL_FROZEN.json",dict(sha256=pin))
    print("Native upstream and hidden-source messages match on all",len(index),"trajectories",pin,flush=True)


def verified():
    p=read(OUT/"PROTOCOL.json")
    assert checksum((OUT/"PROTOCOL.json").read_bytes())==read(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"]==checksum(Path(__file__).read_bytes()) and p["source_files"]==native_sources()
    assert p["public"]==checksum((MASK/"inputs/public.json").read_bytes()) and p["cohort"]==checksum((MASK/"inputs/cohort.json").read_bytes())
    assert p["requests"]==checksum((OUT/"REQUESTS.json").read_bytes())
    return p


def wire(box,case,method,index,mode,charges,body):
    pos=len(charges)
    assert pos < (1 if method=="corex" else 3)
    requested=checksum(canonical(body));amount=reserve(body)
    if pos==0:
        assert index[case][method]==dict(request=requested,reserve=amount)
        assert amount<=index[case]["shared_first_call_ceiling"]
    elif method=="atap":
        assert amount<index[case]["atap"]["reserve"]+100000
    upstream=engine.e.http_library()
    class ExactRequest(upstream.HTTPDiagnosisProvider):
        def prepare(self,captured):
            assert captured=={"messages":body["messages"]}
            return body,amount
    library=SimpleNamespace(HTTPConfig=upstream.HTTPConfig,HTTPDiagnosisProvider=ExactRequest)
    request=SimpleNamespace(body=body,reserve=amount,key=requested,stage="original" if method=="atap" else "seed")
    transport=engine.e.durable.AuditedExchange(box,library,timeout=150)
    slot=box/f"slot_{pos:02d}"
    if mode=="live":
        raw=transport(pos,request)
    else:
        (j,)=slot.glob("attempt_*/api.json")
        raw=transport.existing(j,request)
        assert raw is not None
    assert read(slot/"REQUEST.json")=={"messages":body["messages"]}
    response=json.loads(raw)
    assert response["model"]==MODEL and response["usage"]["total_tokens"]<=amount
    charges.append(dict(case=case,ordinal=pos,request=requested,response=checksum(raw),reserve=amount,
                        response_id_sha256=checksum(response["id"].encode()),usage=response["usage"],
                        fingerprint=response.get("system_fingerprint"),finish=response["choices"][0]["finish_reason"]))
    return raw


@contextmanager
def protected(mode):
    forbidden=(KIT/"inputs/public.json",KIT/"scoring",KIT/"expected",KIT/"historical",DATA,OUT/"scores")
    active=[True]
    def audit(event,args):
        if active[0] and event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).absolute()
            if any(path.is_relative_to(p) for p in forbidden):
                raise PermissionError("Scoring and unredacted inputs are inaccessible during inference")
    sys.addaudithook(audit)
    try:
        with boundary(MASK,MASK,mode):
            yield
    finally:
        active[0]=False


def run(mode,workers):
    p=verified()
    load_native()
    engine.e.http_library()
    import pydantic
    assert p["pydantic"]==pydantic.__version__
    if mode=="live":
        from dotenv import dotenv_values
        cfg=dotenv_values(os.environ.get("COREX_ENV_FILE",ROOT/".env"),encoding="utf-8-sig")
        assert (cfg.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") in ("https://api.deepseek.com","https://api.deepseek.com/v1")
        assert (cfg.get("DEEPSEEK_MODEL") or MODEL)==MODEL
        credential=os.environ.get("DEEPSEEK_API_KEY") or cfg.get("DEEPSEEK_API_KEY")
        if not credential:
            raise ValueError("Missing local DeepSeek API key")
        os.environ["DEEPSEEK_API_KEY"]=credential
    public=read(MASK/"inputs/public.json");rows=read(MASK/"inputs/cohort.json");index=read(OUT/"REQUESTS.json")
    tasks=[(c,r) for r in rows for c in CELLS]
    def task(item):
        c,row=item;case=row["case"];method=c.split("_")[1];box=OUT/"wire"/c/case
        target=OUT/mode/c/(case+".json")
        with engine.e.durable.locked(box):
            if target.exists():
                return read(target)
            charges=[]
            def send(body):
                return wire(box,case,method,index,mode,charges,body)
            first,final=(atap if method=="atap" else corex)(row,public[case],send)
            assert 1<=len(charges)<=3
            value=dict(case=case,primary=first,native=final,charges=charges,group=row["group"],phase=row["phase"])
            if mode=="replay":
                assert value==read(OUT/"live"/c/(case+".json"))
            write(target,value)
            return value
    errors=[]
    with protected(mode),ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(task,item):item for item in tasks}
        for i,future in enumerate(as_completed(futures),1):
            cell,row=futures[future]
            try:
                future.result()
            except Exception as exc:
                errors.append(dict(cell=cell,case=row["case"],error=type(exc).__name__))
            if i%100==0:
                print(mode,i,"/",len(tasks),"errors",len(errors),flush=True)
    if errors:
        errors.sort(key=lambda error: (error["cell"], error["case"], error["error"]))
        failure_id = checksum(canonical(errors))[:16]
        write(OUT/"interruptions"/(mode+"_"+failure_id+".json"), errors)
        raise RuntimeError(f"{len(errors)} cases require ledger inspection: {errors[:5]}")
    combined={c:[read(OUT/mode/c/(r["case"]+".json")) for r in rows] for c in CELLS}
    pin=write(OUT/("PREDICTIONS.json" if mode=="live" else "REPLAYED.json"),combined)
    if mode=="replay":
        assert pin==checksum((OUT/"PREDICTIONS.json").read_bytes())
    print(mode,"sealed",len(tasks),pin,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("plan","live","replay"))
    cli.add_argument("--workers",type=int,choices=range(1,17),default=8)
    args=cli.parse_args()
    if args.stage=="plan":
        plan()
    else:
        run(args.stage,args.workers)
