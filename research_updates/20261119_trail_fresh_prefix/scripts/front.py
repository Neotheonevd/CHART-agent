"""Regenerate the six upstream stages from public traces and account for every dispatch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from types import FunctionType

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_methods as native
from indexed_portable import digest, read, save, sha
from transport import HTTPConfig, HTTPDiagnosisProvider


SCHEMA_OLD = '{"candidate_span":"id",'
SCHEMA_NEW = '{"candidate_span":"id","relation_id":null,'
CLARIFICATION = ("\nSet relation_id to the exact id of an entry in error_relations when testing that relation; "
                 "request exactly one query at each of its two endpoints. Use null for an independent local comparison. "
                 "Do not invent relation identifiers.")
FRONT_STAGES = (("shared_draft",0),("shared_local",0),("shared_local",1),("shared_local",2),("full",0),("full",1))
TRANSPORT = HTTPDiagnosisProvider(HTTPConfig(response_mode="json_object",max_output_tokens=4096))


def protocol(release):
    path = release / "PROTOCOL.json"
    p = read(path)
    assert sha(path) == read(release/"PROTOCOL_FROZEN.json")["sha256"]
    assert all(sha(release/"scripts"/f) == h for f,h in p["front_code"].items())
    return p


def events_for(traces, row):
    path = traces / (row["case"] + ".json")
    data = path.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == row["raw_blob"]
    public, metadata = native.trail_public(path)
    events = native.native_events(public, metadata)
    structure = native.trace_structure(json.loads(data), {e["span_id"] for e in events})
    for event in events:
        event["structure"] = structure[event["span_id"]]
    assert digest(events) == row["events_digest"]
    return events


def bind(fun, globals_dict):
    clone = FunctionType(fun.__code__, globals_dict, fun.__name__, fun.__defaults__, fun.__closure__)
    clone.__kwdefaults__ = fun.__kwdefaults__
    return clone


class PrefixReady(BaseException):
    """Return control just before requesting a seventh response."""


def native_runner(schema, prefix_only=False):
    def ask(model, system, payload):
        if prefix_only and model.folder.name == "full" and model.calls == 2:
            raise PrefixReady()
        if schema and system == native.COMPARE + "\n" + native.FIND_MISSED + "\n" + native.PAIR_COMPARE:
            assert system.count(SCHEMA_OLD) == 1
            system = system.replace(SCHEMA_OLD, SCHEMA_NEW) + CLARIFICATION
        return native.ask(model, system, payload)
    return bind(native.case_run, {**native.case_run.__globals__, "ask":ask})


def lock_run(out, p):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "RUN_SPEC.json"
    spec = {"protocol":digest(p), "draws":p["draws"], "cases":[r["case"] for r in p["cases"]]}
    if path.exists():
        assert read(path) == spec
    else:
        with path.open("x",encoding="utf8") as stream:
            json.dump(spec,stream)


def inspect_receipt(folder, request_hash, reserve):
    ledger = read(folder/"api.json")
    if not ledger["receipts"]:
        return {}, {"status":"EMPTY_JOURNAL","tokens":0,"liability":reserve}
    receipt, = ledger["receipts"]
    assert receipt["request_hash"] == request_hash and not receipt["dry_run"] and not receipt["automatic_retry"]
    assert not receipt.get("budget_overrun") and receipt["reserved_tokens"] == reserve
    status = receipt["status"]
    if status != "COMPLETE":
        assert status in ("UNKNOWN","IN_FLIGHT","REJECTED_INPUT_LIMIT")
        return {}, {"status":status,"tokens":0,"liability":reserve}
    path = folder / receipt["wire_response_file"]
    assert sha(path) == receipt["response_sha256"]
    wire = read(path)
    assert receipt["http_status"] == 200 and wire["id"] == receipt["response_id"]
    assert wire["model"] == receipt["response_model"] == "deepseek-flash"
    u = receipt["usage"]
    assert wire["usage"]["total_tokens"] == u["total_tokens"] == u["prompt_tokens"]+u["completion_tokens"]
    valid = receipt.get("output_valid",True)
    raw = json.loads(wire["choices"][0]["message"]["content"]) if valid else {}
    assert not valid or digest(raw) == receipt["parsed_response_hash"]
    return raw, dict(status=status, tokens=u["total_tokens"], liability=0, prompt=u["prompt_tokens"],
        completion=u["completion_tokens"], response=receipt["response_sha256"], id_hash=digest(wire["id"]),
        valid=valid, model=wire["model"], finish=receipt.get("finish_reason"))


@dataclass
class Gate:
    out: Path
    draw: str
    case: str
    blocked_hashes: set
    can_send: bool
    stop: bool = False

    def bank(self):
        return self.out/"wires"/self.draw/self.case

    def call(self, request, budget):
        body, reserve = TRANSPORT.prepare(request)
        h = digest(body)
        assert reserve <= 300000 and body["response_format"] == {"type":"json_object"}
        if reserve > budget:
            return {}, dict(hash=h,status="OVER_ARM_BUDGET",tokens=0,liability=0,reserve=reserve)
        folder = self.bank()/h
        if not (folder/"api.json").exists():
            if h in self.blocked_hashes:
                return {}, dict(hash=h,status="PREVIOUSLY_UNRESOLVED",tokens=0,liability=0,reserve=reserve)
            for earlier in (self.out/"wires").glob("*/"+self.case+"/"+h+"/api.json"):
                if earlier.parent != folder:
                    _, other = inspect_receipt(earlier.parent,h,reserve)
                    if other["liability"]:
                        return {}, dict(hash=h,status="PREVIOUSLY_UNRESOLVED",tokens=0,liability=0,reserve=reserve)
            if not self.can_send:
                raise FileNotFoundError("Missing registered physical receipt " + h)
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raise ValueError("Set DEEPSEEK_API_KEY before new sampling")
            client = HTTPDiagnosisProvider(HTTPConfig(response_mode="json_object",dry_run=False,max_calls=1,
                max_total_tokens=reserve,max_output_tokens=4096,timeout_seconds=120,
                journal_path=str(folder/"api.json"),retain_response_body=True))
            assert client.prepare(request) == (body,reserve)
            try:
                client.generate(request)
            except (ValueError,RuntimeError):
                if not (folder/"api.json").exists():
                    raise
        raw, meter = inspect_receipt(folder,h,reserve)
        return raw, {"hash":h,"reserve":reserve,**meter}

    def generate(self, folder, request):
        value, meter = self.call(request,300000)
        save(folder/"CACHE.json",meter)
        if meter["status"] != "COMPLETE":
            self.stop = True
            raise RuntimeError("Recorded unavailable response")
        if not meter.get("valid",True):
            raise ValueError("Recorded invalid JSON response")
        return value

    def accounting(self, folder):
        rec = read(folder/"CACHE.json")
        return {"logical_tokens":rec["tokens"],"unknown_reserved_tokens":rec["liability"]}


def execute_native(area,row,gate,policy,schema,prefix_only=False):
    try:
        return native_runner(schema,prefix_only)(area,row,gate,{"full":policy},preserve_local=True)
    except PrefixReady:
        return None


def generate_front(out, traces, row, draw, unknown, can_send):
    events = events_for(traces,row)
    work = out/"front"/draw
    evfile = work/"events"/(row["case"]+".json")
    save(evfile,events)
    item = {"case":row["case"],"file":str(evfile.resolve())}
    audits = {}
    for name in ("native","schema"):
        gate = Gate(out,draw,row["case"],unknown,can_send)
        execute_native(work/name,item,gate,{},name=="schema",True)
        folder = work/name/"cases"/row["case"]
        used = []
        for role,i in FRONT_STAGES:
            slot = folder/role/f"call_{i:02d}"
            if (slot/"CACHE.json").exists():
                meter = read(slot/"CACHE.json")
                assert meter["hash"] == digest(TRANSPORT.prepare(read(slot/"REQUEST.json"))[0])
                used.append(meter)
        assert used and used[0]["hash"] == row["first_request"]
        audits[name] = used
    if len(audits["native"])==len(audits["schema"])==6:
        assert audits["native"][:5]==audits["schema"][:5]
        assert audits["native"][5]["hash"]!=audits["schema"][5]["hash"]
    save(work/"checks"/(row["case"]+".json"),audits)
    return len({r["hash"] for branch in audits.values() for r in branch if r["status"]=="COMPLETE"})


def run_front(release, traces, out, workers, can_send):
    p=protocol(release)
    lock_run(out,p)
    unknown=set(p["unresolved_hashes"])
    jobs=[(row,d) for row in p["cases"] for d in p["draws"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(jobs),workers):
            chunk=jobs[start:start+workers]
            results=list(pool.map(lambda x:generate_front(out,traces,*x,unknown,can_send),chunk))
            print("front",start+len(chunk),"/",len(jobs),"new or verified complete receipts",sum(results),flush=True)
            if len(chunk)>=4 and not any(results):
                raise RuntimeError("Provider block produced no complete receipt")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=HERE.parent)
    parser.add_argument("--traces",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    assert 1<=args.workers<=32
    run_front(args.release,args.traces,args.out,args.workers,args.live)
