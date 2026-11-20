"""Fresh same-protocol Retail repetition of the collaborator's stock agent and fixed verification repair."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
from importlib.util import module_from_spec,spec_from_file_location
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INPUT=Path(os.environ.get("COREX_RETAIL_INPUT",ROOT/"runs/tau2_retail_protocol_crosswalk_20261119_01")).resolve()
OUT=Path(os.environ.get("COREX_RETAIL_OUT",ROOT/"runs/tau2_retail_independent40_20261119_01")).resolve()
PEER=INPUT/"peer"
OFFICIAL=INPUT/"official_peer"
ARMS={"native":"llm_agent","verification":"ceri_retail_v12_verification"}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    raw=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2).encode("utf-8")
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=raw: raise ValueError("Conflicting sealed file at "+str(path))
        return
    pending=path.with_suffix(path.suffix+".pending")
    pending.write_bytes(raw)
    os.replace(pending,path)


def setup():
    sys.path[:0]=[str(INPUT/"retail_deps"),str(INPUT/"retail_extra")]
    # Simulate a clean text-only installation. The host's unrelated optional Polars binary
    # cannot load its CPU flags here. No component of Retail uses a Polars dataframe.
    sys.modules["polars"]=None
    spec=spec_from_file_location("published_retail_reproduce",PEER/"reproduce.py")
    module=module_from_spec(spec); spec.loader.exec_module(module)
    pins=read(PEER/"records/INPUT_SHA256.json")
    module.check_files(PEER,pins["source"])
    module.check_files(OFFICIAL,pins["tau2_root"])
    runner=module.load_native_runner(OFFICIAL)
    baseline=runner.previous.previous.baseline
    dev=baseline.dev
    dev.DATA=OFFICIAL/"data/tau2/domains/retail"
    dev.live.REGISTRY=OUT/"SESSION.json"
    return runner,baseline,dev


def prepare():
    with patch.object(socket.socket,"connect",side_effect=RuntimeError("Offline preflight")), \
         patch.object(socket.socket,"connect_ex",side_effect=RuntimeError("Offline preflight")):
        runner,baseline,dev=setup()
        import tau2
        assert Path(tau2.__file__).resolve().is_relative_to(OFFICIAL/"src")
        assert metadata.version("litellm")=="1.81.11" and metadata.version("pydantic")=="2.13.5"
        from tau2.data_model.tasks import Task
        from tau2.registry import registry
        from tau2.runner.batch import run_single_task
        from tau2.utils import llm_utils
        assert registry.get_agent_factory("llm_agent") and callable(run_single_task)
        assert callable(llm_utils.completion) and hasattr(runner.retail_verification_repair,"RetailVerificationRepairAgent")
        external=read(PEER/"records/PROTOCOL.json")
        ordered=read(dev.DATA/"split_tasks.json")["test"]
        assert ordered==external["sample"] and len(ordered)==40
        public={t["id"]:t for t in read(dev.DATA/"tasks.json")}
        assert all(Task.model_validate(public[c]).id==c for c in ordered)
        freeze=dict(upstream="937fe68bbcc41b81dd1471dea385224ae0662148",peer="bdffd3ccfeabd8c48f3844e0476269a8298c4bb4",
            code=sha(Path(__file__)),peer_protocol=sha(PEER/"records/PROTOCOL.json"),peer_manifest=sha(PEER/"records/INPUT_SHA256.json"),
            arms=ARMS,sample=ordered,models=external["model"],seed=external["paired_seed"],role_caps=external["calls_per_role_per_case"],
            role_token_cap=external["tokens_per_role_per_case"],batch_calls_per_arm=external["batch_call_cap"],
            batch_tokens_per_arm=external["batch_token_cap"],peak_price_guard_usd_per_arm=external["peak_price_budget_usd"],max_steps=external["max_steps"],
            environment=dict(litellm=metadata.version("litellm"),pydantic=metadata.version("pydantic"),python=sys.version.split()[0]),
            procedure="Repeat both frozen agents with official judge using their published metering and protocol. Reuse no model responses, including across the two arms. Order is native then verification. Freeze both arms before the first call. Report any incomplete or unknown request and never automatically resend it.",
            decision="Report the two strict success counts, paired changes by task, and whether the collaborator's 40/40 reappeared. A perfect score ties the ceiling on these 40 inspected tasks. No independent SOTA claim.",
            observer="Record the existing SDK request digest, locally retain the noncredential request fields and the provider response fields exposed by LiteLLM. The observer changes no model request or return. These are decoded SDK responses. Original unmodified HTTP bytes are not claimed.")
        save(OUT/"PROTOCOL.json",freeze)
        save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))
        pins=read(PEER/"records/INPUT_SHA256.json")
        for name,arm in ARMS.items():
            plan=dict(external,arms=[arm])
            plan["pins"]={str(PEER/p):v for p,v in pins["source"].items()}
            plan["pins"].update({str(OFFICIAL/p):v for p,v in pins["tau2_root"].items()})
            save(OUT/name/"full40/PROTOCOL.json",plan)
        if not (OUT/"SESSION.json").exists():
            save(OUT/"SESSION.json",dict(active_paid_run=None,no_active_paid_queue=True))
    print("Frozen both arms for",len(ordered),"tasks; offline native imports verified.",flush=True)


def verify():
    doc=read(OUT/"PROTOCOL.json")
    assert read(OUT/"PROTOCOL_FROZEN.json")["sha256"]==sha(OUT/"PROTOCOL.json") and doc["code"]==sha(Path(__file__))
    assert doc["peer_protocol"]==sha(PEER/"records/PROTOCOL.json") and doc["peer_manifest"]==sha(PEER/"records/INPUT_SHA256.json")
    return doc


def configure_model():
    from dotenv import dotenv_values
    values=dotenv_values(os.environ.get("COREX_ENV_FILE",ROOT/".env"),encoding="utf-8-sig")
    if (values.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") not in {"https://api.deepseek.com","https://api.deepseek.com/v1"}:
        raise ValueError("Unexpected evaluation endpoint")
    if values.get("DEEPSEEK_MODEL","deepseek-flash")!="deepseek-flash" or not values.get("DEEPSEEK_API_KEY"):
        raise ValueError("Missing configured DeepSeek Flash credential")
    os.environ["DEEPSEEK_API_KEY"]=values["DEEPSEEK_API_KEY"]
    os.environ["DEEPSEEK_API_BASE"]="https://api.deepseek.com"
    os.environ["DEEPSEEK_MODEL"]="deepseek-flash"


def observe(raw,live):
    def completion(**options):
        m=live.CURRENT.get()
        if not m or not m["receipts"] or m["receipts"][-1]["status"]!="IN_FLIGHT":
            raise RuntimeError("The SDK was invoked without a registered request")
        recorded=m["receipts"][-1]
        candidate={k:v for k,v in options.items() if k!="max_retries"}
        canonical=json.dumps(candidate,sort_keys=True,ensure_ascii=False,default=str).encode("utf-8")
        if sha256(canonical).hexdigest()!=recorded["request_sha256"]:
            raise ValueError("Provider request differs from the collaborator's accepted request")
        slot=Path(m["path"]).parent/"sdk"/f"{len(m['receipts']):03d}"
        request={k:v for k,v in candidate.items() if k in {"messages","model","tools","tool_choice","max_tokens","temperature",
                     "num_retries","timeout","api_base","extra_body","response_format","seed"}}
        save(slot/"request.json",dict(request_sha256=recorded["request_sha256"],role=recorded["role"],provider_fields=request))
        result=raw(**options)
        returned=result.model_dump(mode="json")
        disclosed={k:returned[k] for k in ("id","created","model","object","choices","usage","system_fingerprint") if k in returned}
        save(slot/"response.json",disclosed)
        return result
    return completion


def live_run(name):
    plan=verify()
    runner,baseline,dev=setup()
    configure_model()
    folder=OUT/name/"full40"
    if (folder/"STARTED.json").exists():
        raise RuntimeError("An existing paid attempt must be reconciled before resuming")
    if name=="verification":
        first=read(OUT/"native/full40/RESULTS.json")
        assert len(first["rows"])==len(plan["sample"]) and not first["stopped"]
    from tau2.utils import llm_utils
    with patch.object(llm_utils,"completion",observe(llm_utils.completion,dev.live)):
        if name=="verification":
            runner.OUT=OUT/name
            runner.execute("full40")
        else:
            baseline.OUT=OUT/name
            baseline.configure("baseline")
            dev.budget.OUT=folder
            dev.engine.execute(destination=folder,revision=baseline)
    scores=read(folder/"RESULTS.json")
    print(name,len(scores["rows"]),sum(r["success"] for r in scores["rows"]),"strict successes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare",*ARMS))
    a=p.parse_args()
    prepare() if a.stage=="prepare" else live_run(a.stage)
