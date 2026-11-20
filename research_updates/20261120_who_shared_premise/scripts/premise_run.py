"""Run both draws of the masked Who&When study. Never load scoring data in inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("COREX_STUDY_ROOT", HERE.parents[1])).resolve()
OUT = Path(os.environ.get("COREX_PREMISE_OUT", ROOT/"runs/who_shared_premise184_20261120_01")).resolve()
MATCHED = Path(os.environ.get("COREX_MATCHED_RELEASE",
                              ROOT/"runs/who_matched_views184_20261119_01/release_download")).resolve()
sys.path[:0] = [str(HERE),str(MATCHED/"scripts")]
import policy as p
import matched

s = matched.study
s.KIT = Path(os.environ.get("COREX_WHO_KIT",ROOT/"runs/who_reproduction_20261119_01/from_github")).resolve()
s.MASK = Path(os.environ.get("COREX_EXTERNAL_INPUT",ROOT/"runs/who_seed_contest184_20261119_01/no_task_answer")).resolve()
s.UP = Path(os.environ.get("COREX_ATAP",ROOT/"runs/who_unexplained184_20261119_01/external_atap")).resolve()
s.DATA = ROOT.parent/"datasets/Agents_Failure_Attribution/Who&When"
s.OUT = OUT
CAP = 360000
DRAWS = ("A","B")
PIN = "52282fccaef7a0c32c4680be4813e3f3c96cbbe2"
CODE = ("premise_run.py","policy.py","grade.py","test_policy.py")


def hash_file(path):
    return p.digest(path.read_bytes())


def code_pins():
    return {name:hash_file(HERE/name) for name in CODE}


def initialize():
    s.load_native()
    s.engine.e.http_library()
    from atap.io.whoswhen import _agent_identity
    return _agent_identity


def source_trace(row, public, identity):
    assert set(public)=={"history","question","reference_task_answer"} and public["reference_task_answer"]==""
    group = row["group"]
    field = "role" if group=="Hand-Crafted" else "name"
    events=[]
    for e in public["history"]:
        assert set(e) <= {"role","name","content"} and isinstance(e["content"],str)
        events.append((identity(e,field,group),e["content"]))
    assert events
    return p.Trace(events,public["question"])


def dependencies():
    return {name:hash_file(path) for name,path in {
        "cohort":s.MASK/"inputs/cohort.json","public_without_task_answers":s.MASK/"inputs/public.json",
        "matched":MATCHED/"scripts/matched.py","wire":MATCHED/"scripts/support/external.py",
        "requests":MATCHED/"full/REQUESTS.json","paired":MATCHED/"scripts/support/paired_basis.py",
        "native_protocol":s.KIT/"inputs/protocol.json","official_scorer":s.KIT/"scoring/evaluate.py",
        "grader":s.KIT/"grading.py"}.items()}


def register():
    rows=s.read(s.MASK/"inputs/cohort.json")
    publics=s.read(s.MASK/"inputs/public.json")
    index=s.read(MATCHED/"full/REQUESTS.json")
    identify=initialize()
    assert set(publics)==set(index)=={r["case"] for r in rows} and len(rows)==184
    preflight={}
    with matched.common_evidence("full"):
        for r in rows:
            case=r["case"]
            trace=source_trace(r,publics[case],identify)
            for method in ("atap","corex"):
                body=s.messages(method,r,publics[case])
                assert index[case][method]==dict(request=p.digest(p.encoded(body)),reserve=s.reserve(body))
                assert s.reserve(body)<CAP
            amount, terminal=trace.size, min(p.TERMINAL_LIMIT,trace.size//4)
            preflight[case]=dict(group=r["group"],phase=r["phase"],events=len(trace.texts),
                    focus_chars=2*min(p.SOURCE_LIMIT,(amount-terminal)//2),endpoint_chars=terminal,
                    catalogue=p.digest(p.encoded(trace.catalogue)),initial=index[case])
    manifest=s.write(OUT/"CASES.json",preflight)
    assert sum(r["phase"]=="calibration" for r in rows)==48
    result=dict(dataset="Official Who&When 184, 126 generated and 58 hand-crafted; development-exposed.",
      cohort="All 184 scheduled independently in both draws. No diagnosis, task answer or exact solution is model input.",
      comparator="Exactly the pinned ATAP and CoREx matched full-text first requests, one attempt each. Both are new in each draw. CoREx is the first-answer comparator, not the complete collaborator system.",
      design="A common third call precommits a shared-premise falsifier and a between-explanations test. The fixed control ignores that result and requests incumbent and alternate windows for unconstrained renomination. All routes can nominate new steps. Two independent blind source auditors per route. A decision changes on agreement, source coordinates and a later original endpoint. No judge sees the other auditor's vote.",
      resource="Five logical slots per route per case, 360000 debited tokens; 4096 maximum outputs per request, DeepSeek Flash temperature zero, thinking disabled. Two disjoint focus windows and one disjoint endpoint have identical actual source character counts across the three routes for each case. Normalized full source for the initial official readers; literal raw slices in later reads. Planner and two seed responses are shared across controls within a draw only. One unanswered dispatch reserves its full upper bound; no retries of uncertain calls. Primary denominators include all interruptions.",
      learning="Within each draw execute the 48 calibration tasks with no access to labels; in same/different-first-answer strata rank routes by independently confirmed changes minus unconfirmed changes. Ties resolve to shared for same, between for different, then registered order. Freeze separately, before all 136 evaluation tasks. Execute chosen route first on each evaluation task, then the comparator routes. Readout includes the other routes on the same draws. Family overlap and prior development mean evaluation is not unseen-task generalization.",
      primary="Learned versus fixed renomination, hand routing, and CoREx first on 136 evaluation trajectories. Promotion requires more official exact joints than each in both draws and a pooled 95% family-bootstrap lower bound above zero against each; also positive pooled human subset gain against the first answer. Otherwise retain incumbent. Report all 184 and each split regardless of outcome.",
      mechanism="Shared versus between is a prespecified secondary comparison on all 184 and on human traces. Recovered out-of-pool gold, newly lost correct cases, and evidence-led actions are counted. Ablate endpoint, independent auditor, focus binding, and new nomination separately on the same replies; unconstrained direct read is also reported. Count true triggers. Source and endpoint anchors audit quotes and order; they do not independently prove semantic causation.",
      repeats=list(DRAWS),case_manifest=manifest,code=code_pins(),dependencies=dependencies(),
      source_parent=PIN, external_atap_revision=s.REV, preregistered_concurrency="Per-trajectory order fixed, concurrent trajectories allowed.",
      prices="Store official provider usage and unresolved liability. No invoice inference.")
    pin=s.write(OUT/"PROTOCOL.json",result)
    s.write(OUT/"PROTOCOL_FROZEN.json",dict(sha256=pin))
    print("Registered",len(rows),"cases",pin,flush=True)


def verify_registration():
    protocol=s.read(OUT/"PROTOCOL.json")
    assert hash_file(OUT/"PROTOCOL.json")==s.read(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert protocol["code"]==code_pins() and protocol["dependencies"]==dependencies()
    assert hash_file(OUT/"CASES.json")==protocol["case_manifest"]
    return s.read(OUT/"CASES.json")


def configure():
    from dotenv import dotenv_values
    cfg=dotenv_values(ROOT/".env",encoding="utf-8-sig")
    assert (cfg.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") in (
        "https://api.deepseek.com","https://api.deepseek.com/v1")
    assert cfg.get("DEEPSEEK_MODEL","deepseek-flash")=="deepseek-flash"
    token=os.environ.get("DEEPSEEK_API_KEY") or cfg.get("DEEPSEEK_API_KEY")
    if not token:
        raise RuntimeError("Missing configured provider credential")
    os.environ["DEEPSEEK_API_KEY"]=token


def completion(raw):
    if not raw:
        return {}
    try:
        text=json.loads(raw)["choices"][0]["message"]["content"]
        output=json.loads(text)
        return output if isinstance(output,dict) else {}
    except (ValueError,TypeError,KeyError,IndexError):
        return {}


def dispatch(mode, box, body, remaining):
    key,amount=p.digest(p.encoded(body)),s.reserve(body)
    if amount>remaining:
        return None,dict(status="cap",request=key,reserve=amount,debit=0)
    charges=[]
    check={"slot":{"corex":dict(request=key,reserve=amount),"shared_first_call_ceiling":remaining}}
    try:
        raw=s.wire(box,"slot","corex",check,mode,charges,body)
    except Exception:
        journals=list(box.glob("slot_00/attempt_*/api.json"))
        if len(journals)!=1:
            raise
        meter=s.read(journals[0])
        unresolved=meter.get("blocked_unknown") or meter.get("unknown_reserved_tokens")
        receipts=meter.get("receipts",[])
        if not unresolved or len(receipts)!=1 or receipts[0].get("request_hash")!=key:
            raise
        assert receipts[0]["reserved_tokens"]==amount
        return None,dict(status="unknown",request=key,reserve=amount,debit=amount)
    charge=charges[0]
    return raw,dict(status="complete",request=key,response=charge["response"],
                    id_hash=charge["response_id_sha256"],usage=charge["usage"],
                    finish=charge["finish"],fingerprint=charge["fingerprint"],
                    reserve=amount,debit=charge["usage"]["total_tokens"])


class NoAdditionalAttempt(Exception):
    pass


def seed(method,row,public,body,raw):
    decision=None
    if raw:
        def respond(request):
            if request!=body:
                raise NoAdditionalAttempt()
            return raw
        try:
            decision,_=getattr(s,method)(row,public,respond)
        except NoAdditionalAttempt:
            pass
    val=completion(raw)
    reason=val.get("reason","")
    return dict(decision=decision,reason=reason[:700] if isinstance(reason,str) else "")


def run_case(mode,draw,row,public,registered,identify,learned):
    case=row["case"]
    box=OUT/"raw"/draw/case
    trace=source_trace(row,public,identify)
    receipts={}
    def call(stage,body,spent):
        raw,receipts[stage]=dispatch(mode,box/stage,body,CAP-spent)
        return raw
    seeds={}
    spent=0
    for method in ("corex","atap"):
        body=s.messages(method,row,public)
        assert registered["initial"][method]==dict(request=p.digest(p.encoded(body)),reserve=s.reserve(body))
        raw=call(method,body,spent)
        seeds[method]=seed(method,row,public,body,raw)
        spent+=receipts[method]["debit"]
    idx_digest=p.digest(p.encoded(trace.catalogue))
    assert idx_digest==registered["catalogue"]
    context=dict(index=trace.catalogue, initial=seeds)
    plan=completion(call("plan",p.request(p.PLAN,context),spent))
    spent+=receipts["plan"]["debit"]
    available=p.tests(plan,seeds,trace)
    key=p.stratum(seeds)
    first=learned["routes"][key] if learned else p.hand_route(key)
    order=[first]+[r for r in p.ROUTES if r!=first]
    routes={}
    for route in order:
        test,valid=available[route]
        pieces,sources=trace.open_sources(test)
        assert (sources["focus_chars"],sources["endpoint_chars"])==(registered["focus_chars"],registered["endpoint_chars"])
        payload=dict(context, test=test, focus=pieces["focus"], endpoint=pieces["endpoint"])
        observations=[]
        arm_spent=spent
        for role,instruction in (("read",p.READ),("verify",p.VERIFY+"\n"+p.READ)):
            stage=route+"_"+role
            obs=p.observation(completion(call(stage,p.request(instruction,payload),arm_spent)),test,pieces,trace)
            arm_spent+=receipts[stage]["debit"]
            observations.append(obs)
        routes[route]=dict(valid=valid,test_hash=p.digest(p.encoded(test)),slices=p.digest(p.encoded(pieces)),
            target_steps=[t["step"] for t in test["targets"]],sources=sources,obs=observations,
            decisions={v:p.decide(observations,seeds,valid,v) for v in p.VARIANTS},logical_debit=arm_spent)
        assert arm_spent<=CAP
    incumbent=seeds["corex"]["decision"] or seeds["atap"]["decision"]
    value=dict(case=case,group=row["group"],phase=row["phase"],draw=draw,
        seeds={k:v["decision"] for k,v in seeds.items()},incumbent=incumbent,stratum=key,
        first=first,selected=routes[first]["decisions"]["full"],routes=routes,receipts=receipts)
    path=OUT/mode/draw/(case+".json")
    if mode=="replay":
        assert value==s.read(OUT/"live"/draw/(case+".json"))
    s.write(path,value)
    return value


def run(mode,workers):
    index=verify_registration()
    if mode=="live":
        proof=s.read(OUT/"GITHUB_protocol.json")
        assert any(k.endswith("/PROTOCOL.json") for k in proof["checked_blobs"])
        configure()
    identify=initialize()
    rows=s.read(s.MASK/"inputs/cohort.json")
    publics=s.read(s.MASK/"inputs/public.json")
    def job(draw,row,learned):
        case=row["case"]
        with s.engine.e.durable.locked(OUT/"locks"/draw/case):
            path=OUT/mode/draw/(case+".json")
            if mode=="live" and path.exists():
                return s.read(path)
            return run_case(mode,draw,row,publics[case],index[case],identify,learned)
    policy_dir=OUT/("training" if mode=="live" else "training_replay")
    with s.protected(mode), matched.common_evidence("full"), ThreadPoolExecutor(max_workers=workers) as pool:
        learned={}
        all_results={d:{} for d in DRAWS}
        for phase in ("calibration","evaluation"):
            todo=[(d,r) for r in rows if r["phase"]==phase for d in DRAWS]
            tasks={pool.submit(job,d,r,learned.get(d)):(d,r["case"]) for d,r in todo}
            errors=[]
            for n, future in enumerate(as_completed(tasks),1):
                draw,case=tasks[future]
                try:
                    all_results[draw][case]=future.result()
                except Exception as exc:
                    import traceback
                    errors.append(dict(draw=draw,case=case,error=type(exc).__name__,
                                       frames=[f.name for f in traceback.extract_tb(exc.__traceback__)][-6:]))
                if n%20==0 or n==len(todo):
                    print(mode,phase,n,"/",len(todo),"errors",len(errors),flush=True)
            if errors:
                errors.sort(key=lambda x:(x["draw"],x["case"]))
                s.write(OUT/"interruptions"/(p.digest(p.encoded(errors))[:16]+".json"),errors)
                raise RuntimeError(f"Unresolved execution errors: {errors[:2]}")
            if phase=="calibration":
                for d in DRAWS:
                    calibration=[all_results[d][r["case"]] for r in rows if r["phase"]==phase]
                    learned[d]=p.fit(calibration)
                    s.write(policy_dir/(d+".json"),dict(policy=learned[d],inputs=p.digest(p.encoded(calibration))))
                    if mode=="replay":
                        assert (policy_dir/(d+".json")).read_bytes()==(OUT/"training"/(d+".json")).read_bytes()
    outputs={d:[all_results[d][r["case"]] for r in rows] for d in DRAWS}
    pin=s.write(OUT/("PREDICTIONS.json" if mode=="live" else "REPLAYED.json"),outputs)
    if mode=="replay":
        assert pin==hash_file(OUT/"PREDICTIONS.json")
    s.write(OUT/("FROZEN.json" if mode=="live" else "REPLAY_CHECK.json"),
            dict(predictions=pin,protocol=hash_file(OUT/"PROTOCOL.json"),
                 training={d:hash_file(policy_dir/(d+".json")) for d in DRAWS}))
    print(mode,"complete",len(rows)*len(DRAWS),pin,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("register","live","replay"))
    ap.add_argument("--workers",type=int,choices=range(1,33),default=16)
    args=ap.parse_args()
    if args.mode=="register":
        register()
    else:
        run(args.mode,args.workers)
