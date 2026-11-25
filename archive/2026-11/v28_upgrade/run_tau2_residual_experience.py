"""Native continuation ablation on sealed real-model repair traces."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import run_repair_comparison as comparison
import run_tau2_evidence_action_ablation as tail
from draft_rsi.repair_predicates import observed_permissions
from run_capability_pilot import read, sha, study
from run_repair import environment
from v28_rsi.additive_io import durable_save as save
from v28_rsi.additive_repair import NativeBudget
from v28_rsi.core import digest
from v28_rsi.executable_repair_skills import public_inputs
from v28_rsi.repair import RepairSession

SOURCE = "tau2_evidence_action_v2_live90_20261110"
TRAIN = "repair_full_180_94"
RUN = "tau2_residual_experience_native90_20261110"
ARMS = {"full":(True,True,True), "bottom_off":(False,True,True),
        "planner_experience_off":(True,False,True), "both_off":(False,False,True),
        "contrast_off":(True,True,False), "all_off":(False,False,False)}
CUMULATIVE = ("full","bottom_off","both_off","all_off")
FIXED_ORDER = ("wifi","permission","line")
TOOLS = {"wifi":"toggle_wifi_calling","permission":"grant_app_permission","line":"refuel_data"}
READ_COST = {"wifi":1,"permission":1,"line":4}
LOCAL_CAP = 6
REPLAY_CAP = 32
LINE_RE = re.compile(r"\bline_id='(L\d+)'\s+phone_number='(\d{3}-\d{3}-\d{4})'")
USAGE_RE = re.compile(r"'data_used_gb':\s*(\d+(?:\.\d+)?),\s*'data_limit_gb':\s*(\d+(?:\.\d+)?),\s*'data_refueling_gb':\s*(\d+(?:\.\d+)?)")
ACCOUNT_RE = re.compile(r"\bcustomer_id='(C\d+)'")
LINES_RE = re.compile(r"\bline_ids=\[((?:\s*'L\d+'\s*,?)+)\]")
WIFI_ON = "Wi-Fi Calling is currently turned ON."
WIFI_OFF = "Wi-Fi Calling is currently turned OFF."


def change(name, arguments=None, requestor="user"):
    return {"name":name,"requestor":requestor,"arguments":arguments or {}}


def mms(row):
    return row["family"]=="mms"


def training_receipts():
    source = study(TRAIN)
    protocol = read(source/"PROTOCOL.json")
    rows = read(source/"COHORT.json")
    for row in rows:
        i = row["ordinal"]
        if i>=90 or not mms(row):
            continue
        name,pin = list(protocol["case_files"][str(i)].items())[-1]
        path = Path(__file__).resolve().parent/name
        assert sha(path)==pin
        entry = read(path)
        if not entry.get("success") or not entry.get("best"):
            continue
        plan = entry["best"]["changes"] or []
        if any(a["name"] in TOOLS.values() for a in plan):
            yield row,path,plan


def train_one(item):
    row,path,plan = item
    env = environment(row["task_id"])
    baseline = env.execute(plan)
    assert baseline["success"]
    tested, necessary, permissions = [], [], []
    for route,tool in TOOLS.items():
        removed = [a for a in plan if a["name"]!=tool]
        if len(removed)==len(plan):
            continue
        tested.append(route)
        if not env.execute(removed)["success"]:
            necessary.append(route)
            if route=="permission":
                for i,a in enumerate(plan):
                    if a["name"]==tool and not env.execute(plan[:i]+plan[i+1:])["success"]:
                        permissions.append(a["arguments"]["permission"])
    return {"ordinal":row["ordinal"],"receipt":str(path.relative_to(Path(__file__).resolve().parent)),
            "receipt_sha256":sha(path),"routes_tested":tested,"necessary_routes":necessary,
            "necessary_permissions":sorted(set(permissions))}


def learn():
    with ThreadPoolExecutor(max_workers=3) as workers:
        receipts = list(workers.map(train_one,training_receipts()))
    counts = Counter(route for row in receipts for route in row["necessary_routes"])
    permissions = sorted({p for row in receipts for p in row["necessary_permissions"]})
    # The learned scheduler ranks the same routes by observed contribution per read.
    ranking = sorted(FIXED_ORDER,key=lambda route:-counts[route]/READ_COST[route])
    return {"training_receipts":receipts,"necessary_route_counts":dict(counts),
            "learned_order":ranking,"fixed_order":FIXED_ORDER,
            "permissions":permissions,"estimated_read_cost":READ_COST}


class RecordedModel:
    def __init__(self, folder, max_calls):
        self.folder, self.max_calls, self.calls = folder, max_calls, 0

    def generate(self, request):
        folder = self.folder/f"call_{self.calls:02d}"
        assert request==read(folder/"REQUEST.json"), f"Frozen request mismatch at {folder}"
        self.calls+=1
        return read(folder/"RESULT.json")


def archive_for(root, row, protocol, contrast=True):
    case = protocol["inputs"][str(row["ordinal"])]
    arm = "experience_off" if contrast else "contrast_off"
    folder = root/"cases"/str(row["ordinal"])/arm
    result = read(folder/"RESULT.json")
    if result["success"] or "context" not in case or not result.get("best") or not mms(row):
        assert not any("learned_pair" in x and x.get("outcome",{}).get("success")
                       for x in result.get("history",[]))
        return result,None,None
    upstream = read(Path(__file__).resolve().parent/case["upstream"])
    if not upstream.get("best"):
        return result,None,None
    if not contrast:
        # Recover the direct-diagnosis path before its old learned tail.
        # Replay only exact recorded requests. Re-run native tools to account
        # for the actual prefix charges without inheriting the old experience.
        ctx = read(Path(__file__).resolve().parent/case["context"])
        env = NativeBudget(environment(row["task_id"]),queries=tail.CAPS["queries"],replays=tail.CAPS["replays"])
        env.queries,env.replays = case["queries"],case["replays"]
        env.events = ctx["native_observations"]
        model = RecordedModel(folder/"model",min(tail.TAIL_CALLS,tail.CAPS["model_calls"]-case["calls"]))
        result, trials = tail.run_tail(model,env,ctx,upstream,False)
        comparison.verified_permission_continuation(env,result,trials,planned=True)
        result.update(queries=env.queries,replays=env.replays,recorded_model_calls=model.calls)
    return result,upstream,case


def actual_trials(result, upstream):
    trials = [upstream["best"],result["best"]]
    trials.extend(item["trial"] for item in upstream.get("feedback",[]) if item.get("trial"))
    trials.extend({"changes":item["response"]["changes"],"outcome":item["outcome"]}
                  for item in result.get("history",[]) if item.get("outcome")
                  and isinstance(item.get("response",{}).get("changes"),list))
    return {digest(t["changes"]):t for t in trials if isinstance(t.get("changes"),list)
            and not t.get("outcome",{}).get("errors")
            and t["outcome"].get("interventions_executed")==t["changes"]}


def select_anchor(trials):
    viable = [t for t in trials.values() if len(t["changes"])<=10
              and len(comparison.transport_witnesses(t))>=4]
    return min(viable,key=lambda t:(-len(comparison.transport_witnesses(t)),
                                    t["outcome"]["absolute_error"],len(t["changes"])),default=None)


class Feedback:
    def __init__(self, env, prior):
        self.env = env
        self.log = []
        self.cache = {}
        for step in prior.get("history",[]):
            for observed in step.get("observations",[]):
                q,v = observed.get("query"),observed.get("value")
                if q and v and v.get("state")=="fresh initial snapshot":
                    self.cache[digest(([],q))] = v

    def check(self, query, plan=()):
        key = digest((list(plan),query))
        if key in self.cache:
            return self.cache[key]
        if self.env.queries>=self.env.query_cap or (plan and self.env.replays>=self.env.replay_cap-1):
            return None
        args = query["name"],query["arguments"],query["requestor"]
        try:
            result = self.env.diagnose_after(list(plan),*args) if plan else self.env.diagnose(*args)
        except (TypeError,KeyError,ValueError,RuntimeError) as exc:
            self.log.append({"query":query,"error":type(exc).__name__})
            return None
        self.cache[key]=result
        self.log.append({"query":query,"scope":"after_anchor" if plan else "original","observation":result})
        return result


def text(observation):
    return observation.get("text","") if observation else ""


def append_before_verification(plan, actions):
    # Earlier reads remain valid history. Ensure the final check is after all edits.
    without_check = list(plan)
    if without_check and without_check[-1]["name"]=="can_send_mms":
        without_check.pop()
    return without_check+actions+[change("can_send_mms")]


def wifi_edit(feedback, plan):
    query = change("check_wifi_calling_status")
    observation = feedback.check(query,plan)
    if text(observation)!=WIFI_ON:
        return None
    return append_before_verification(plan,[change("toggle_wifi_calling")])


def permission_edit(feedback, plan, apps, knowledge):
    if len(apps)!=1 or not knowledge["permissions"]:
        return None
    app = next(iter(apps))
    query = change("check_app_permissions",{"app_name":app})
    permissions = observed_permissions(query,feedback.check(query,plan))
    if permissions is None:
        return None
    added = [change("grant_app_permission",{"app_name":app,"permission":p})
             for p in knowledge["permissions"] if p.casefold() not in permissions]
    return append_before_verification(plan,added) if added else None


def resolve_line(feedback, phone):
    customer = text(feedback.check(change("get_customer_by_phone",{"phone_number":phone},"assistant")))
    account, candidates = ACCOUNT_RE.search(customer), LINES_RE.search(customer)
    if not account or not candidates:
        return None
    for line in re.findall(r"L\d+",candidates[1]):
        details = text(feedback.check(change("get_details_by_id",{"id":line},"assistant")))
        matched = LINE_RE.search(details)
        if matched and matched.groups()==(line,phone):
            return {"customer_id":account[1],"line_id":line}
    return None


def line_edit(feedback, plan, public):
    if not public["phone"] or not public["allowed_gb"]:
        return None
    target = resolve_line(feedback,public["phone"])
    if not target:
        return None
    usage = text(feedback.check(change("get_data_usage",target,"assistant")))
    if f"'line_id': '{target['line_id']}'" not in usage:
        return None
    balance = USAGE_RE.search(usage)
    if not balance:
        return None
    used,limit,previous = map(float,balance.groups())
    spend = [a for a in plan if a["name"]=="refuel_data"]
    correct = all(all(a["arguments"].get(k)==v for k,v in target.items()) for a in spend)
    if used<limit+previous and not spend:
        return None
    if used>=limit+previous and spend and correct:
        return None
    kept = [a for a in plan if a["name"]!="refuel_data"]
    additions = ([change("refuel_data",dict(target,gb_amount=public["allowed_gb"]),"assistant")]
                 if used>=limit+previous else [])
    return append_before_verification(kept,additions)


def effect_verified(route, prior, changed):
    outcome = changed["outcome"]
    if outcome.get("errors") or outcome.get("interventions_executed")!=changed["changes"]:
        return False
    if not comparison.transport_witnesses(changed)>=comparison.transport_witnesses(prior):
        return False
    receipts = outcome["tool_results"]
    if route=="wifi":
        switches = [r["result"] for r in receipts if r["name"]==TOOLS[route]]
        return bool(switches) and switches[-1].startswith("Wi-Fi Calling is now OFF.")
    if route=="permission":
        return any(r["name"]==TOOLS[route] and "granted to app" in r["result"] for r in receipts)
    if route=="line":
        spend = [r for r in receipts if r["name"]==TOOLS[route]]
        return not spend or all("Successfully added " in r["result"] for r in spend)
    return False


def run_branch(row,prior,trials,anchor,knowledge,bottom,planner):
    before_q,before_r=prior["queries"],prior["replays"]
    env=NativeBudget(environment(row["task_id"]),queries=min(32,before_q+LOCAL_CAP),
                     replays=min(REPLAY_CAP,before_r+LOCAL_CAP))
    env.queries,env.replays=before_q,before_r
    feedback=Feedback(env,prior)
    public=public_inputs(env.public_instructions)
    apps={a["arguments"]["app_name"] for t in trials.values() for a,receipt in
          zip(t["outcome"]["interventions_executed"],t["outcome"]["tool_results"])
          if a["name"]==receipt["name"]=="grant_app_permission" and "granted to app" in receipt["result"]}
    tested, best, steps = dict(trials),anchor,[]
    order = knowledge["learned_order"] if planner else FIXED_ORDER
    for route in order:
        if env.replays>=env.replay_cap or best["outcome"]["success"]:
            break
        plan=best["changes"]
        if route=="wifi":
            candidate=wifi_edit(feedback,plan)
        elif route=="permission":
            candidate=permission_edit(feedback,plan,apps,knowledge)
        else:
            candidate=line_edit(feedback,plan,public)
        event={"route":route,"anchor_hash":digest(plan),"candidate_proposed":candidate is not None}
        steps.append(event)
        if not candidate or len(candidate)>10 or digest(candidate)==digest(plan):
            continue
        key=digest(candidate)
        known=tested.get(key)
        if known:
            outcome=known["outcome"]
            event["reused_native_receipt"]=True
        else:
            try:
                outcome=env.execute(candidate)
            except (TypeError,KeyError,ValueError,RuntimeError) as exc:
                event["contract_error"]=type(exc).__name__
                continue
        current={"changes":candidate,"outcome":outcome}
        tested[key]=current
        effect=effect_verified(route,best,current)
        better=RepairSession.quality(current)<RepairSession.quality(best)
        accepted=better or (bottom and effect)
        event.update(candidate=current,verified_effect=effect,kept=accepted,
                     retained_without_lower_error=bool(accepted and not better))
        if accepted:
            best=current
    return {"success":bool(best["outcome"]["success"]),"best":best,"routes":steps,
            "public_reads":feedback.log,"added_queries":env.queries-before_q,"added_replays":env.replays-before_r}


def execute():
    source=study(SOURCE)
    out=study(RUN)
    assert read(source/"STATUS.json")["stage"]=="complete"
    assert sha(source/"PREDICTIONS.json")==read(source/"PREDICTIONS_FROZEN.json")["sha256"]
    protocol=read(source/"PROTOCOL.json")
    rows=read(source/"COHORT.json")
    assert [r["ordinal"] for r in rows]==list(range(90,180))
    out.mkdir(exist_ok=False)
    snapshot=out/"code_snapshot"
    snapshot.mkdir()
    script=Path(__file__).resolve()
    (snapshot/script.name).write_bytes(script.read_bytes())
    save(out/"STATUS.json",{"stage":"training","n":len(rows),"completed":0})
    knowledge=learn()
    save(out/"PROTOCOL.json",{"source":SOURCE,"source_predictions_sha256":sha(source/"PREDICTIONS.json"),
        "source_protocol_sha256":sha(source/"PROTOCOL.json"),"code_sha256":sha(script),
        "knowledge":knowledge,"arms":ARMS,"cumulative":CUMULATIVE,
        "added_native_per_case":{"queries":LOCAL_CAP,"replays":LOCAL_CAP},
        "total_native_per_case":{"queries":32,"replays":32,"actions_per_replay":10},
        "model_calls":0,"scope":"Same sealed real-model upstream. Native residual repair only; historical development cohort."})
    def task(row):
        i=row["ordinal"]
        archives = {}
        for contrast in (True,False):
            prior,upstream,_ = archive_for(source,row,protocol,contrast)
            trials = actual_trials(prior,upstream) if upstream else {}
            archives[contrast]=(prior,trials,select_anchor(trials))
        result={"ordinal":i,"sealed_source_success":archives[True][0]["success"],
                "sealed_direct_source_success":archives[False][0]["success"],
                "eligible":archives[True][2] is not None,
                "direct_eligible":archives[False][2] is not None}
        for arm,(bottom,planner,contrast) in ARMS.items():
            prior,trials,anchor=archives[contrast]
            record=run_branch(row,prior,trials,anchor,knowledge,bottom,planner) if anchor else {"success":prior["success"]}
            save(out/"cases"/str(i)/arm/"RESULT.json",record)
            result[arm]={"success":record["success"],"added_queries":record.get("added_queries",0),
                         "added_replays":record.get("added_replays",0),
                         "retained_effects":sum(e.get("retained_without_lower_error",False) for e in record.get("routes",[]))}
        return result
    predictions=[]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for result in workers.map(task,rows):
            predictions.append(result)
            save(out/"PREDICTIONS_PARTIAL.json",predictions)
            save(out/"STATUS.json",{"stage":"running","n":len(rows),"completed":len(predictions)})
            if result["eligible"]:
                print("RESIDUAL",result["ordinal"],{a:result[a]["success"] for a in ARMS},flush=True)
    save(out/"PREDICTIONS.json",predictions)
    save(out/"PREDICTIONS_FROZEN.json",{"sha256":sha(out/"PREDICTIONS.json")})
    report={"n":len(rows),"model_calls":0,"eligible":sum(r["eligible"] for r in predictions),
            "direct_eligible":sum(r["direct_eligible"] for r in predictions),
            "sealed_source_success":sum(r["sealed_source_success"] for r in predictions),
            "sealed_direct_source_success":sum(r["sealed_direct_source_success"] for r in predictions),
            "cumulative":CUMULATIVE,"arms":{}}
    for arm in ARMS:
        report["arms"][arm]={"success":sum(r[arm]["success"] for r in predictions),
            "new_successes":[r["ordinal"] for r in predictions if r[arm]["success"] and
                             not r["sealed_source_success" if ARMS[arm][2] else "sealed_direct_source_success"]],
            "only_full":[r["ordinal"] for r in predictions if r["full"]["success"] and not r[arm]["success"]],
            "only_ablation":[r["ordinal"] for r in predictions if r[arm]["success"] and not r["full"]["success"]],
            **{k:sum(r[arm][k] for r in predictions) for k in ("added_queries","added_replays","retained_effects")}}
    save(out/"RESULTS.json",report)
    save(out/"STATUS.json",{"stage":"complete","n":len(rows),"completed":len(rows)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("execute",))
    parser.parse_args()
    execute()
