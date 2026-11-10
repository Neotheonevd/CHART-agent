"""Matched native comparison of fixed and evidence-budgeted repair planners."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import run_tau2_residual_experience as residual
from draft_rsi.repair_predicates import observed_permissions
from run_capability_pilot import read, sha, study
from run_repair import environment
from v28_rsi.additive_io import durable_save as save
from v28_rsi.additive_repair import NativeBudget
from v28_rsi.core import digest
from v28_rsi.executable_repair_skills import public_inputs
from v28_rsi.repair import RepairSession

RUN = "tau2_adaptive_evidence_planner_native90_20261110"
JOINT_RUN = "tau2_joint_evidence_planner_native90_20261110"
JOINT_NO_MEMORY_RUN = "tau2_joint_evidence_planner_noprior_native90_20261110"
ARMS = ("adaptive","fixed")
IDENTITY_READS = {"get_customer_by_phone","get_details_by_id"}
INDEXED_READS = IDENTITY_READS | {"get_data_usage","check_app_status","check_installed_apps",
                                "check_app_permissions","check_wifi_calling_status"}


class Evidence(residual.Feedback):
    def __init__(self, env, prior, upstream, trials):
        super().__init__(env,prior)
        self.origins = {}
        self.trials = trials
        for record in upstream.get("records",[]):
            request=record.get("request")
            if not request:
                continue
            payload=json.loads(request["messages"][1]["content"])
            for item in payload.get("available_actual_readonly_observations",[]):
                query,value=item.get("query"),item.get("observation")
                if query and isinstance(value,dict) and value.get("state")=="fresh initial snapshot":
                    self.index(query,value,"upstream_original_observation")
        for trial in trials.values():
            out=trial["outcome"]
            safe_identity=True
            safe_usage=True
            for action,receipt in zip(out["interventions_executed"],out["tool_results"],strict=True):
                name=action["name"]
                if receipt.get("mutating") and action["requestor"]=="assistant":
                    safe_identity=safe_identity and name=="refuel_data"
                    safe_usage=False
                if (name in IDENTITY_READS and safe_identity) or (name=="get_data_usage" and safe_usage):
                    self.index(action,{"text":receipt["result"]},"same_case_native_receipt")

    def index(self, query, observation, source):
        if query["name"] not in INDEXED_READS or not isinstance(observation.get("text"),str):
            return
        key=digest(([],query))
        if key not in self.cache:
            self.cache[key]=observation
            self.origins[key]=source

    def cached(self, query, plan=()):
        return self.cache.get(digest((list(plan),query)))

    def check(self, query, plan=()):
        key=digest((list(plan),query))
        if key in self.origins:
            self.log.append({"query":query,"scope":"original","reused_receipt":self.origins[key],
                             "observation":self.cache[key]})
        return super().check(query,plan)

    def post_effect(self, trial, name, other_mutations):
        receipts=trial["outcome"]["tool_results"]
        for i,receipt in enumerate(receipts):
            if receipt["name"]==name and not any(
                    x.get("mutating") and x["name"] not in other_mutations for x in receipts[i+1:]):
                yield receipt


def app_name(evidence, trials, public):
    apps={a["arguments"]["app_name"] for t in trials.values() for a,r in
          zip(t["outcome"]["interventions_executed"],t["outcome"]["tool_results"],strict=True)
          if a["name"]==r["name"]=="grant_app_permission" and "granted to app" in r["result"]}
    if len(apps)==1:
        return next(iter(apps))
    if apps or "messaging app" not in public["goal_text"].casefold():
        return None
    query=residual.change("check_installed_apps")
    value=residual.text(evidence.check(query))
    installed=value.partition(":")[2]
    return "messaging" if re.search(r"\bmessaging\b",installed,re.I) else None


def established_permission(evidence, trial, app, required):
    receipts=evidence.post_effect(trial,"grant_app_permission",
                                 {"grant_app_permission","refuel_data","toggle_wifi_calling"})
    granted=set()
    for receipt in receipts:
        match=re.match(r"Success\. Permission '([^']+)' granted to app '([^']+)'\.",receipt["result"])
        if match and match[2]==app:
            granted.add(match[1].casefold())
    return set(required)<=granted


def known_wifi(evidence, trial):
    receipts=list(evidence.post_effect(trial,"toggle_wifi_calling",{"refuel_data","grant_app_permission"}))
    if receipts:
        message=receipts[-1]["result"]
        if message.startswith("Wi-Fi Calling is now OFF."):
            return residual.WIFI_OFF
        if message.startswith("Wi-Fi Calling is now ON."):
            return residual.WIFI_ON
    query=residual.change("check_wifi_calling_status")
    return residual.text(evidence.cached(query,trial["changes"]))


def line_evidence(evidence, public, plan):
    if not public["phone"] or not public["allowed_gb"]:
        return "unresolved",None
    phone=public["phone"]
    customer=residual.text(evidence.check(residual.change("get_customer_by_phone",{"phone_number":phone},"assistant")))
    account,lines=residual.ACCOUNT_RE.search(customer),residual.LINES_RE.search(customer)
    if not account or not lines:
        return "unresolved",None
    candidates=re.findall(r"L\d+",lines[1])
    lookups=[(line,residual.change("get_details_by_id",{"id":line},"assistant")) for line in candidates]
    # Existing exact identity receipts come first, even if the line is last in the account.
    lookups.sort(key=lambda item:evidence.cached(item[1]) is None)
    target=None
    for line,query in lookups:
        observed=residual.LINE_RE.search(residual.text(evidence.check(query)))
        if observed and observed.groups()==(line,phone):
            target={"customer_id":account[1],"line_id":line}
            break
    if target is None:
        return "unresolved",None
    usage=residual.text(evidence.check(residual.change("get_data_usage",target,"assistant")))
    balance=residual.USAGE_RE.search(usage)
    if not balance or f"'line_id': '{target['line_id']}'" not in usage:
        return "unresolved",None
    used,limit,extra=map(float,balance.groups())
    paid=[a for a in plan if a["name"]=="refuel_data"]
    correct=bool(paid) and all(all(a["arguments"].get(k)==v for k,v in target.items()) for a in paid)
    exhausted=used>=limit+extra
    if (exhausted and correct) or (not exhausted and not paid):
        return "refuted",None
    keep=[a for a in plan if a["name"]!="refuel_data"]
    add=([residual.change("refuel_data",dict(target,gb_amount=public["allowed_gb"]),"assistant")]
         if exhausted else [])
    return "supported",residual.append_before_verification(keep,add)


def assess(route, evidence, trial, trials, public, knowledge):
    plan=trial["changes"]
    if route=="wifi":
        query=residual.change("check_wifi_calling_status")
        value=known_wifi(evidence,trial) or residual.text(evidence.check(query,plan))
        if value==residual.WIFI_OFF:
            return "refuted",None
        if value==residual.WIFI_ON:
            return "supported",residual.append_before_verification(plan,[residual.change("toggle_wifi_calling")])
        return "unresolved",None
    if route=="permission":
        app=app_name(evidence,trials,public)
        if not app or not knowledge["permissions"]:
            return "unresolved",None
        required=knowledge["permissions"]
        if established_permission(evidence,trial,app,required):
            return "refuted",None
        query=residual.change("check_app_permissions",{"app_name":app})
        current=observed_permissions(query,evidence.check(query,plan))
        if current is None:
            return "unresolved",None
        changes=[residual.change("grant_app_permission",{"app_name":app,"permission":p})
                 for p in required if p.casefold() not in current]
        return ("supported",residual.append_before_verification(plan,changes)) if changes else ("refuted",None)
    return line_evidence(evidence,public,plan)


def line_depth(evidence, public):
    if not public["phone"] or not public["allowed_gb"]:
        return None
    query=residual.change("get_customer_by_phone",{"phone_number":public["phone"]},"assistant")
    data=evidence.cached(query)
    if not data:
        return residual.READ_COST["line"]
    value=residual.text(data)
    account,lines=residual.ACCOUNT_RE.search(value),residual.LINES_RE.search(value)
    if not account or not lines:
        return None
    unread=0
    for line in re.findall(r"L\d+",lines[1]):
        q=residual.change("get_details_by_id",{"id":line},"assistant")
        detail=evidence.cached(q)
        if not detail:
            unread+=1
            continue
        hit=residual.LINE_RE.search(residual.text(detail))
        if hit and hit.groups()==(line,public["phone"]):
            usage=residual.change("get_data_usage",{"customer_id":account[1],"line_id":line},"assistant")
            return int(evidence.cached(usage) is None)
    return unread+1 if unread else None


def rank_routes(routes,evidence,trial,public,knowledge,adaptive):
    if not adaptive:
        return [(r,None) for r in knowledge["learned_order"] if r in routes]
    costs={"wifi":0 if known_wifi(evidence,trial) else 1,"permission":1,
           "line":line_depth(evidence,public)}
    left=evidence.env.query_cap-evidence.env.queries
    feasible=[r for r in routes if costs[r] is not None and costs[r]<=left]
    learned=knowledge["necessary_route_counts"]
    return sorted(((r,costs[r]) for r in feasible),
                  key=lambda x:(-(learned.get(x[0],0)+1)/(x[1]+1),knowledge["learned_order"].index(x[0])))


def next_anchor(trials,used,adaptive):
    options=[t for key,t in trials.items() if key not in used and not t["outcome"]["success"]
             and len(residual.comparison.transport_witnesses(t))>=4 and len(t["changes"])<10]
    if not adaptive:
        return residual.select_anchor({digest(t["changes"]):t for t in options})
    def rank(t):
        out=t["outcome"]
        effects={r["name"] for r in out["tool_results"] if r.get("mutating")
                 and r["name"] in residual.TOOLS.values()}
        return (out["absolute_error"],-len(effects),-len(residual.comparison.transport_witnesses(t)),len(t["changes"]))
    return min(options,key=rank,default=None)


def run(row,prior,upstream,trials,anchor,knowledge,adaptive):
    before_q,before_r=prior["queries"],prior["replays"]
    env=NativeBudget(environment(row["task_id"]),queries=min(32,before_q+residual.LOCAL_CAP),
                     replays=min(32,before_r+residual.LOCAL_CAP))
    env.queries,env.replays=before_q,before_r
    evidence=Evidence(env,prior,upstream,trials)
    public=public_inputs(env.public_instructions)
    tested,visited,steps=dict(trials),set(),[]
    current=best=anchor
    routes=set(residual.FIXED_ORDER)
    switched=False
    while env.replays<env.replay_cap and not best["outcome"]["success"]:
        visited.add(digest(current["changes"]))
        choices=rank_routes(routes,evidence,current,public,knowledge,adaptive)
        if not choices:
            if switched or env.queries>=env.query_cap:
                break
            alternate=next_anchor(trials,visited,adaptive)
            if not alternate:
                break
            steps.append({"event":"switch_explanation_anchor","from":digest(current["changes"]),
                          "to":digest(alternate["changes"]),"queries_left":env.query_cap-env.queries})
            current,routes,switched=alternate,set(residual.FIXED_ORDER),True
            continue
        route,depth=choices[0]
        routes.remove(route)
        queries=env.queries
        state,candidate=assess(route,evidence,current,trials,public,knowledge)
        step={"event":"assess_explanation","route":route,"premise_state":state,
              "anchor_sha256":digest(current["changes"]),"planned_read_depth":depth,
              "actual_new_reads":env.queries-queries}
        steps.append(step)
        if not candidate or len(candidate)>10 or digest(candidate)==step["anchor_sha256"]:
            continue
        key=digest(candidate)
        try:
            outcome=tested[key]["outcome"] if key in tested else env.execute(candidate)
        except (ValueError,TypeError,KeyError,RuntimeError) as exc:
            step["error"]=type(exc).__name__
            continue
        revision={"changes":candidate,"outcome":outcome}
        step["native_candidate"]=revision
        step["reused_native_receipt"]=key in tested
        tested[key]=revision
        retained=RepairSession.quality(revision)<RepairSession.quality(current) or residual.effect_verified(route,current,revision)
        step["retained"]=retained
        if retained:
            current=revision
        if RepairSession.quality(revision)<RepairSession.quality(best):
            best=revision
    return {"success":bool(best["outcome"]["success"]),"best":best,"planning":steps,
            "observations":evidence.log,"added_queries":env.queries-before_q,"added_replays":env.replays-before_r}


def prefetch_joint(evidence, anchor, trials, public, knowledge):
    """Observe independent premises on one scoped state and charge all the reads."""
    plan=anchor["changes"]
    if not plan or evidence.env.replay_cap-evidence.env.replays<2:
        return
    queries=[]
    wifi=residual.change("check_wifi_calling_status")
    if not known_wifi(evidence,anchor):
        queries.append(wifi)
    app=app_name(evidence,trials,public)
    if app and knowledge["permissions"] and not established_permission(evidence,anchor,app,knowledge["permissions"]):
        permission=residual.change("check_app_permissions",{"app_name":app})
        if not evidence.cached(permission,plan):
            queries.append(permission)
    prefix=plan[:-1] if plan[-1]["name"]=="can_send_mms" else plan
    if len(queries)<2 or len(prefix)+len(queries)>10 or evidence.env.query_cap-evidence.env.queries<len(queries):
        return
    evidence.env.queries+=len(queries)
    try:
        observed=evidence.env.execute(prefix+queries)
    except (ValueError,TypeError,KeyError,RuntimeError) as exc:
        evidence.log.append({"event":"joint_read_error","error":type(exc).__name__})
        return
    if observed.get("errors") or observed.get("interventions_executed")!=prefix+queries:
        return
    for query,receipt in zip(queries,observed["tool_results"][-len(queries):],strict=True):
        if receipt["name"]!=query["name"] or receipt["requestor"]!=query["requestor"]:
            continue
        value={"text":receipt["result"],"state":"after replayed intervention"}
        evidence.cache[digest((plan,query))]=value
        evidence.log.append({"query":query,"scope":"after_anchor","joint_scoped_replay":True,"observation":value})


def run_joint(row,prior,upstream,trials,anchor,knowledge,*,policy=None,bottom=True):
    """Test a supported conjunction, then spend the reserve on a competing anchor."""
    before_q,before_r=prior["queries"],prior["replays"]
    env=NativeBudget(environment(row["task_id"]),queries=min(32,before_q+residual.LOCAL_CAP),
                     replays=min(32,before_r+residual.LOCAL_CAP))
    env.queries,env.replays=before_q,before_r
    evidence=Evidence(env,prior,upstream,trials)
    public=public_inputs(env.public_instructions)
    tested,visited,steps=dict(trials),set(),[]
    current=best=anchor
    policy=policy or {}
    max_anchors=policy.get("max_anchors",2)
    for round_index in range(max_anchors):
        if current is None or best["outcome"]["success"] or env.replays>=env.replay_cap:
            break
        anchor_hash=digest(current["changes"])
        visited.add(anchor_hash)
        if round_index:
            steps.append({"event":"switch_explanation_anchor","to":anchor_hash,
                          "queries_left":env.query_cap-env.queries})
        prefetch_joint(evidence,current,trials,public,knowledge)
        remaining=set(residual.FIXED_ORDER)
        supported={}
        while remaining:
            choices=rank_routes(remaining,evidence,current,public,knowledge,True)
            if not choices:
                break
            route,depth=choices[0]
            if (policy.get("ready_after") and len(supported)>=policy["ready_after"]
                    and depth>=policy["minimum_read_depth"]):
                steps.append({"event":"evidence_sufficient","anchor_sha256":anchor_hash,
                              "supported_routes":list(supported),"deferred_route":route,
                              "remaining_read_depth":depth,"queries_left":env.query_cap-env.queries})
                break
            remaining.remove(route)
            before=env.queries
            state,candidate=assess(route,evidence,current,trials,public,knowledge)
            steps.append({"event":"assess_explanation","route":route,"premise_state":state,
                          "anchor_sha256":anchor_hash,"planned_read_depth":depth,
                          "actual_new_reads":env.queries-before})
            if candidate and digest(candidate)!=anchor_hash and len(candidate)<=10:
                supported[route]=candidate
        if supported:
            original=current["changes"]
            prefix_len=len(original)-int(bool(original) and original[-1]["name"]=="can_send_mms")
            base=supported.get("line",residual.append_before_verification(original,[]))
            additions=[a for route in ("permission","wifi") if route in supported
                       for a in supported[route][prefix_len:-1]]
            conjunction=residual.append_before_verification(base,additions)
            proposals=[conjunction] if bottom and len(conjunction)<=10 else []
            proposals.extend(supported.values())
            for proposal in proposals:
                key=digest(proposal)
                if key in visited or env.replays>=env.replay_cap:
                    continue
                visited.add(key)
                try:
                    outcome=tested[key]["outcome"] if key in tested else env.execute(proposal)
                except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                    steps.append({"event":"test_explanation","anchor_sha256":anchor_hash,"error":type(exc).__name__})
                    continue
                trial={"changes":proposal,"outcome":outcome}
                tested[key]=trial
                steps.append({"event":"test_explanation","anchor_sha256":anchor_hash,
                              "joint":bottom and proposal==conjunction and len(supported)>1,
                              "native_candidate":trial})
                if RepairSession.quality(trial)<RepairSession.quality(best):
                    best=trial
                if best["outcome"]["success"]:
                    break
                switch=policy.get("switch_after")
                stalled=outcome["absolute_error"]>=current["outcome"]["absolute_error"]
                if (switch and bottom and proposal==conjunction and len(supported)>1
                        and (switch=="failure" or stalled) and round_index+1<max_anchors
                        and next_anchor(trials,visited,True)):
                    steps.append({"event":"failure_prompted_switch","anchor_sha256":anchor_hash,
                                  "anchor_error":current["outcome"]["absolute_error"],
                                  "candidate_error":outcome["absolute_error"]})
                    break
                # Preserve one replay to test the competing explanation.
                if env.replays>=env.replay_cap-1:
                    break
        current=next_anchor(trials,visited,True)
    return {"success":bool(best["outcome"]["success"]),"best":best,"planning":steps,
            "observations":evidence.log,"added_queries":env.queries-before_q,"added_replays":env.replays-before_r}


def execute(joint=False, planner_memory=True):
    source, previous=study(residual.SOURCE),study(residual.RUN)
    run_name=(JOINT_RUN if planner_memory else JOINT_NO_MEMORY_RUN) if joint else RUN
    out=study(run_name)
    arms=("joint",) if joint else ARMS
    protocol=read(source/"PROTOCOL.json")
    rows=read(source/"COHORT.json")
    knowledge=read(previous/"PROTOCOL.json")["knowledge"]
    if not planner_memory:
        knowledge={**knowledge,"necessary_route_counts":{},"learned_order":list(residual.FIXED_ORDER)}
    for run_path in (source,previous):
        assert read(run_path/"STATUS.json")["stage"]=="complete"
        assert sha(run_path/"PREDICTIONS.json")==read(run_path/"PREDICTIONS_FROZEN.json")["sha256"]
    assert [r["ordinal"] for r in rows]==list(range(90,180))
    legacy={r["ordinal"]:r["full"]["success"] for r in read(previous/"PREDICTIONS.json")}
    fixed={}
    if joint:
        old=study(RUN)
        assert read(old/"STATUS.json")["stage"]=="complete"
        assert sha(old/"PREDICTIONS.json")==read(old/"PREDICTIONS_FROZEN.json")["sha256"]
        fixed={r["ordinal"]:r["fixed"] for r in read(old/"PREDICTIONS.json")}
    out.mkdir(exist_ok=False)
    script=Path(__file__).resolve()
    snapshot=out/"code_snapshot"
    snapshot.mkdir()
    for path in (script,Path(residual.__file__),Path(residual.comparison.__file__)):
        (snapshot/path.name).write_bytes(path.read_bytes())
    save(out/"PROTOCOL.json",{"arms":arms,"model_calls":0,"tail_source":residual.SOURCE,
        "tail_predictions_sha256":sha(source/"PREDICTIONS.json"),"previous_comparison_sha256":sha(previous/"PREDICTIONS.json"),
        "planner_memory":planner_memory,
        "knowledge":knowledge,"added_native_caps":{"queries":residual.LOCAL_CAP,"replays":residual.LOCAL_CAP},
        "code":{p.name:sha(p) for p in snapshot.iterdir()},"scope":"Same sealed live model traces; held local budgets; reused development cohort."})
    def task(row):
        i=row["ordinal"]
        prior,upstream,_=residual.archive_for(source,row,protocol)
        trials=residual.actual_trials(prior,upstream) if upstream else {}
        anchor=residual.select_anchor(trials)
        item={"ordinal":i,"previous_planner":legacy[i],"sealed_success":prior["success"],"eligible":anchor is not None}
        if joint:
            item["fixed"]=fixed[i]
        for arm in arms:
            if anchor:
                result=(run_joint(row,prior,upstream,trials,anchor,knowledge) if joint else
                        run(row,prior,upstream,trials,anchor,knowledge,arm=="adaptive"))
            else:
                result={"success":prior["success"]}
            save(out/"cases"/str(i)/arm/"RESULT.json",result)
            item[arm]={k:result.get(k,0) for k in ("success","added_queries","added_replays")}
            item[arm]["anchor_switches"]=sum(x["event"]=="switch_explanation_anchor" for x in result.get("planning",[]))
        return item
    predictions=[]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for item in workers.map(task,rows):
            predictions.append(item)
            save(out/"PREDICTIONS_PARTIAL.json",predictions)
            save(out/"STATUS.json",{"stage":"running","n":len(rows),"completed":len(predictions)})
    save(out/"PREDICTIONS.json",predictions)
    save(out/"PREDICTIONS_FROZEN.json",{"sha256":sha(out/"PREDICTIONS.json")})
    report={"n":len(rows),"model_calls":0,"eligible":sum(x["eligible"] for x in predictions),
            "sealed_success":sum(x["sealed_success"] for x in predictions),
            "previous_planner":sum(x["previous_planner"] for x in predictions),"arms":{}}
    compared=("joint","fixed") if joint else ARMS
    for a in compared:
        report["arms"][a]={k:sum(r[a][k] for r in predictions)
                           for k in ("success","added_queries","added_replays","anchor_switches")}
        report["arms"][a]["only_this"]=[r["ordinal"] for r in predictions
            if r[a]["success"] and not r[next(b for b in compared if b!=a)]["success"]]
        report["arms"][a]["gain_vs_previous"]=[r["ordinal"] for r in predictions if r[a]["success"] and not r["previous_planner"]]
        report["arms"][a]["loss_vs_previous"]=[r["ordinal"] for r in predictions if not r[a]["success"] and r["previous_planner"]]
    save(out/"RESULTS.json",report)
    save(out/"STATUS.json",{"stage":"complete","n":len(rows),"completed":len(rows)})
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("execute","joint","joint-no-memory"))
    stage=parser.parse_args().stage
    execute(joint=stage!="execute",planner_memory=stage!="joint-no-memory")
