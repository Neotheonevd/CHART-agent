"""Train a one-query investigation rule on native Telecom counterfactuals and test residual repair."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import socket
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import choose_probe

DEFAULT_SRC=ROOT.parent/"ceri-research/src/tau2_v012_40f46d35"
DEFAULT_OUT=ROOT/"runs/tau2_evidence_choice_20261119_01"
REV="40f46d3540dc95aca145ddecb0464fdd9a1e8c15"
FAULTS={
    "airplane":(("turn_airplane_mode_on",{}),[("toggle_airplane_mode",{})]),
    "apn_mms":(("break_apn_mms_setting",{}),[("reset_apn_settings",{}),("reboot_device",{})]),
    "data_disabled":(("turn_data_off",{}),[("toggle_data",{})]),
    "sim_unseated":(("unseat_sim_card",{}),[("reseat_sim_card",{})]),
    "sms_permission":(("remove_app_permission",{"app_name":"messaging","permission":"sms"}),[("grant_app_permission",{"app_name":"messaging","permission":"sms"})]),
    "storage_permission":(("remove_app_permission",{"app_name":"messaging","permission":"storage"}),[("grant_app_permission",{"app_name":"messaging","permission":"storage"})]),
    "wifi_mms":(("set_wifi_calling",{"enabled":True,"mms_over_wifi":True}),[("toggle_wifi_calling",{})]),
}
PROBES={q:{} for q in ("can_send_mms","check_status_bar","check_network_status","check_sim_status",
                         "check_apn_settings","check_wifi_calling_status")}
PROBES["check_app_permissions"]={"app_name":"messaging"}
ARMS=("terminal","global","manual_left","manual_right","pair","no_residual","unconditional_both")


def data(raw):
    return json.loads(raw.read_bytes())


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def seal(file,value):
    raw=canonical(value)
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        assert raw==file.read_bytes(),str(file)
    else:
        tmp=file.with_suffix(file.suffix+".pending")
        tmp.write_bytes(raw)
        tmp.replace(file)
    return digest(raw)


def source_digest(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def pins(official):
    files = list((official / "src/tau2").rglob("*.py"))
    domain = official / "data/tau2/domains/telecom"
    files.extend(domain.glob("*.json"))
    files.extend(domain.glob("*.toml"))
    files.extend(domain.glob("*.md"))
    if not (domain / "tasks_small.json").is_file() or not (official / "src/tau2/domains/telecom/user_tools.py").is_file():
        raise FileNotFoundError("Supply the pinned upstream repository with its Telecom task and source files")
    return {p.relative_to(official).as_posix(): source_digest(p) for p in sorted(files)}


def start(official,deps):
    if deps:
        sys.path.insert(0,str(deps.resolve()))
    sys.path.insert(0,str(official/"src"))
    os.environ["TAU2_DATA_DIR"]=str(official/"data")
    from loguru import logger
    logger.remove()
    with patch("dotenv.load_dotenv",return_value=False),patch.dict(sys.modules,{"polars":None}):
        from tau2.domains.telecom.environment import get_environment, get_tasks, get_tasks_small
        from tau2.data_model.message import ToolCall
        from tau2.data_model.tasks import EnvFunctionCall
    return get_environment, {"training":get_tasks,"evaluation":get_tasks_small}, ToolCall, EnvFunctionCall


def state(env):
    return digest(canonical([env.tools.db.model_dump(mode="json"),env.user_tools.db.model_dump(mode="json")]))


def user(env, name, args):
    reply=env.get_response(ToolCall(id="native-evidence",requestor="user",name=name,arguments=args))
    if reply.error:
        raise ValueError("Native user tool failed: "+name)
    return reply.content


def healthy(env):
    word=user(env,"can_send_mms",{})
    choices={"Your messaging app can send MMS messages.":True,"Your messaging app cannot send MMS messages.":False}
    return choices[word]


def checkpoints(split):
    unique,scheduled={},[]
    for task in loaders[split]():
        case=digest(task.id.encode())
        env=create_env()
        init=task.initial_state
        env.set_state(init.initialization_data, init.initialization_actions, deepcopy(init.message_history or []))
        actions=task.evaluation_criteria.actions or []
        errors=0
        for i,action in enumerate(actions):
            reply=env.get_response(ToolCall(id="setup"+str(i),name=action.name,arguments=action.arguments,requestor=action.requestor))
            errors+=int(reply.error)
        restored=healthy(env)
        sid=state(env)
        visible=digest(canonical(env.user_tools.db.model_dump(mode="json")))
        scheduled.append(dict(task=case,checkpoint=sid,device=visible,setup_steps=len(actions),setup_errors=errors,healthy=restored))
        if restored and sid not in unique:
            unique[sid]=env
    return scheduled,unique


def inject(env,fault):
    name,args=FAULTS[fault][0]
    env.run_env_function_call(EnvFunctionCall(env_type="user",func_name=name,arguments=args))


def repair(env,fault,receipts):
    for name,args in FAULTS[fault][1]:
        reply = user(env, name, args)
        receipts.append(dict(tool=name, receipt=choose_probe.fingerprint(reply), state_after=state(env),
                             mms_after=healthy(env)))
    return healthy(env)


def observations(env):
    before=state(env)
    result={}
    for name,args in PROBES.items():
        result[name]=user(env,name,args)
        assert state(env)==before, "A diagnostic read changed the native state: "+name
    return result


def plan(out,official):
    doc=dict(source=REV,source_files=pins(official),code={p.name:digest(p.read_bytes()) for p in (Path(__file__),HERE/"choose_probe.py")},
        splits={"training":"All 114 official base tasks","evaluation":"All 20 official small tasks"},
        checkpoints="Use fixed public reference actions only for preparation. Retain every scheduled task in the account. Native can_send_mms must succeed before introducing new faults. Collapse byte-equivalent whole environments within each split. Report shared checkpoints and distinct small checkpoints absent from training.",
        faults=FAULTS,diagnostic_probes=PROBES,arms=ARMS,
        fit="Training sees single faults only. Retain an experience if the injected fault produces the symptom and its prescribed repair restores it. Count hashed native returns per fault and query on distinct eligible training checkpoints. For two supplied candidates choose the query maximizing expected single-fault identification under balanced priors, or one best global query. Fixed order breaks ties. A tied observation is logged as unresolved and falls back to the first name.",
        test="For each held-out checkpoint and each of 21 unordered pairs, independently create A, B, A+B worlds. Only the two candidate names, common negative symptom and one allowed read enter the investigation rule. Never pass the injected subset or native reward to the rule. Execute both repair orders from separate copies. Report the correct first cause on each single-fault world, native recovery after first repair, residual retest and end recovery, unnecessary actions and the number of worlds that really require both repairs among the tested alternatives.",
        manual="Two controls take the public manual literally, check either the first or the second nominated fault, and parse the documented field; no learned decoder or training records in either arm.",
        criterion="Primary: the learned pair query must win on correct first cause on viable single-fault worlds over both learned global and terminal-only reads; to claim added value over a domain expert it must also beat both manual orders. Preserve separate native first/final recovery and write counts. Report full-environment and user-device overlap and empty strata. This is a controlled component experiment with known candidate pairs, not a full-dialogue score.",
        seed=20261119,model_calls=0)
    h=seal(out/"PROTOCOL.json",doc)
    seal(out/"PROTOCOL_FROZEN.json",dict(sha256=h))
    print("Registered seven faults, seven single-read choices and two native cohorts.",h)


def check(out,official):
    doc=data(out/"PROTOCOL.json")
    assert digest((out/"PROTOCOL.json").read_bytes())==data(out/"PROTOCOL_FROZEN.json")["sha256"]
    for relative, expected in doc["source_files"].items():
        assert source_digest(official / relative) == expected, relative
    assert doc["code"]=={p.name:digest(p.read_bytes()) for p in (Path(__file__),HERE/"choose_probe.py")}


def fit(out):
    cohort,envs=checkpoints("training")
    records=[]
    for sid,base in envs.items():
        for f in FAULTS:
            env=deepcopy(base)
            inject(env,f)
            failed=not healthy(env)
            obs={key:choose_probe.fingerprint(value) for key,value in observations(env).items()}
            receipts=[]
            restored=repair(env,f,receipts)
            records.append(dict(checkpoint=sid,fault=f,symptom_failed=failed,own_repair_restored=restored,
                                observations=obs,repair_receipts=receipts))
    model=choose_probe.fit(records,list(FAULTS),list(PROBES))
    h={n:seal(out/n,v) for n,v in (("TRAINING_COHORT.json",cohort),("TRAINING_WITNESSES.json",records),("FITTED_RULE.json",model))}
    seal(out/"TRAINING_FROZEN.json",h)
    print("Training complete:",len(cohort),"scheduled tasks;",len(envs),"eligible distinct states;",len(records),"single-fault witnesses.")


def native_paths(env,a,b):
    paths={}
    for first,second in ((a,b),(b,a)):
        clone=deepcopy(env)
        first_log,second_log=[],[]
        first_success=repair(clone,first,first_log)
        final_success=repair(clone,second,second_log)
        paths[first]=dict(first=first_success,both=final_success,first_receipts=first_log,second_receipts=second_log)
    return paths


def evaluate(out):
    sealed=data(out/"TRAINING_FROZEN.json")
    assert all(digest((out/n).read_bytes())==h for n,h in sealed.items())
    model=data(out/"FITTED_RULE.json")
    training=[r for r in data(out/"TRAINING_COHORT.json") if r["healthy"]]
    train={r["checkpoint"] for r in training}
    train_devices={r["device"] for r in training}
    cohort,envs=checkpoints("evaluation")
    devices={r["checkpoint"]:r["device"] for r in cohort if r["healthy"]}
    rows=[]
    for sid,base in envs.items():
        for a,b in combinations(FAULTS,2):
            for active in ((a,),(b,),(a,b)):
                env=deepcopy(base)
                for f in active:
                    inject(env,f)
                failed=not healthy(env)
                injected_state=state(env)
                obs=observations(env)
                paths=native_paths(env,a,b)
                verdict={}
                for arm in ARMS:
                    mode="pair" if arm in ("no_residual","unconditional_both") else arm
                    used=[]
                    def read_one(query):
                        used.append(query)
                        return obs[query]
                    if arm=="manual_left":
                        pick=choose_probe.manual_choice(a,b,read_one)
                    elif arm=="manual_right":
                        pick=choose_probe.manual_choice(b,a,read_one)
                    else:
                        pick=choose_probe.learned_choice(model,a,b,mode,read_one)
                    assert used==[pick["query"]]
                    first=pick["first"]
                    second=b if first==a else a
                    path=paths[first]
                    follow=arm=="unconditional_both" or (arm!="no_residual" and not path["first"])
                    writes=len(FAULTS[first][1])+(len(FAULTS[second][1]) if follow else 0)
                    verdict[arm]=dict(**pick,first_restored=path["first"],follow=follow,writes=writes,
                        final_restored=path["both"] if follow else path["first"],
                        unnecessary_second=follow and path["first"])
                joint=failed and not paths[a]["first"] and not paths[b]["first"] and (paths[a]["both"] or paths[b]["both"])
                rows.append(dict(checkpoint=sid,device=devices[sid],seen_checkpoint=sid in train,
                    seen_device=devices[sid] in train_devices,pair=[a,b],active=list(active),injected_state=injected_state,
                    symptom_failed=failed,needs_both=joint,
                    observations={q:choose_probe.fingerprint(v) for q,v in obs.items()},paths=paths,arms=verdict))
    groups={}
    for g,group in (("all",rows),("unseen_checkpoints",[r for r in rows if not r["seen_checkpoint"]]),
                    ("shared_checkpoints",[r for r in rows if r["seen_checkpoint"]]),
                    ("unseen_devices",[r for r in rows if not r["seen_device"]]),
                    ("shared_devices",[r for r in rows if r["seen_device"]])):
        viable=[r for r in group if r["symptom_failed"]]
        singles=[r for r in viable if len(r["active"])==1]
        groups[g]=dict(checkpoints=len({r["checkpoint"] for r in group}),scheduled_worlds=len(group),applicable=len(viable),
                         single=len(singles),joint_interventions=sum(len(r["active"])==2 for r in viable),
                         verified_both_necessary=sum(r["needs_both"] for r in viable),arms={})
        for arm in ARMS:
            groups[g]["arms"][arm]=dict(correct_single_first=sum(r["arms"][arm]["first"]==r["active"][0] for r in singles),
                unresolved_single=sum(r["arms"][arm]["unresolved"] for r in singles),
                unseen_read_single=sum(r["arms"][arm]["unseen_observation"] is True for r in singles),
                first_restored=sum(r["arms"][arm]["first_restored"] for r in viable),
                final_restored=sum(r["arms"][arm]["final_restored"] for r in viable),
                residual_steps=sum(r["arms"][arm]["follow"] for r in viable),
                writes=sum(r["arms"][arm]["writes"] for r in viable),
                unnecessary_second=sum(r["arms"][arm]["unnecessary_second"] for r in viable))
        pair_total=groups[g]["arms"]["pair"]["correct_single_first"]
        groups[g]["beats_lookup_controls"]=bool(singles) and all(pair_total>groups[g]["arms"][c]["correct_single_first"] for c in ("global","terminal"))
        groups[g]["beats_both_manual_orders"]=bool(singles) and all(pair_total>groups[g]["arms"][c]["correct_single_first"] for c in ("manual_left","manual_right"))
    result=dict(groups=groups, scheduled_tasks=len(cohort),healthy_tasks=sum(r["healthy"] for r in cohort),
                unique_training=len(train),unique_test=len(envs),overlap=len(train.intersection(envs)),
                unique_training_devices=len(train_devices),unique_evaluation_devices=len(set(devices.values())),
                shared_devices=len(train_devices.intersection(devices.values())), distinct_injected_states=len({r["injected_state"] for r in rows}),
                global_query=model["global_query"],pair_choices=Counter(v["query"] for v in model["pair_queries"].values()),
                training_frozen=digest((out/"TRAINING_FROZEN.json").read_bytes()),model_calls=0,whole_dialogues=0)
    for n,v in (("EVALUATION_COHORT.json",cohort),("NATIVE_BRANCHES.json",rows),("RESULTS.json",result)):
        seal(out/n,v)
    print("Native counterfactuals",len(rows),"distinct test environments",len(envs),"unseen",len(set(envs)-train),flush=True)
    print(json.dumps(groups["all"],ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","fit","test","verify"))
    parser.add_argument("--official",type=Path,default=DEFAULT_SRC)
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--dependencies",type=Path)
    args=parser.parse_args()
    official,out=args.official.resolve(),args.out.resolve()
    deps=args.dependencies or (official.parent/"tau2_protocol_20261116/deps")
    if args.stage=="plan":
        plan(out,official)
        return
    check(out,official)
    random.seed(20261119)
    global create_env,loaders,ToolCall,EnvFunctionCall
    with ExitStack() as scope:
        for name in ("connect","connect_ex"):
            scope.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Native replay must remain offline")))
        create_env,loaders,ToolCall,EnvFunctionCall=start(official,deps if deps.exists() else None)
        if args.stage in ("fit","verify"):
            fit(out)
        if args.stage in ("test","verify"):
            evaluate(out)


if __name__=="__main__":
    main()
