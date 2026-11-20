"""Post-score native database interventions for the prespecified, already exposed design case."""
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from city_trial import ARMS,OUT,arm,native,store
from retail_evidence import WRITES,digest
from native_recheck import offline_runtime


def actions(messages):
    return [(i,k,a["name"],a.get("requestor") or m["role"],a["arguments"])
            for i,m in enumerate(messages) for k,a in enumerate(m.get("tool_calls") or [])]


def state(ctor,task,events):
    env=ctor()
    initial=task.initial_state
    env.set_state(initial.initialization_data if initial else None,
                  initial.initialization_actions if initial else None,
                  initial.message_history or [] if initial else [])
    errors=[]
    for i,k,name,role,args in events:
        try:
            env.make_tool_call(name,role,**args)
        except Exception as exc:
            errors.append(dict(message=i,ordinal=k,name=name,exception=type(exc).__name__))
    return dict(state=digest([env.get_db_hash(),env.get_user_db_hash()]),errors=errors)


def last_action_key(a):
    return (a[2],digest(a[4]))


def run():
    assert (OUT/"SCORES.json").is_file() or (OUT/"RESULTS.json").is_file()
    with offline_runtime():
        _,_,dev=store.setup()
        dev.configure()
        from tau2.registry import registry
        from tau2.data_model.tasks import Task
        from loguru import logger
        logger.remove()
        ctor=registry.get_env_constructor("retail")
        task=Task.model_validate(next(r for r in store.read(dev.DATA/"tasks.json") if r["id"]=="111"))
        target=[(-1,i,a.name,a.requestor,a.arguments) for i,a in enumerate(task.evaluation_criteria.actions)]
        goal=state(ctor,task,target)
        assert not goal["errors"]
        gold={last_action_key(a) for a in target}
        actual={}
        extra=None
        for group,m in [("saved_test",v) for v in ARMS]+[("new_test","peer")]:
            loc=OUT/group/"cases/111"/arm(m)
            msg=store.read(loc/"MESSAGES.json")
            events=actions(msg)
            writes=[x for x in events if x[2] in WRITES]
            full=state(ctor,task,events)
            native_grade=store.read(loc/"GRADE.json")
            assert (full["state"]==goal["state"])==native_grade["db_check"]["db_match"] and not full["errors"]
            omits=[]
            for event in writes:
                changed=state(ctor,task,[x for x in events if x[:2]!=event[:2]])
                omits.append(dict(message=event[0],ordinal=event[1],tool=event[2],
                    order_hash=digest(event[4].get("order_id")),matches_target_action=last_action_key(event) in gold,
                    resulting_db=changed["state"],db_matches=changed["state"]==goal["state"],errors=changed["errors"]))
            if group=="saved_test" and m=="peer":
                extras=[w for w in writes if last_action_key(w) not in gold]
                assert len(extras)==1
                extra=extras[0]
            plural=[i for i,x in enumerate(msg) if x["role"]=="user" and re.search(r"\bboth (?:of )?(?:the |my )?(?:orders|items)\b",x.get("content") or "",re.I)
                    and re.search(r"\b(?:address|shipped|sent|shipping)\b",x.get("content") or "",re.I)]
            result=dict(native_score=native_grade["reward"],db=native_grade["db_check"]["db_match"],
                        language_checks=[v["met"] for v in native_grade["nl_assertions"]],
                        matched_action_checks=[v["action_match"] for v in native_grade["action_checks"]],
                        user_plural_shipping_mentions=plural,original_state=full["state"],omitting_one_write=omits)
            if group=="new_test":
                assert extra is not None
                injected=state(ctor,task,[*events,(len(msg),0,*extra[2:])])
                result["append_archived_extra"]=dict(tool=extra[2],arguments_hash=digest(extra[4]),
                    resulting_db=injected["state"],db_matches=injected["state"]==goal["state"],errors=injected["errors"])
            actual[group+"/"+m]=result
    store.save(OUT/"NATIVE_FORKS.json",dict(known_design="111",target_state=goal["state"],cases=actual,
        scope="Post-score original-state tool replay with fixed subsequent actions; only the native database match is recomputed after intervention."))
    print([(k,v["db"],[w["tool"] for w in v["omitting_one_write"] if w["db_matches"]],
            v.get("append_archived_extra",{}).get("db_matches")) for k,v in actual.items()])


if __name__=="__main__":
    run()
