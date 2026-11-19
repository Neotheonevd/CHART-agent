"""Locate the limiting evidence after the frozen test, without scoring wider-access candidates."""
from collections import Counter,defaultdict
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path

spec=spec_from_file_location("repeated_tool_outcome_study",Path(__file__).with_name("study.py"))
study=module_from_spec(spec)
spec.loader.exec_module(study)
OUT,PARENT,load,rule,save,sha,verify=study.OUT,study.PARENT,study.load,study.rule,study.save,study.sha,study.verify


def count_groups(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["agent"],r["name"],r["args_hash"]].append(r)
    return {k:v for k,v in groups.items() if len(v)>=2}


def inspect():
    verify()
    assert load(OUT/"SCORES.json")["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    counts=Counter();tools=Counter();cases=[]
    for row in load(PARENT/"COHORT.json"):
        case=row["case"]
        payload=json.loads(load(PARENT/"cases"/case/"shared_draft/call_00/REQUEST.json")["messages"][1]["content"])
        visible=payload["span_catalogue"]
        public=load(PARENT/row["file"])
        full={e["span_id"]:e for e in public}
        raw=[{**v,"evidence":[dict(id="full",text=full[v["span"]]["content"])]} for v in visible]
        read=count_groups(rule.capture(visible))
        wider=count_groups(rule.capture(raw))
        details=[]
        for key,group in read.items():
            tools[key[1]]+=1
            counts["repeated_action_groups"]+=1
            fields=[set(e["states"]) for e in group]
            available=sum(bool(v) for v in fields)
            shared=any(a & b for i,a in enumerate(fields) for b in fields[i+1:])
            status="same_output" if shared else ("different_observed_outputs" if available==len(fields) else "incomplete_output_coverage")
            counts[status]+=1
            extended=wider.get(key,[])
            alternatives=[set(v["states"]) for v in extended]
            more=any(a & b for i,a in enumerate(alternatives) for b in alternatives[i+1:])
            counts["same_if_raw_span_available"]+=bool(more)
            details.append(dict(tool=key[1],action_sha256=key[2],spans=[g["span"] for g in group],status=status,
                                complete_span_has_match=bool(more)))
        if details:cases.append(dict(case=case,groups=details))
    result=dict(counts=dict(counts),tools=dict(tools),by_case=cases,score_pin=sha(OUT/"SCORES.json"),
                scope="Post-score evidence coverage only. Wider access was not used for any reported prediction; no additional model calls.")
    save(OUT/"COVERAGE.json",result)
    print(dict(counts),dict(tools))


if __name__=="__main__":
    inspect()
