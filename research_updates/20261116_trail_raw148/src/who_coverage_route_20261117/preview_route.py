"""Input-only preview using public traces and frozen proposals, never scores/gold."""
import json
from coverage_route import *
PARENT=ROOT/'runs/who_state_flow_full184_20261117_02'


def preview(out):
    out.mkdir(parents=True,exist_ok=False);rows=load(PARENT/'COHORT.json');records=[]
    for row in rows:
        folder=PARENT/'cases'/row['case'];seed=load(folder/'SEED.json');record={'case':row['case'],'changed':False}
        if not seed:record['reason']='invalid_frozen_seed';records.append(record);continue
        public=load(folder/'PUBLIC.json');_,history,packet,cards=bootstrap(row['case'],public,seed)
        before=load(folder/'full/before/RESULT.json');step=before.get('alternative_step')
        if type(step) is not int or step not in cards or step==seed['step']:
            record['reason']='no_candidate';records.append(record);continue
        fact={k:before.get(k) for k in ('kind','consumer_step','pivot','search_term','hypothesis')}
        if (fact['kind'] not in ('origin','precondition','independent') or any(type(fact[k]) is not int or fact[k] not in cards for k in ('consumer_step','pivot'))
            or not flow.nonempty_text(fact['search_term'],160) or not flow.nonempty_text(fact['hypothesis'],1400)):
            record['reason']='invalid_probe';records.append(record);continue
        fact.update(alternative=step,consumer_step=max(step,fact['consumer_step']))
        _,audit=plan_for(history,packet,fact);record.update(audit);records.append(record)
    from collections import Counter
    pins={p.name:sha(p) for p in TASK.glob('*.py')}
    summary={'n':len(rows),'changed':sum(x['changed'] for x in records),'reasons':dict(Counter(x['reason'] for x in records)),
             'parent_protocol_sha256':sha(PARENT/'PROTOCOL.json'),'candidate_code_pins':pins,'records':records,
             'labels_read':False,'model_calls':0,'policy':COVERAGE_POLICY}
    save(out/'PREVIEW.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','policy','candidate_code_pins')}))


if __name__=='__main__':preview(Path(sys.argv[1]).resolve())
