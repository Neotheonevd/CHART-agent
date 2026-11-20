"""Score only sealed predictions with the original Who&When parser."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path

import policy as P


def score_sealed(out):
    import study as S
    load,save,sha=S.load,S.save,S.sha
    _,manifest,audit,_=S.verify(out)
    for name,pin in load(out/'PREDICTIONS_FROZEN.json').items():
        assert sha(out/name)==pin
    data=load(out/'PREDICTIONS.json')
    source_rows={r['case']:r for r in load(S.SOURCE/'COHORT.json')}
    assert [r['case'] for r in data]==[r['case'] for r in manifest]
    # Rebuild the trained policy independently in time order. Only the executed
    # route's feedback may affect the training state. Controls cannot update it.
    state=P.initial()
    for row in data:
        cid=row['case']; path=out/'choices'/cid/'BEFORE.json'
        assert sha(path)==row['before_file_sha256'] and S.E.digest(state)==row['before']
        pre=load(path)
        assert all(pre[k]==row[k] for k in pre)
        training=row['phase']=='calibration'
        if row['feature']!='invalid_seed':
            assert row['choices']=={arm:P.choose_route(arm,row['feature'],state,training) for arm in P.ARMS}
            if training:
                chosen=row['choices']['learned']; selected=row['routes'][chosen]
                P.observe(state,row['feature'],chosen,selected['verified_relation'],selected['verified_handoff'])
        assert S.E.digest(state)==row['after']
        if not training:
            assert state==load(out/'TRAINED_POLICY.json')['state']
    cfg=load(S.SOURCE/'PROTOCOL.json')['scorer']
    scorer=Path(cfg['path'])
    assert sha(scorer)==cfg['sha256']
    spec=importlib.util.spec_from_file_location('who_official_parser',scorer)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parsed={arm:{} for arm in P.ARMS}
    for arm in P.ARMS:
        for group in ('Algorithm-Generated','Hand-Crafted'):
            lines=[];cases=[]
            for row in data:
                cid=row['case'];meta=source_rows[cid]
                if meta['group']!=group:
                    continue
                cases.append(cid)
                decision=row['routes'][row['choices'][arm]]['decision']
                if decision:
                    lines.append(f"Prediction for {meta['filename']}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            path=out/f'OFFICIAL_EXPORT_{arm}_{group}.txt'
            path.write_text('\n'.join(lines),encoding='utf-8')
            with redirect_stdout(io.StringIO()):
                values=module.read_predictions(str(path))
            parsed[arm].update({cid:values.get(source_rows[cid]['filename'],{}) for cid in cases})
    scores=[]
    for row in data:
        cid=row['case'];meta=source_rows[cid]
        assert sha(Path(meta['source']))==meta['source_sha256']
        truth=load(meta['source'])
        arms={}
        for arm,d in parsed.items():
            pred=d[cid]; route=row['choices'][arm]; result=row['routes'][route]
            agent=pred.get('predicted_agent')==str(truth['mistake_agent'])
            step=pred.get('predicted_step')==str(truth['mistake_step'])
            arms[arm]=dict(agent=agent,step=step,joint=agent and step,parsed=bool(pred),route=route,
                calls=1+len(result['requests']),tokens=row['seed_tokens']+result['post_seed_tokens'],
                relation=result['verified_relation'],handoff=result['verified_handoff'])
        scores.append(dict(case=cid,phase=row['phase'],feature=row['feature'],arms=arms))
    reference={x['case']:x for x in load(S.SOURCE/'SCORES.json')['per_case']}
    for row in scores:
        for arm,origin in [('compact','parent'),('expanded','context')]:
            assert all(row['arms'][arm][key]==reference[row['case']][origin][key] for key in ('agent','step','joint','parsed'))
    def summarize(rows):
        result={}
        for arm in P.ARMS:
            result[arm]={key:sum(row['arms'][arm][key] for row in rows) for key in ('agent','step','joint','parsed','calls','tokens','relation','handoff')}
            result[arm]['expanded_cases']=sum(row['arms'][arm]['route']=='context' for row in rows)
        def paired(arm,control):
            wins=[r['case'] for r in rows if r['arms'][arm]['joint'] and not r['arms'][control]['joint']]
            losses=[r['case'] for r in rows if not r['arms'][arm]['joint'] and r['arms'][control]['joint']]
            return dict(wins=wins,losses=losses,ties=len(rows)-len(wins)-len(losses))
        return dict(n=len(rows),arms=result,
                    learned_vs_removal=paired('learned','learning_removed'),learned_vs_compact=paired('learned','compact'),
                    missing_only_vs_compact=paired('missing_step_only','compact'))
    summary={phase:summarize([r for r in scores if r['phase']==phase]) for phase in S.PHASES}
    summary['all']=summarize(scores)
    for arm,origin in [('compact','parent'),('expanded','context')]:
        actual=summary['all']['arms'][arm]
        assert actual['calls']==audit['logical_calls'][origin] and actual['tokens']==audit['logical_tokens'][origin]
    report=dict(passed=True,heldout_from_router_training=136,previously_exposed_development=True,
        summary=summary,trained=state,deployed_by_feature={f:P.choose_route('learned',f,state) for f in state},
        genuine_archived_request_paths=sum(len(v['requests']) for row in data for v in row['routes'].values()),
        executed_case_routes=sum(sum(v['status']!='frozen_invalid_seed' for v in r['routes'].values()) for r in data),
        new_api_calls=0,actual_cost_cny=None,unknown_requests=0,
        predictions_sha256=sha(out/'PREDICTIONS.json'),protocol_sha256=sha(out/'PROTOCOL.json'),
        source_audit_sha256=sha(S.SOURCE/'OFFLINE_AUDIT.json'),scorer_sha256=sha(scorer),
        limitation='Uses the same frozen historical DeepSeek draws and public development cases. The 136 evaluation tasks were excluded from this router training only. The feedback measures source verification, not annotation correctness.',per_case=scores)
    save(out/'SCORES.json',report)
    save(out/'DONE.json',dict(passed=True,score_sha256=sha(out/'SCORES.json'),predictions_sha256=report['predictions_sha256']))
    concise={k: {arm:(v['joint'],v['expanded_cases'],v['tokens']) for arm,v in item['arms'].items()} for k,item in summary.items()}
    print(json.dumps(dict(passed=True,metrics=concise,deployed=report['deployed_by_feature'],new_calls=0)))
