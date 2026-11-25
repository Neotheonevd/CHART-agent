"""One finite authorized pilot after the original180 is fully sealed.

No concurrent queue, automatic retries or automatic expansion beyond12cases.
"""
import json
import os
from pathlib import Path
import time

from run_attribution import HERE
from run_capability_pilot import read,sha,study
from v28_rsi.additive_io import durable_save as save
import run_v28_lineage_upgrade as lineage


def execute(name='v28_lineage_88'):
    out=study(name);lineage.verify(out)
    assert read(out/'PROTOCOL.json')['n']==12
    assert read(out/'PROTOCOL.json')['learning_block']==3
    with (out/'AFTER_180_STARTED.json').open('x',encoding='utf-8') as f:
        json.dump({'pid':os.getpid(),'no_restart':True},f)
    status=out/'AFTER_180_STATUS.json'
    save(status,{'stage':'waiting_for_complete180','pid':os.getpid(),'no_parallel_dispatch':True})
    deadline=time.monotonic()+8*3600
    while time.monotonic()<deadline:
        if (out/'CANCEL_AFTER_180.json').exists():
            save(status,{'stage':'cancelled','new_api_calls':0});return
        plan=read(HERE/'V28_ADDITIVE_BUDGET_CONTINUATION.json')
        if plan['stage']=='complete':
            source=study(plan['target']);seal=source/'COMPLETE_180_PREDICTIONS_FROZEN.json'
            if seal.exists():
                rows=read(source/'COMPLETE_180_PREDICTIONS.json')
                assert len(rows)==180 and sum(r['split']=='test' for r in rows)==90
                assert read(seal)['sha256']==sha(source/'COMPLETE_180_PREDICTIONS.json')
                break
        if plan['stage'] in ('requires_failure_review','source_worker_failed','cancelled'):
            save(status,{'stage':'predecessor_needs_review','plan':plan,'new_api_calls':0});return
        time.sleep(20)
    else:raise RuntimeError('Original180not completed before deadline; no pilot dispatch')
    lineage.verify(out)
    save(out/'PREDECESSOR_COMPLETION.json',{'source':source.name,'prediction_seal_sha256':sha(seal),
        'n':180,'frozen_n':90,'policy_was_prepared_before_predecessor_results':True,
        'contract':'Predecessor test outcomes are NOT passed to pilot inference or used to edit the already-frozen method.'})
    save(status,{'stage':'running_pilot','pid':os.getpid(),'n':12})
    lineage.execute(name)
    result=read(out/'RESULTS.json');rows=read(out/'PREDICTIONS.json');held=[r for r in rows if r['split']=='test']
    native={x['ordinal'] for x in result['frozen_successor_executions'] if any(e.get('success') is True for e in x['feedback']['actual_evaluations'])}
    direct=[r['ordinal'] for r in held if r['ordinal'] in native and r['evolving_skills']['success'] and not r['fixed_skills']['success']]
    state=read(out/'FROZEN_STATE.json')['evolving_skills']
    summary={'n':12,'frozen_n':len(held),'scores':result['scores'],'direct_control':result['paired_frozen'],
        'coverage':result['coverage'],
        'inherited_nodes':sum(n['parent_id'] is not None for n in state['nodes']),
        'qualified_successors':len(state['active']),'frozen_main_flow_successor_native_successes':sorted(native),
        'native_successor_recoveries_unique_over_fixed_control':direct,
        'evidence_path':'RESULTS.json','scope':'Small repeated-development mechanism pilot, not a statistical or SOTA claim.',
        'no_auto_expansion':True}
    save(out/'PILOT_READOUT.json',summary)
    (out/'PILOT_READOUT.txt').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save(status,{'stage':'complete','n':12,'readout':'PILOT_READOUT.json','no_auto_expansion':True})


if __name__=='__main__':
    try:execute()
    except BaseException as exc:
        save(study('v28_lineage_88')/'AFTER_180_ERROR.json',{'type':type(exc).__name__,'error':str(exc),'no_auto_retry':True})
        raise
