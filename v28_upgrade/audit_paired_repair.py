"""Post-hoc mechanism audit, NOT new benchmark evidence.

For observed successful old/new code contrasts, cross both code versions with
both recorded model-response tapes. Environment execution remains real and
independent. No model requests, generated answers, or inferred task successes.
"""
import argparse
import copy
import json
import os
from pathlib import Path
from run_attribution import HERE,save
from run_repair import environment
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


class TapeProvider:
    def __init__(self,tape):self.tape=copy.deepcopy(tape);self.calls=0;self.used_tokens=0;self.requests=[]
    def generate(self,request):
        if self.calls>=len(self.tape):raise ValueError('Recorded tape exhausted; no response invented')
        self.requests.append(copy.deepcopy(request))
        value=self.tape[self.calls];self.calls+=1
        return copy.deepcopy(value)


def execution_block(records,mode,program_hash,context_hash=None):
    for i,r in enumerate(records):
        if r.get('stage')!='program_execution' or r.get('mode')!=mode or r.get('program_hash')!=program_hash:continue
        if context_hash and r['task_context_hash']!=context_hash:continue
        stop=next((j+1 for j in range(i+1,len(records)) if records[j].get('stage')=='program_completed'
                   and records[j].get('mode')==mode and records[j].get('program_hash')==program_hash),len(records))
        return r,[x['response'] for x in records[i:stop] if x.get('stage')==mode+':ask' and 'response' in x]
    raise ValueError('Actual recorded execution block unavailable')


def history_prefix(trials,context):
    suffix=context['trials']
    if not suffix:return []
    target=digest(suffix)
    for end in range(len(suffix),len(trials)+1):
        if digest(trials[end-len(suffix):end])==target:return copy.deepcopy(trials[:end])
    raise ValueError('Cannot reconstruct original full intervention cache from saved trial sequence')


def audit(name):
    root=HERE/'studies'/name
    rows=json.loads((root/'cohort.json').read_text(encoding='utf-8'))['rows']
    audits=[]
    for row in rows:
        if row['dataset']!='repair':continue
        path=root/'repair'/row['case_id']/'recursive.json'
        if not path.exists():continue
        data=json.loads(path.read_text(encoding='utf-8'))
        for update in data.get('updates',[]):
            if not update['admitted'] or not update['new'].get('outcome',{}).get('success') or update['old'].get('outcome',{}).get('success'):continue
            new_entry,new_tape=execution_block(data['records'],'new_U_probe',update['candidate_hash'])
            old_entry,old_tape=execution_block(data['records'],'old_U_probe',update['parent_hash'],new_entry['task_context_hash'])
            context=old_entry['context'];prior=history_prefix(data['trials'],context)
            cells=[]
            for code_label,program_hash in [('old',update['parent_hash']),('new',update['candidate_hash'])]:
                for tape_label,tape in [('old',old_tape),('new',new_tape)]:
                    provider=TapeProvider(tape);incumbent=context['incumbent']
                    agent=ProgramAgent(provider,phase='repair',arm='fixed_u',env=environment(row['task_id']),
                        initial={'changes':incumbent['proposal']['changes'],'outcome':incumbent['outcome']},
                        diagnosis=context['task_input'].get('v28_diagnosis'),max_calls=context['remaining_model_calls'],
                        max_replays=context['remaining_replays'],max_queries=context.get('remaining_diagnostic_queries',12))
                    agent.incumbent=copy.deepcopy(incumbent);agent.trials=copy.deepcopy(prior)
                    agent.records=copy.deepcopy(context.get('observations',[]))
                    program=ImprovementProgram(data['programs'][program_hash])
                    receipt,cost,_=agent.invoke(program,'improve',context,'conditional_response_replay')
                    cells.append({'code':code_label,'response_tape':tape_label,'program_hash':program_hash,
                        'actual_success':bool(receipt.get('outcome',{}).get('success')),
                        'actual_error':receipt.get('outcome',{}).get('absolute_error'),
                        'execution_error':receipt.get('error'),'recorded_responses_used':provider.calls,
                        'actual_request_hashes':[digest(r) for r in provider.requests],
                        'model_API_calls':0,'local_cost':cost,'receipt':receipt})
            no_code_effect=all(not c['execution_error'] for c in cells)
            for tape_label in ('old','new'):
                pair=[c for c in cells if c['response_tape']==tape_label]
                no_code_effect=no_code_effect and pair[0]['actual_request_hashes']==pair[1]['actual_request_hashes'] and (pair[0]['actual_success'],pair[0]['actual_error'])==(pair[1]['actual_success'],pair[1]['actual_error'])
            audits.append({'case':row['case_id'],'context_hash':old_entry['task_context_hash'],
                'prior_trials_reconstructed':len(prior),'observed_edit_summary':update['change_summary'],
                'two_by_two':cells,'original_old_new_success':[False,True],
                'no_code_effect_on_either_recorded_tape':no_code_effect,
                'conclusion':'Observed contrast is explained by response sampling; code versions make the same requests and decisions under either shared tape.' if no_code_effect else 'Code may change requests or decisions; conditional replay alone does not prove a stable effect. A prompt-mediated effect must not be mislabeled as pure sampling.'})
    result={'run':name,'model_API_calls':0,'analyses':audits,
        'scope':'Post-hoc conditional response replay using already-observed tapes, not new independent model runs or held-out task scores. Real environment is reset for each cell. Never feed these winning plans into future model inference.',
        'interpretation':'A code effect consistent across tapes supports a scheduler mechanism. A tape-only effect attributes the observed advantage to changed proposal generation or model variability; neither proves a general RSI gain.'}
    save(root/'MECHANISM_REPLAY_AUDIT.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    result=audit(args.run)
    print(json.dumps({'model_API_calls':0,'contrasts':[{'case':a['case'],'cells':[(c['code'],c['response_tape'],c['actual_success'],c['actual_error'],c['execution_error']) for c in a['two_by_two']]} for a in result['analyses']]},ensure_ascii=False),flush=True)
    # All zero-model local replay outputs are closed/atomically saved. tau2's
    # imported background workers otherwise keep these short CLI audits alive.
    os._exit(0)
