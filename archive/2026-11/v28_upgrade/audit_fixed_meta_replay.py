"""Reconstruct sealed runs and isolate the task-code effect at each neutral win."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RUN = HERE / 'studies/role_sealed_repair_24'
sys.path.insert(0, str(RUN / 'code_snapshot/v28_upgrade'))
sys.path.insert(0, str(HERE.parent / 'implementation'))
from corex_rsi.tau2_adapter import Tau2Recovery
from v28_rsi.core import digest
from v28_rsi.ledger_program_seed import ledger_program
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Tape:
    def __init__(self, records, strict=True):
        self.records = records
        self.strict = strict
        self.calls = self.used_tokens = 0
        self.matches = []

    def generate(self, request):
        if self.calls >= len(self.records):
            raise ValueError('No recorded response available')
        row = self.records[self.calls]
        self.matches.append(digest(row['request']) == digest(request))
        if self.strict and not self.matches[-1]:
            raise TapeDivergence(self.calls+1,digest(row['request']),digest(request))
        self.calls += 1
        self.used_tokens += row['tokens']
        return copy.deepcopy(row['response'])


class TapeDivergence(BaseException):
    """Stop the experiment immediately instead of inventing a counterfactual response."""


class MaskedTask:
    def __init__(self, candidate, parent):
        self.candidate,self.parent=candidate,parent
        self.source,self.hash=candidate.source,candidate.hash
        self.function_hash=candidate.function_hash

    def run(self, function, *args, **kwargs):
        return self.parent.run(function,*args,**kwargs)


class CapturingAgent(ProgramAgent):
    def __init__(self, *args, replacements=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = []
        self.replacements=replacements or {}

    def invoke(self, program, function, context, stage):
        start = self.provider.calls
        record_start = len(self.records)
        snapshot = (copy.deepcopy(self.trials), copy.deepcopy(self.incumbent), copy.deepcopy(self.records))
        effective=program
        if function=='improve' and program.hash in self.replacements:
            effective=MaskedTask(program,self.replacements[program.hash])
        result = super().invoke(effective, function, context, stage)
        if function == 'improve':
            self.blocks.append({'stage':stage,'program_hash':program.hash,'context':copy.deepcopy(context),
                                'snapshot':snapshot,'tape':self.provider.records[start:self.provider.calls],
                                'cost':result[1], 'records':self.records[record_start:]})
        return result


def env(row):
    return Tau2Recovery(HERE.parent.parent/'初步实验/tau2-bench',row['task_id'],
                        max_replays=80,actors=('user','assistant'),max_changes=10)


def replay(row, protocol, folder, frozen):
    path = folder / 'fixed_meta.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != frozen[str(path.relative_to(RUN))]:
        raise ValueError('Frozen prediction mismatch')
    saved = json.loads(raw)
    requests = [r for r in saved['records'] if 'request' in r and not r.get('response_reused_within_pair')
                and not r.get('not_dispatched')]
    api = read(folder/'fixed_meta/api.json')['receipts']
    if len(requests)!=len(api) or any(r['status']!='COMPLETE' for r in api):
        raise ValueError('Full sealed fixed-meta tape must be complete')
    tape_rows=[{'request':r['request'],'response':r['response'],'tokens':a['usage']['total_tokens']}
               for r,a in zip(requests,api)]
    tape = Tape(tape_rows)
    ctx = read(folder/'COMMON_CONTEXT.json')['context']
    args = protocol['args']
    def new_agent(provider,replacements=None):
        a=CapturingAgent(provider,phase='repair',arm='fixed_meta',env=env(row),replacements=replacements,
            diagnosis=ctx['task_input'].get('v28_diagnosis'),base_trajectory=ctx['trajectory'],
            max_calls=args['calls'],max_replays=args['replays'],max_queries=args['queries'],max_rounds=args['rounds'],
            max_neutral_parents=args['neutral_parents'],revision_on_entry=True,assay_after_success=False,
            frontier_repair=True,host_paired_revisions=True)
        a.seed=a.u=ledger_program()
        a.programs={a.u.hash:a.u.source}
        a.trials=copy.deepcopy(ctx['trials']);a.incumbent=copy.deepcopy(ctx['incumbent'])
        a.records=copy.deepcopy(ctx['observations'])
        return a
    agent=new_agent(tape)
    result=agent.run()
    keys=('records','trials','best','calls','replays','logical_model_tokens','updates','neutral_explorations')
    if tape.calls!=len(api) or not all(tape.matches) or any(digest(result[k])!=digest(saved[k]) for k in keys):
        raise ValueError(f'Full replay diverged for {row["case_id"]}: {[k for k in keys if digest(result[k])!=digest(saved[k])]}')
    winner=next((b for b in agent.blocks if any(r['stage']=='actual_evaluation' and r['receipt']['outcome'].get('success')
                                                for r in b['records'])),None)
    parent=next((e['parent_hash'] for e in result['neutral_explorations']
                 if winner and e['search_parent_hash']==winner['program_hash']),None)
    report={'case':row['case_id'],'exact_full_replay':True,'success':result['best']['outcome']['success'],
            'model_calls':tape.calls,'neutral_winner':parent is not None}
    def signatures(block):
        return [digest({'kind':r['stage'],'query':r.get('query'),'observation':r.get('observation'),
                        'proposal':r.get('receipt',{}).get('proposal'),'outcome':r.get('receipt',{}).get('outcome')})
                for r in block['records'] if r['stage'] in {'actual_evaluation','read_only_tool_observation'}]
    old_blocks=[b for b in agent.blocks if b['stage']=='old_U_probe']
    new_blocks=[b for b in agent.blocks if b['stage']=='new_U_probe']
    report['paired_trials']=[{'ordered_public_receipts_identical':signatures(a)==signatures(b),
                             'child_only_receipts':len(set(signatures(b))-set(signatures(a))),
                             'model_calls':[a['cost']['model_calls'],b['cost']['model_calls']],
                             'replays':[a['cost']['replays'],b['cost']['replays']]}
                            for a,b in zip(old_blocks,new_blocks,strict=True)]
    if result['updates']:
        # Preserve the original experimental schedule and source identifiers.
        # Every edited task function executes the seed's task behavior instead.
        replacements={u['candidate_hash']:agent.seed for u in result['updates']}
        shadow_tape=Tape(tape_rows)
        shadow=new_agent(shadow_tape,replacements)
        try:
            counterfactual=shadow.run()
        except TapeDivergence as exc:
            call,expected,actual=exc.args
            report['whole_episode_seed_behavior']={'status':'different_request','physical_call_index':call,
                'expected_request_hash':expected,'alternative_request_hash':actual,'replays_before_divergence':shadow.replays}
        else:
            report['whole_episode_seed_behavior']={'status':'recorded_requests_replayed',
                'physical_calls':shadow_tape.calls,'original_physical_calls':tape.calls,'replays':shadow.replays,
                'original_replays':agent.replays,'success':counterfactual['best']['outcome']['success'],
                'same_terminal_receipt':digest(counterfactual['best'])==digest(result['best'])}
    if parent is None:
        return report
    trial_context=winner['context']
    prior,incumbent,records=winner['snapshot']
    arms=[]
    for name,program_hash in (('parent',parent),('child',winner['program_hash'])):
        response_tape=Tape(winner['tape'],strict=False)
        branch=ProgramAgent(response_tape,phase='repair',arm='fixed_meta',env=env(row),
            diagnosis=ctx['task_input'].get('v28_diagnosis'),max_calls=trial_context['remaining_model_calls'],
            max_replays=trial_context['remaining_replays'],max_queries=trial_context['remaining_diagnostic_queries'],
            frontier_repair=True,host_paired_revisions=True)
        branch.incumbent=copy.deepcopy(incumbent);branch.trials=copy.deepcopy(prior);branch.records=copy.deepcopy(records)
        receipt,cost,_=branch.invoke(ImprovementProgram(result['programs'][program_hash]),'improve',trial_context,'audit')
        stages=[r['receipt']['outcome'] for r in branch.records[len(records):] if r['stage']=='actual_evaluation']
        arms.append({'arm':name,'request_matches':response_tape.matches,
                     'reproduced_success':any(x['success'] for x in stages),
                     'fresh_replays':cost['replays'],'error':receipt.get('error'),
                     'best_goal_error':min((x['absolute_error'] for x in stages),default=None)})
    if not arms[1]['reproduced_success'] or not all(arms[1]['request_matches']):
        raise ValueError('Terminal child did not reproduce under its own tape')
    report.update(context_hash=digest(trial_context), matched_limits={k:trial_context[k] for k in
        ('remaining_model_calls','remaining_replays','remaining_diagnostic_queries')},counterfactual=arms)
    return report


def main():
    protocol=read(RUN/'protocol.json')
    frozen=read(RUN/'PREDICTIONS_FROZEN.json')
    rows=[replay(row,protocol,RUN/'repair'/row['case_id'],frozen) for row in read(RUN/'cohort.json')['rows']]
    result={'cases':rows,'new_api_calls':0,'scope':'Exact replay of original fixed-meta runs. The whole-episode counterfactual retains edit scheduling and provenance but replaces edited task behavior with seed task behavior. It stops at the first unobserved request. The terminal checkpoint comparison also fixes observed responses and resources.'}
    out=RUN/'FIXED_META_TAPE_AUDIT.json'
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(out)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    os._exit(0)


if __name__=='__main__':
    main()
