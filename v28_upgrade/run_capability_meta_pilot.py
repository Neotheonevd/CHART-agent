"""A real successor learner from the observed no-executable-edit failure.

Generate and freeze M1 before decoding future task bodies. Evaluate M0, a fixed
validity-retry control, and M1 with equal 4-call generation / 8-call task slots.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from run_capability_pilot import Factory, episode, read, run_rounds, sha, study
from run_attribution import HERE,load_config,save
from v28_rsi.capability_agent import CapabilityBundle,CapabilityEpisode,compare_reports
from v28_rsi.core import digest
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.paired_oracle import ResponseBank


def failure_packet(support):
    frozen = read(support/'PREDICTIONS_FROZEN.json')
    for name in ('CANDIDATE.json','SEED_BUNDLE.json','training/learner/result.json'):
        normalized = {k.replace('\\','/'):v for k,v in frozen.items()}
        if sha(support/name) != normalized[name]:
            raise ValueError('Observed support was changed')
    candidate = read(support/'CANDIDATE.json')
    seed = CapabilityBundle(**read(support/'SEED_BUNDLE.json'))
    raw = candidate['raw']
    role,source = raw.get('role'),raw.get('source')
    if role not in ('reader','relations','judger','repairer') or source != getattr(seed,role):
        raise ValueError('This assay requires an actual identical-source proposed update')
    records = read(support/'training/learner/result.json')['records']
    rejection = next((r for r in records if r.get('stage')=='capability_candidate_rejected'),None)
    if rejection is None or rejection.get('error') != 'No executable role-method change':
        raise ValueError('Actual validator rejection missing')
    packet = {'kind':'observed_modifier_output_contract_failure',
        'role':role,'old_source':getattr(seed,role),'proposed_source':source,
        'source_identical':True,'old_improve_hash':ImprovementProgram(source).function_hash('improve'),
        'proposed_improve_hash':ImprovementProgram(source).function_hash('improve'),
        'actual_validator_rejection':rejection['error'],'rejection_record_hash':digest(rejection),
        'modifier_claim':{k:raw.get(k) for k in ('defect','expected_behavior','scope')},
        'scope':'The source equality and validator rejection are observed facts. The modifier claim about the Reader is a fallible hypothesis, not an established task cause or a correct repair.'}
    return seed,packet


def dormant_packet(support):
    for name,value in read(support/'CANDIDATES_FROZEN.json').items():
        if sha(support/name)!=value:raise ValueError('Dormant-child support changed')
    frozen=read(support/'CANDIDATE.json');seed=CapabilityBundle(**read(support/'SEED_BUNDLE.json'))
    child=CapabilityBundle(**frozen['candidate']);state=read(support/'RECOVERY_STATE.json')
    trials=state['state']['trials']
    if not trials or any('changes' in row for row in trials):raise ValueError('Unexpected trial shape')
    if not all(isinstance(row.get('proposal',{}).get('changes'),list) for row in trials):
        raise ValueError('Actual nested trial plans are missing')
    response=next(row['response'] for row in reversed(state['records'])
        if isinstance(row.get('response'),dict) and isinstance(row['response'].get('changes'),list) and row['response']['changes'])
    class Tape:
        public_methods={'ask'}
        def ask(self,system,payload):return copy.deepcopy(response)
    ctx={'phase':'repair','task_input':{},'role_results':{},'trials':trials,'incumbent':state['state']['incumbent']}
    old=ImprovementProgram(seed.repairer).run('improve',ctx,Tape(),steps=60000)
    new=ImprovementProgram(child.repairer).run('improve',ctx,Tape(),steps=60000)
    known=any(row['proposal']['changes']==response['changes'] for row in trials)
    if old!=new or not known:raise ValueError('The declared real counterexample did not reproduce')
    packet={'kind':'observed_inoperative_generated_method','role':'repairer',
        'learner_source_hash':ImprovementProgram(seed.modifier).hash,
        'generated_method_source':child.repairer,'actual_trial_count':len(trials),
        'observed_trial_layout':{'top_level_keys':sorted(trials[0]),'plan_path':['proposal','changes']},
        'known_completed_response':response,'known_plan_reproposed':True,
        'old_new_output_identical_on_real_counterexample':True,
        'new_method_hash':ImprovementProgram(child.repairer).hash,
        'cache_contract':'The evaluator caches exact ordered plans with zero additional replay. Order is semantically significant; sorting actions does not establish equivalent interventions.',
        'scope':'The input-layout mismatch and inert guard are observed execution facts on a recorded completed response. No gold or successful repair is supplied. This is a failure of the old learner to generate an effective executable method, not proof of any hidden task cause.'}
    return seed,packet


def prepare(args):
    out,source,support = study(args.run),study(args.source),study(args.support)
    seed,packet = dormant_packet(support) if args.fault_profile.startswith('dormant') else failure_packet(support)
    if args.fault_profile=='dormant_abstract':
        # Evidence about child code is read-only. Do not hand that code back to
        # the learner-source editor as a tempting second editable target.
        packet.pop('generated_method_source',None)
        packet.pop('known_completed_response',None)
        packet.update(edit_target='current_source: the learning procedure, especially improve(ctx,api)',
            responsible_observed_action='The old learner emitted a role method with an inoperative input-layout assumption.',
            verified_generated_read_path='trial.changes',verified_actual_input_path='trial.proposal.changes',
            excluded_target='The failed Repairer method is evidence only. Repairing that old role source is not this meta-edit objective.')
    cohort = read(source/'cohort.json')['rows']
    # These two previously declared validation tasks were never read by a model
    # in43 because its candidate was rejected. Keep them in original order.
    if read(support/'RESULTS.json').get('validation_cases_measured',0) != 0:
        raise ValueError('Selected future tasks were already measured by support run')
    rows = cohort[1:3]
    out.mkdir(exist_ok=False)
    save(out/'SPLITS.json',{'support':cohort[:1],'future':rows})
    save(out/'SEED_BUNDLE.json',seed.sources())
    save(out/'FAILURE_PACKET.json',packet)
    save(out/'SOURCE_PINS.json',{'source':source.name,'cohort':sha(source/'cohort.json'),
        'snapshots':sha(source/'SNAPSHOTS_FROZEN.json')})
    files = list((HERE/'v28_rsi').rglob('*.py'))+[Path(__file__),HERE/'run_capability_pilot.py',
        HERE/'run_attribution.py',HERE/'run_repair.py',HERE/'run_role_study.py',HERE/'run_frozen_recovery.py',
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent/'upgrade_v2/runtime/http_provider.py',HERE.parent/'upgrade_v2/runtime/corex_runtime.py']
    code={}
    for path in files:
        relative=str(path.relative_to(HERE.parent)).replace('\\','/')
        target=out/'code_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(path.read_bytes())
        code[relative]=sha(path)
    protocol={'args':dict(vars(args),stage='generate',deadline=args.deadline.isoformat()),'code':code,
        'candidate_generation_budget':{'model_calls':3,'tokens':400000,'replays':0,'queries':0},
        'method_generation_budget':{'model_calls':4,'tokens':200000,'replays':0,'queries':0},
        'task_budget':{'model_calls':8,'tokens':400000,'replays':12,'queries':8},
        'arms':['fixed_m0','fixed_validity_retry','successor_m1'],
        'maximum_logical_calls':75,'maximum_tokens':4000000,
        'support_cost_references':list(dict.fromkeys([args.support+'/RESULTS.json','capability_pilot_43/RESULTS.json'])),
        'scope':'Conditional learner utility on2 fresh controlled repair development tasks; M1-generation and43shared-experience costs separately charged. No full-total-budget or official benchmark superiority claim.',
        'feedback':'All arms receive the same observed failed M0 output and source. Task-cause claims in that output remain unverified.',
        'retry_control':'Fixed M0 repeats semantic method-generation attempts only after actual invalid/no-change output, up to4calls. It receives its own typed rejection history. This is not a network retry.',
        'freeze':'M1 source must be frozen and manually inspected before evaluate. Future native task contexts are not decoded by generation.'}
    save(out/'protocol.json',protocol)
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    return out,source,protocol


def verify(out):
    protocol=read(out/'protocol.json')
    for name,value in read(out/'INPUTS_FROZEN.json').items():
        if sha(out/name)!=value:raise ValueError('Frozen input changed')
    for name,value in protocol['code'].items():
        if sha(HERE.parent/name)!=value:raise ValueError('Code changed between generation and evaluation')
    return protocol


def generate(args):
    out,source,protocol=prepare(args)
    if args.prepare_only:
        print('CAPABILITY_META_PREFLIGHT',args.run,flush=True);return
    load_config()
    factory=Factory(out,args)
    seed=CapabilityBundle(**read(out/'SEED_BUNDLE.json'))
    row=read(out/'SPLITS.json')['support'][0]
    gen=episode(source,row,seed,out/'generation',protocol['candidate_generation_budget'],factory)
    candidate,raw=gen.propose(read(out/'FAILURE_PACKET.json'),meta=True,between_tasks=True)
    save(out/'GENERATION.json',gen.report())
    eligible=candidate is not None and ImprovementProgram(candidate.modifier).function_hash('improve')!=ImprovementProgram(seed.modifier).function_hash('improve')
    save(out/'CANDIDATE.json',{'candidate':candidate.sources() if candidate else None,
        'raw':raw,'eligible_next_method_test':eligible,'support_failure_hash':sha(out/'FAILURE_PACKET.json')})
    save(out/'CANDIDATES_FROZEN.json',{name:sha(out/name) for name in ('GENERATION.json','CANDIDATE.json')})
    print('CAPABILITY_META_GENERATED',args.run,'eligible',eligible,flush=True)


def evaluate(args):
    out=study(args.run)
    if (out/'RESULTS.json').exists():raise ValueError('Already evaluated; never repeat a queue')
    protocol=verify(out)
    for name,value in read(out/'CANDIDATES_FROZEN.json').items():
        if sha(out/name)!=value:raise ValueError('Candidate changed after freeze')
    frozen=read(out/'CANDIDATE.json')
    if not frozen['eligible_next_method_test']:
        save(out/'RESULTS.json',{'skipped':True,'reason':'No changed next-method learner','declared_future_cases':2,'measured':0});return
    load_config()
    source=study(args.source)
    factory=Factory(out,args)
    parent=CapabilityBundle(**read(out/'SEED_BUNDLE.json'))
    candidate=CapabilityBundle(**frozen['candidate'])
    packet=read(out/'FAILURE_PACKET.json')
    all_results=[]
    for row in read(out/'SPLITS.json')['future']:
        case=out/'evaluation'/row['case_id']
        gen_bank=ResponseBank()
        methods={}
        generation={}
        for arm in protocol['arms']:
            learner=candidate if arm=='successor_m1' else parent
            gen=episode(source,row,learner,case/arm/'generation',protocol['method_generation_budget'],factory,
                        bank=gen_bank,label=arm)
            child=None
            attempts=[]
            context=copy.deepcopy(packet)
            for attempt in range(4 if arm=='fixed_validity_retry' else 1):
                try:child,raw=gen.propose(context,between_tasks=True)
                except Exception as exc:
                    raw={'error':{'type':type(exc).__name__,'message':str(exc)[:600]}}
                attempts.append(raw)
                if child is not None or factory.state['stop']:break
                context={'shared_observed_failure':copy.deepcopy(packet),'actual_retry_output':copy.deepcopy(raw),
                         'scope':'Actual completed no-change/invalid output, not a new task-cause fact.'}
            methods[arm]=child or learner
            generation[arm]=gen.report()
            save(case/arm/'GENERATION.json',{'report':generation[arm],'attempts':attempts,
                'child_generated':child is not None,'child_bundle':methods[arm].sources()})
        save(case/'METHODS_FROZEN.json',{arm:methods[arm].hash for arm in methods})
        bank=ResponseBank()
        reports={}
        for arm in protocol['arms']:
            task=episode(source,row,methods[arm],case/arm/'task',protocol['task_budget'],factory,
                split='development_validation',bank=bank,label=arm,within=False)
            run_rounds(task,case/arm/'task')
            reports[arm]=task.report()
            save(case/arm/'TASK.json',reports[arm])
        pairs={}
        for control in ('fixed_m0','fixed_validity_retry'):
            trial=compare_reports(reports[control],reports['successor_m1'],methods[control],methods['successor_m1'])
            newmethod=ImprovementProgram(candidate.modifier)
            used=any(r.get('stage')=='capability_execution' and r.get('role')=='modifier'
                     and r.get('program_hash')==newmethod.hash and r.get('function')=='improve'
                     and not r.get('error') for r in generation['successor_m1']['records'])
            generated=read(case/'successor_m1/GENERATION.json')['child_generated']
            trial.update(successor_modifier_executed=used,generated_next_method=generated,
                recursive_utility=bool(trial['accepted'] and used and generated and not factory.state['stop']))
            pairs[control]=trial
        result={'case_id':row['case_id'],'comparisons':pairs,
            'generation_costs':{arm:generation[arm]['cost'] for arm in generation},
            'task_costs':{arm:reports[arm]['cost'] for arm in reports}}
        save(case/'PAIRED_RESULTS.json',result)
        all_results.append(result)
    predictions=[p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts]
    save(out/'PREDICTIONS_FROZEN.json',{str(p.relative_to(out)):sha(p) for p in predictions})
    accounting={'physical_calls':0,'known_tokens':0,'unknown':0,'in_flight':0,'unknown_reserved_tokens':0}
    for path in out.rglob('api.json'):
        data=read(path)
        accounting['physical_calls']+=data['calls'];accounting['known_tokens']+=data['used_tokens']
        accounting['unknown_reserved_tokens']+=data.get('unknown_reserved_tokens',0)
        for key,status in (('unknown','UNKNOWN'),('in_flight','IN_FLIGHT')):
            accounting[key]+=sum(x['status']==status for x in data['receipts'])
    save(out/'RESULTS.json',{'rows':all_results,'accounting':accounting,'scope':protocol['scope'],
        'support_experience_cost_reference':protocol['support_cost_references'],
        'candidate_generation_cost':read(out/'GENERATION.json')['cost']})
    print('CAPABILITY_META_COMPLETE',args.run,json.dumps(accounting),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['generate','evaluate'],default='generate')
    parser.add_argument('--source',default='capability_stream_dev_42')
    parser.add_argument('--support',default='capability_pilot_43')
    parser.add_argument('--fault-profile',choices=['unchanged','dormant','dormant_abstract'],default='unchanged')
    parser.add_argument('--run',required=True)
    parser.add_argument('--deadline',type=datetime.fromisoformat,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.deadline.tzinfo is None:raise ValueError('Timezone-aware deadline required')
    generate(args) if args.stage=='generate' else evaluate(args)


if __name__=='__main__':
    main()
    os._exit(0)
