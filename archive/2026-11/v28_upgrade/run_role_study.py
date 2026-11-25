"""Frozen-context role-policy study with strong fixed and fixed-meta controls.

No benchmark labels are opened until all predictions are frozen. Earlier
experience is identical across arms and is explicitly referenced, not free.
"""
import argparse
import concurrent.futures
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import traceback

from run_attribution import HERE, load_config, provider, save, classify_mode
from run_frozen_recovery import GuardedProvider
from run_repair import environment
from v28_rsi.benchmarks import load_public, score_frozen, RECOVERED
from v28_rsi.core import V28Checkpoint, original
from v28_rsi.program_agent import ProgramAgent, ResourceLimit
from v28_rsi.program_seed import seed_program
from v28_rsi.role_program_seed import role_program
from v28_rsi.delta_program_seed import delta_program
from v28_rsi.gated_program_seed import gated_program,scoped_program,judger_program
from v28_rsi.contrast_program_seed import contrast_program,scheduled_contrast_program
from v28_rsi.frontier_program_seed import frontier_program
from v28_rsi.ledger_program_seed import ledger_program
from v28_rsi.coverage_program_seed import coverage_program
from v28_rsi.fragment_program_seed import fragment_program
from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.self_evidence_program_seed import self_evidence_program
from v28_rsi.staged_evidence_program_seed import staged_evidence_program
from v28_rsi.selective_evidence_program_seed import selective_evidence_program
from v28_rsi.paired_oracle import BankProvider,ResponseBank
from v28_rsi.trail_native import compile_native_output
from audit_source_provenance import validate_source


ARMS = {'historical_fixed': 'fixed_u', 'strong_fixed': 'fixed_u',
        'fixed_meta': 'fixed_meta', 'recursive': 'recursive','contrast_off':'fixed_u','frontier_off':'fixed_u','coverage_off':'fixed_u','fragment_off':'fixed_u',
        'legacy_fixed_meta':'fixed_meta','allocation_control':'fixed_meta','sham_recursive':'recursive'}


def upgraded_seed(name):return {'role':role_program,'delta':delta_program,'gated':gated_program,'scoped':scoped_program,'judger':judger_program,'contrast':contrast_program,'scheduled':scheduled_contrast_program,'frontier':frontier_program,'ledger':ledger_program,'coverage':coverage_program,'fragment':fragment_program,'evidence':evidence_program,'self_evidence':self_evidence_program,'staged_evidence':staged_evidence_program,'selective_evidence':selective_evidence_program}[name]()


class NativeOutputProvider:
    def __init__(self,agent,stage):self.agent,self.stage=agent,stage
    def generate(self,request):return self.agent.model(request,self.stage,self.agent.u.hash)


def preparation_failure(folder,arms,source,retained):
    """Keep common preparation failures in every arm without new API calls."""
    for arm in arms:
        target=folder/(arm+'.json')
        if target.exists():raise ValueError('Never overwrite a recorded prediction')
        save(target,{'arm':arm,'decision':None,'new_calls':0,'new_tokens':0,
            'source_preparation_failed':True,'error_type':retained.get('error_type','MissingCheckpoint'),
            'source_legacy':str(source/'legacy.json'),'adopted':[],'meta_continuation_probes':[]})


class DeadlineProvider:
    def __init__(self, inner, deadline):
        self.inner, self.deadline = inner, deadline

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate(self, request):
        if self.deadline and datetime.now(self.deadline.tzinfo) >= self.deadline:
            raise ResourceLimit('Overnight deadline reached before dispatch')
        return self.inner.generate(request)


def saved_context(source, row):
    folder = source / row['dataset'] / row['case_id']
    if (folder/'INITIAL_CONTEXT.json').exists():
        context=json.loads((folder/'INITIAL_CONTEXT.json').read_text(encoding='utf-8'))
        return folder,{'phase':'repair','best':context['incumbent']},context
    saved = json.loads((folder / 'recursive.json').read_text(encoding='utf-8'))
    entries = [r for r in saved.get('records', []) if r.get('stage') == 'program_execution'
               and r.get('mode') == 'live_self_revision' and 'context' in r]
    return folder, saved, copy.deepcopy(entries[0]['context']) if entries else None


def one_case(row, args, source, out, unknown):
    phase = 'repair' if row['dataset'] == 'repair' else 'diagnosis'
    folder = out / row['dataset'] / row['case_id']
    folder.mkdir(parents=True)
    if phase == 'repair':
        src, retained, context = saved_context(source, row)
        if context is None:
            for arm in args.arms:
                result = copy.deepcopy(retained)
                result.update(arm=arm, calls=0, new_calls=0,
                              retained_without_new_evaluation=True)
                save(folder / (arm + '.json'), result)
            print('RETAINED', row['case_id'], flush=True)
            return
        context_source=src/('INITIAL_CONTEXT.json' if (src/'INITIAL_CONTEXT.json').exists() else 'recursive.json')
        save(folder / 'COMMON_CONTEXT.json', {'context': context,
             'source': str(context_source),
             'source_sha256': hashlib.sha256(context_source.read_bytes()).hexdigest(),
             'selection': 'Fresh unmodified snapshot or first chronological self-revision context, as declared by source protocol; no outcome selection.',
             'prior_cost': 'All original preparation and trial-history cost is shared by reference to source; this study reports continuation cost separately.'})
    else:
        src = source / row['dataset'] / row['case_id']
        public, metadata = load_public(row)
        save(folder / 'metadata.json', metadata)
        context = None
        retained = json.loads((src / 'legacy.json').read_text(encoding='utf-8'))
        if not (src/'checkpoint.json').exists() or retained.get('decision') is None:
            preparation_failure(folder,args.arms,src,retained)
            print('RETAINED_PREPARATION_FAILURE',row['case_id'],flush=True)
            return
        provenance=validate_source(row,src,source,public,metadata)
        save(folder/'SOURCE_ENTRY_VALIDATION.json',provenance)
        if not provenance['ready_for_inference']:
            # Preserve historical point predictions without pretending they
            # have the strict source anchor needed by this continuation.
            chain_ok=provenance['immutable_source_chain_valid']
            for arm in args.arms:
                result={'arm':arm,'phase':'diagnosis','decision':copy.deepcopy(retained['decision']) if chain_ok else None,
                    'original_source_prediction':copy.deepcopy(retained['decision']),
                    'source_anchor_contract_failed':True,'immutable_source_chain_valid':chain_ok,
                    'retained_without_new_evaluation':True,'calls':0,'new_calls':0,'new_tokens':0,
                    'logical_model_tokens':0,'replays':0,'adopted':[],'updates':[],'records':[],
                    'meta_continuation_probes':[],'error_type':'SOURCE_ANCHOR_CONTRACT_FAILURE',
                    'scope':'No inference dispatched. An unchanged historical point is retained only when its immutable source chain is valid; it is not an RSI result.'}
                for field in ('error_mode','trail_full'):
                    if chain_ok and field in retained:result[field]=copy.deepcopy(retained[field])
                save(folder/(arm+'.json'),result)
            print('SOURCE_CONTRACT_BLOCKED',row['dataset'],row['case_id'],flush=True)
            return
        save(folder / 'COMMON_CONTEXT.json', {'checkpoint_source': str(src / 'checkpoint.json'),
             'initial_decision': retained.get('decision'),
             'prior_cost': 'Shared historical v28 preparation and comparison by reference, not a fresh end-to-end evaluation.'})
    common_calls=common_tokens=common_reserved=common_replays=common_queries=0
    if args.common_first:
        if phase!='repair':raise ValueError('Common-first currently supports repair only')
        inner=provider(folder/'common_first',min(6,args.calls),args.tokens,timeout_seconds=120,max_output_tokens=6000)
        ap=DeadlineProvider(GuardedProvider(inner,unknown),args.deadline)
        incumbent=context['incumbent']
        common=ProgramAgent(ap,phase='repair',arm='fixed_u',env=environment(row['task_id']),
            initial={'changes':incumbent['proposal'].get('changes') or [],'outcome':incumbent['outcome']},
            diagnosis=context['task_input'].get('v28_diagnosis'),max_calls=min(6,args.calls),
            max_replays=min(12,args.replays),max_queries=min(8,args.queries),max_rounds=1,base_trajectory=context.get('trajectory',[]),
            contrastive_repair=args.seed in {'contrast','scheduled'},frontier_repair=args.seed in {'frontier','ledger','fragment'},
            host_paired_revisions=args.seed in {'ledger','fragment'},fragment_repair=args.seed=='fragment')
        common.seed=common.u=upgraded_seed(args.seed)
        common.programs={common.u.hash:common.u.source}
        common.trials=copy.deepcopy(context['trials']);common.incumbent=copy.deepcopy(context['incumbent'])
        common.records=copy.deepcopy(context.get('observations',[]))
        try:prepared=common.run()
        except Exception as exc:
            prepared=common.result();prepared['execution_error']={'type':type(exc).__name__}
        save(folder/'COMMON_FIRST_RESULT.json',prepared)
        context=common.context();context['trials']=copy.deepcopy(common.trials)
        common_calls,common_tokens,common_reserved,common_replays=inner.calls,inner.used_tokens,inner.unknown_reserved_tokens,common.replays
        common_queries=common.diagnostic_queries
        print('COMMON_FIRST',row['case_id'],'calls',common_calls,'success',common.incumbent['outcome'].get('success'),flush=True)
    bank=ResponseBank()
    for arm in args.arms:
        method='ledger' if arm in {'legacy_fixed_meta','allocation_control'} else args.seed
        if args.deadline and datetime.now(args.deadline.tzinfo) >= args.deadline:
            save(folder / (arm + '.json'), {'arm': arm, 'decision': retained.get('decision'),
                 'best': copy.deepcopy(context['incumbent'] if phase=='repair' else retained.get('best')), 'calls': 0,
                 'new_calls':0,'new_tokens':0,'total_stage_calls':common_calls,'total_stage_tokens':common_tokens,
                 'stopped_before_start': True, 'reason': 'Night deadline'})
            continue
        remaining_calls=max(0,args.calls-common_calls)
        inner = provider(folder / arm, max(1,remaining_calls), max(1,args.tokens-common_tokens-common_reserved), timeout_seconds=120,
                         max_output_tokens=6000)
        ap = DeadlineProvider(GuardedProvider(inner, unknown), args.deadline)
        if args.shared_oracle:ap=BankProvider(ap,bank,arm)
        needs_native_output=row['dataset']=='pro' or (row['dataset']=='trail' and args.trail_native)
        kwargs = dict(phase=phase, arm=ARMS[arm], max_calls=remaining_calls-needs_native_output,
                      assay_after_success=method not in {'scoped','judger','contrast','scheduled','frontier','ledger','coverage','fragment','evidence','self_evidence','staged_evidence','selective_evidence'},
                      contrastive_repair=method in {'contrast','scheduled','evidence','self_evidence','selective_evidence'},
                      frontier_repair=method in {'frontier','ledger','fragment','evidence','self_evidence','selective_evidence'},
                      host_paired_revisions=method in {'ledger','coverage','fragment','evidence','self_evidence','staged_evidence','selective_evidence'},
                      fragment_repair=method=='fragment',
                      evidence_feedback=method in {'evidence','self_evidence','staged_evidence','selective_evidence'},
                      self_process_feedback=method in {'self_evidence','selective_evidence'},
                      action_source_acquisition=method=='staged_evidence',
                      verified_process_trigger=method=='selective_evidence',
                      allocation_control=arm in {'allocation_control','sham_recursive'},
                      max_queries=max(0,args.queries-common_queries),
                      max_neutral_parents=args.neutral_parents,
                      max_replays=max(0,args.replays-common_replays) if phase == 'repair' else 0,
                      max_rounds=args.rounds, revision_on_entry=True)
        if phase == 'repair':
            incumbent = context['incumbent']
            kwargs.update(env=environment(row['task_id']),
                 initial={'changes': incumbent['proposal'].get('changes') or [],
                          'outcome': incumbent['outcome']},
                 diagnosis=context['task_input'].get('v28_diagnosis'),
                 base_trajectory=context.get('trajectory', []))
        else:
            state = V28Checkpoint(row['case_id'], json.loads((src / 'checkpoint.json').read_text(encoding='utf-8')))
            state.register_history(public['history'])
            kwargs.update(checkpoint=state, decision=retained['decision'], history=public['history'])
        agent = ProgramAgent(ap, **kwargs)
        seed = seed_program() if arm == 'historical_fixed' else upgraded_seed(method)
        if arm=='contrast_off':seed=scheduled_contrast_program(enabled=False)
        if arm=='frontier_off':
            seed=ledger_program(frontier_enabled=False) if args.seed=='ledger' else frontier_program(enabled=False)
        if arm=='coverage_off':seed=ledger_program()
        if arm=='fragment_off':seed=fragment_program(enabled=False)
        agent.seed = agent.u = seed
        agent.programs = {seed.hash: seed.source}
        if phase == 'repair':
            agent.trials = copy.deepcopy(context['trials'])
            agent.incumbent = copy.deepcopy(context['incumbent'])
            agent.records = copy.deepcopy(context.get('observations', []))
        agent.checkpoint_callback = lambda d, arm=arm: save(folder / (arm + '_progress.json'), d)
        print('ROLE_ARM_START', row['dataset'], row['case_id'], arm, flush=True)
        try:
            result = agent.run()
        except Exception as exc:
            result = agent.result()
            result['execution_error'] = {'type': type(exc).__name__, 'traceback': traceback.format_exc()}
        if row['dataset'] == 'pro' and result.get('decision'):
            agent.max_calls=remaining_calls  # release the one reserved native output call
            try:
                result['error_mode'] = classify_mode(NativeOutputProvider(agent,'pro_native_mode'), agent.checkpoint, result['decision'],
                    (RECOVERED / 'cross_dataset_lab/taxonomy.yaml').read_text(encoding='utf-8'))
            except Exception as exc:
                result['mode_error'] = type(exc).__name__
            result.update(calls=agent.calls,logical_model_tokens=agent.logical_tokens,
                cross_arm_response_reuses=sum(bool(r.get('response_reused_across_arms')) for r in agent.records))
        if row['dataset']=='trail' and args.trail_native and result.get('decision'):
            agent.max_calls=remaining_calls
            try:
                result['trail_full']=compile_native_output(NativeOutputProvider(agent,'trail_native_output'),public,metadata,result['decision'])
            except Exception as exc:
                result['trail_native_error']=type(exc).__name__
            result.update(calls=agent.calls,logical_model_tokens=agent.logical_tokens,
                cross_arm_response_reuses=sum(bool(r.get('response_reused_across_arms')) for r in agent.records))
        result.update(arm=arm, new_calls=inner.calls, new_tokens=inner.used_tokens,
                      unknown_reserved_tokens=inner.unknown_reserved_tokens,
                      shared_common_calls=common_calls,shared_common_tokens=common_tokens,
                      shared_common_queries=common_queries,total_explicit_queries=common_queries+agent.diagnostic_queries,
                      total_stage_calls=inner.calls+common_calls,total_stage_tokens=inner.used_tokens+common_tokens,
                      logical_stage_calls=agent.calls+common_calls,
                      logical_stage_tokens=agent.logical_tokens+common_tokens,
                      stronger_handwritten_seed=arm != 'historical_fixed',
                      total_cost_scope='New continuation only; shared earlier experience referenced in COMMON_CONTEXT.')
        save(folder / (arm + '.json'), result)
        if args.shared_oracle:save(folder/arm/'oracle_reuse.json',{'reuses':ap.events,
            'logical_provider_calls':ap.calls,'logical_provider_tokens':ap.used_tokens,
            'actual_new_calls':inner.calls,'actual_new_tokens':inner.used_tokens,
            'scope':'Conditional common-response study; not an independent native model deployment run.'})
        print('ROLE_ARM_DONE', row['case_id'], arm, 'calls', inner.calls,
              'success', result['best']['outcome'].get('success'),
              'adopted', len(result['adopted']), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--datasets', nargs='+', default=['repair'])
    p.add_argument('--n', type=int, default=6)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--arms', nargs='+', choices=list(ARMS), default=['historical_fixed','strong_fixed','fixed_meta','recursive'])
    p.add_argument('--calls', type=int, default=18)
    p.add_argument('--tokens', type=int, default=1800000)
    p.add_argument('--replays', type=int, default=48)
    p.add_argument('--queries',type=int,default=80)
    p.add_argument('--neutral-parents',type=int,default=1)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--seed', choices=['role','delta','gated','scoped','judger','contrast','scheduled','frontier','ledger','coverage','fragment','evidence','self_evidence','staged_evidence','selective_evidence'], default='role')
    p.add_argument('--common-first',action='store_true')
    p.add_argument('--shared-oracle',action='store_true')
    p.add_argument('--trail-native',action='store_true')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--deadline', type=datetime.fromisoformat)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if args.common_first and ('historical_fixed' in args.arms or args.datasets!=['repair']):
        raise ValueError('Common-first is a shared stronger repair prefix; use strong_fixed/fixed_meta/recursive arms only')
    if args.seed in {'contrast','scheduled','frontier','fragment','self_evidence','selective_evidence'} and args.datasets!=['repair']:
        raise ValueError('Experimental repair methods require a repair environment')
    if args.seed=='staged_evidence' and 'repair' in args.datasets:
        raise ValueError('Staged original action acquisition is an attribution-only profile')
    if 'contrast_off' in args.arms and (args.seed!='scheduled' or args.common_first):
        raise ValueError('The contrast ablation requires an identical unmodified starting checkpoint')
    if 'frontier_off' in args.arms and (args.seed not in {'frontier','ledger'} or args.common_first or args.datasets!=['repair']):
        raise ValueError('The frontier ablation requires an identical unmodified starting checkpoint')
    if 'fragment_off' in args.arms and (args.seed!='fragment' or args.common_first):
        raise ValueError('The fragment ablation requires an identical starting checkpoint')
    if ((args.seed=='coverage' and 'repair' in args.datasets)
            or ('coverage_off' in args.arms and args.seed!='coverage')):
        raise ValueError('The source coverage policy requires frozen attribution preparation')
    if {'legacy_fixed_meta','allocation_control'} & set(args.arms) and (args.seed!='evidence' or args.common_first):
        raise ValueError('Use the ledger controls against evidence feedback without a shared method prefix')
    if 'sham_recursive' in args.arms and (args.seed not in {'evidence','self_evidence','staged_evidence','selective_evidence'} or args.common_first):
        raise ValueError('The recursive sham requires the evidence seed without a shared method prefix')
    if args.seed in {'self_evidence','selective_evidence'} and args.common_first:
        raise ValueError('The explicit self-process profile uses independent complete arm histories')
    source = HERE / 'studies' / args.source
    if not any((source/f).exists() for f in ('PREDICTIONS_FROZEN.json','SNAPSHOTS_FROZEN.json')) or (source / 'INVALID_RUN.json').exists():
        raise ValueError('A valid, frozen source run is required')
    cohort = json.loads((source / 'cohort.json').read_text(encoding='utf-8'))
    rows = []
    for dataset in args.datasets:
        selected = [r for r in cohort['rows'] if r['dataset'] == dataset][args.offset:args.offset+args.n]
        if len(selected) < args.n:
            raise ValueError('Requested cohort exceeds frozen source population')
        rows.extend(selected)
    out = HERE / 'studies' / args.run
    out.mkdir(exist_ok=False)
    save(out / 'cohort.json', dict(cohort, rows=rows,
         selection='Dataset-filtered slice of frozen public-hash cohort; no score-based selection.'))
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'audit_source_provenance.py', HERE / 'run_attribution.py',
             HERE / 'run_frozen_recovery.py', HERE / 'run_repair.py',
             HERE.parent / 'upgrade_v2/runtime/http_provider.py',
             HERE.parent / 'implementation/corex_rsi/tau2_adapter.py']
    protocol = {'args': dict(vars(args), deadline=args.deadline.isoformat() if args.deadline else None),
         'source': str(source), 'max_new_calls': len(rows) * len(args.arms) * args.calls,
         'arms': args.arms, 'held_out': False,
         'fairness': 'Identical prior public experience, API primitives, per-arm calls/tokens/replays. Strong fixed and self-editing arms share the same handwritten role seed. Historical fixed is an additional weaker reference.',
         'source_cost': 'Shared by reference; report separately from new continuation cost.',
         'scoring': 'Only after all predictions are frozen.',
         'pro_mode_classification': 'One call reserved within each arm total call ceiling, using the public taxonomy; official Joint includes error mode.',
         'trail_native_output':'When enabled, reserve one charged model call for exhaustive source-anchored native span/category output. Report native Joint/location/weighted F1 and supplementary pair precision on all frozen rows.',
         'common_first':'When enabled, one real stronger-method invocation is shared by all arms, its calls/tokens/replays charged to every arm ceiling; verified output is retained by all descendants.',
         'paired_response_control':'Within each old/new task or meta probe, identical request sequences share old-branch responses; both branches are charged logical calls/tokens. Actual paid API savings from this coupling are not algorithmic RSI efficiency gains.',
         'fixed_meta_executor':'Seed entire revise/self-diagnosis path is fixed; editable task source is passed as context. Freeze task code and meta code separately, not only the text of revise.',
         'scoped_revision':'Task-only, meta-only or joint source edits. Meta-only gets a paired reviser assay rather than redundant task probes; verified terminal repair ends the run without post-success meta assays. Deferral allocation gain is separate from actual new descendant generation.',
         'contrastive_diagnostics':'The contrast seed permits the same validated public read-only query before and after a known completed intervention. A post-query consumes one replay and one explicit query; it does not expose assertion identities or change the evaluator.',
         'scheduled_contrast':'When selected, pair one normally requested public query at a nonterminal partial plan. The contrast_off arm uses the same fixed method and prompts with the additional replay disabled.',
         'public_action_frontier':'After two flat checkpoints test up to three previously unused documented actions bound to actual compatible executions. Every evaluated candidate uses the ordinary replay quota. frontier_off has the same fixed planner with that search disabled.',
         'ledger_revision':'One compact evidence-grounded edit using actual method receipts. Only the matched host test can execute candidates; no candidate self-test and second execution before admission. All strong arms share exact terminal source augmentation and grounded repair affordance search when applicable.',
         'source_frontier':'After two regular attempts reserve one hypothesis slot for previously untargeted original events outside the active pool. Require normal exact citations and keep the original comparator and blind review. coverage_off keeps the prior fixed method.',
         'verified_repair_fragments':'Preserve ordered action groups from two actual clean replays with lower goal deficit after insertion. Candidate merges preserve both tested action orders and require a fresh normal replay. fragment_off disables only this search.',
         'discriminating_feedback':'Exact one-action deletion contrasts and blinded predeclared source-prediction checks. Neutral child must produce a discriminating receipt the parent did not. Allocation control runs the unedited method in both slots and charges both.',
         'sham_recursive':'Same evidence seed and recursive candidate generator. Candidate generation and paired slots are charged. Proposed persistent edits are discarded. Task probes execute the old task program twice; meta probes execute the old reviser twice on the same proposed anchor source and may test its temporary task descendants. The proposed new reviser is never executed or adopted. This isolates adaptive-code effects from allocation/sampling; historical allocation_control remains a separate ledger fixed-meta control.',
         'source_verification_scope':'Reserved raw-source slots are withheld only from the current diagnostic drafting program. Original v28 may already have read the whole trace; its existing fallible reason is visible as a hypothesis and cannot earn new source credit. This is not a pipeline-level evidence holdout.',
         'source_entry_validation':'Before any attribution continuation request, verify the frozen source/prediction chain and strict initial own-card citation. Invalid source anchoring blocks new inference, keeps every selected case, and preserves a historical point only if its immutable source chain is valid. No old quote/card/window is rewritten to pass.',
         'repair_effect_scope':'Exact local action tests include both observed public sensor readings. A changed sensor with zero aggregate goal improvement is a conditional state effect with unresolved goal relevance. Optional non-default post-plan public queries consume the same replay/query budgets for every evidence arm.',
         'strict_meta_utility':'Evidence-profile admission requires a changed and actually used next task method with superior task quality beyond all old-branch discoveries and all new reviser immediate discoveries. Less cost for the same partial failure is not a recursive-method gain.',
         'self_evidence_profile':'When selected, every strong control shares archive-aware probe selection, a protected final incumbent and accurate source/input/selection/probe events. revise calls the same program improve(self) for fallible v28 process attribution before editing. Actual self-diagnosis calls are charged. Meta continuation reserves at least four calls per branch and two later live calls. Handwritten archive fixes alone are not RSI gains.',
         'staged_evidence_profile':'When selected, first freeze one existing action-card choice and retrieve that original event before drafting. The acquired step leaves the remaining verification set permanently; it is drafting evidence, not new verification credit. Only another remaining original step can check predeclared predictions. Every strong arm shares the phase guards. Meta probes allow at least six calls per branch and retain four live calls; task probes allow up to five calls.',
         'selective_evidence_profile':'When selected, all strong arms share the archive method and factual event trigger. Only a current-function contract/output error or two explicitly paid live turns with no fresh execution/query/public evidence can trigger self-diagnosis/editing. Task failure or unchanged score does not. Paid investigation consumes those exact event keys once; new events may reopen the gate. Avoiding unnecessary editing is a shared controller repair, not a measured recursive gain.',
         'shared_oracle_scope':'When enabled, identical request occurrence sequences across all arms of one case share actual completed responses. This is conditional variance-controlled development evidence, not independent deployment/SOTA evidence. Every logical call/token is charged to each arm.',
         'code': {str(f.relative_to(HERE.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    save(out / 'protocol.json', protocol)
    for f in files:
        target = out / 'code_snapshot' / f.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
    if args.prepare_only:
        print('ROLE_PREFLIGHT', len(rows), 'cases', len(args.arms), 'arms', flush=True)
        return
    load_config()
    unknown = set()
    for f in (HERE / 'studies').rglob('api.json'):
        ledger = json.loads(f.read_text(encoding='utf-8'))
        unknown.update(r['request_hash'] for r in ledger.get('receipts', [])
                       if r['status'] in {'UNKNOWN', 'IN_FLIGHT'})
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in concurrent.futures.as_completed([
            pool.submit(one_case, row, args, source, out, unknown) for row in rows]):
            future.result()
    frozen = {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in out.rglob('*.json') if f.stem in args.arms}
    if len(frozen) != len(rows) * len(args.arms):
        raise ValueError('Incomplete prediction accounting')
    save(out / 'PREDICTIONS_FROZEN.json', frozen)
    scores = []
    for row in rows:
        folder = out / row['dataset'] / row['case_id']
        for arm in args.arms:
            result = json.loads((folder / (arm + '.json')).read_text(encoding='utf-8'))
            if row['dataset'] == 'repair':
                best = result.get('best') or {}
                score = {'success': bool(best.get('outcome', {}).get('success')),
                         'absolute_error': best.get('outcome', {}).get('absolute_error')}
            else:
                score = score_frozen(row, result, json.loads((folder / 'metadata.json').read_text(encoding='utf-8')),trail_native=args.trail_native)
            scores.append({'dataset': row['dataset'], 'case_id': row['case_id'], 'arm': arm,
                 'score': score, 'new_calls': result.get('new_calls', 0),
                 'new_tokens': result.get('new_tokens', 0),
                 'total_stage_calls': result.get('total_stage_calls',0),
                 'total_stage_tokens': result.get('total_stage_tokens',0),
                 'logical_stage_calls':result.get('logical_stage_calls',result.get('total_stage_calls',0)),
                 'logical_stage_tokens':result.get('logical_stage_tokens',result.get('total_stage_tokens',0)),
                 'paired_response_reuses':result.get('paired_model_response_reuses',0),
                 'cross_arm_response_reuses':result.get('cross_arm_response_reuses',0),
                 'adopted': len(result.get('adopted', [])),
                 'meta_gains': sum(t['new_meta_measured_gain'] for t in result.get('meta_continuation_probes', [])),
                 'meta_policy_gains':sum(bool(t.get('new_meta_policy_gain')) for t in result.get('meta_continuation_probes',[])),
                 'retained': result.get('retained_without_new_evaluation', False)})
    save(out / 'scores.json', scores)
    print('ROLE_STUDY_COMPLETE', args.run, flush=True)


if __name__ == '__main__':
    main()
