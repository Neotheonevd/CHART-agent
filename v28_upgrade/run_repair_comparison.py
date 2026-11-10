"""Matched recovery baselines on sealed additive-v28 test cases."""
import argparse
import copy
import json
import os
from pathlib import Path

import run_v28_additive_upgrade as original
import run_three_capability_trial as shared
from draft_rsi.repair_predicates import observed_permissions
from run_attribution import HERE, load_config
from run_capability_pilot import read, sha, study
from v28_rsi.additive_io import durable_save as save, install_io_safety
from v28_rsi.additive_memory import ExperienceLedger, SkillLedger
from v28_rsi.additive_repair import AdditiveRepairSession, DiagnosisAttachment, NativeBudget
from v28_rsi.core import digest
from v28_rsi.executable_repair_skills import public_inputs
from v28_rsi.pooled_http import install
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.repair import PLANNER, RepairSession
from v28_rsi.replay_memory_repair import ReplayMemoryRepairSession
from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
from v28_rsi.strong_ledger_policy import StrongLedgerPolicy

HISTORICAL = ('v28_base', 'v28_experience', 'v28_rsi')
BASELINES = ('react_repair', 'reflexion_repair', 'strong_fixed_search')
DEVELOPMENT = ('v28_rsi', 'corex_replay_memory')
FALLBACK = ('react_repair', 'corex_evidence_fallback')
VERIFIED_FALLBACK = ('corex_evidence_fallback', 'corex_verified_continuation')
PLANNED_FALLBACK = (*VERIFIED_FALLBACK, 'corex_planned_continuation')
REACT = (
    'Repair the observed failure. Alternate brief reasoning and grounded tool actions. '
    'Keep a working hypothesis, update it on observations, and combine complementary fixes '
    'in the next complete replay. Include a brief "reason" in every response.\n' + PLANNER
)
REFLECT = (
    'Reflect on the attempted repair using only the user goal, actual observations and failed replay. '
    'Identify the concrete mistake, what worked, and one testable change in strategy for the next attempt. '
    'Return JSON {"lesson":"concise actionable lesson"}. Do not produce an action plan.'
)


def budget_interrupted(result):
    error = result.get('error', '')
    text = error.get('message', '') if isinstance(error, dict) else error
    return text in ('Frozen global budget exhausted', 'Frozen batch budget or transport stop')


def prepare(name, start, count, token_cap, previous=None, development=False, fallback=False, full=False,
            verified_continuation=False, planned_continuation=False):
    source = study('v28_additive_86')
    continuation = study('v28_additive_87')
    cohort = read(source / 'COHORT.json')
    assert not fallback or (not development and not previous)
    assert not full or (fallback and not development and not previous)
    if verified_continuation and (not fallback or full):
        raise ValueError('Verified continuation requires the matched fallback test')
    if planned_continuation and not verified_continuation:
        raise ValueError('Planned continuation requires the fixed verified control')
    prior_pin = None
    if development:
        assert not previous
        eligible = [r for r in cohort if r['stream_split'] == 'train' and r['family'] == 'mms'
            and (source / 'cases' / str(r['ordinal']) / 'SHARED_V28_CONTEXT.json').exists()]
        ordinals = {r['ordinal'] for r in eligible[:count]}
        assert len(ordinals) == count
    elif previous:
        prior = study(previous)
        prior_pin = sha(prior / 'PREDICTIONS.json')
        assert read(prior / 'PREDICTIONS_FROZEN.json')['sha256'] == prior_pin
        past = read(prior / 'PREDICTIONS.json')
        ordinals = {r['ordinal'] for r in past if any(budget_interrupted(r[a]) for a in BASELINES)}
    elif full:
        ordinals = set(range(180))
    else:
        ordinals = set(range(start, start + count))
    split = 'train' if development else 'test'
    selected = [r for r in cohort if (full or r['stream_split'] == split) and r['ordinal'] in ordinals]
    assert selected and len(selected) == len(ordinals)
    count = len(selected)
    cases = {}
    for row in selected:
        ordinal = row['ordinal']
        root = source if ordinal < 147 else continuation
        folder = root / 'cases' / str(ordinal)
        paths = [folder / 'SHARED_V28_CONTEXT.json', *(folder / a / 'RESULT.json' for a in HISTORICAL)]
        cases[str(ordinal)] = {str(p.relative_to(HERE)): sha(p) if p.exists() else None for p in paths}
    code = [Path(__file__), HERE / 'run_v28_additive_upgrade.py', HERE / 'run_three_capability_trial.py',
        HERE / 'run_who184_accumulation.py', HERE / 'run_who184_guarded.py',
        HERE / 'run_skill_stream.py', HERE / 'run_executable_skill_trial.py',
        HERE / 'run_capability_pilot.py', HERE / 'run_attribution.py', HERE / 'run_repair.py',
        *sorted((HERE / 'v28_rsi').rglob('*.py')),
        HERE.parent / 'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    if verified_continuation:
        code.append(HERE / 'draft_rsi/repair_predicates.py')
    out = study(name)
    out.mkdir()
    for p in code:
        dest = out / 'code_snapshot' / p.relative_to(HERE.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    save(out / 'COHORT.json', selected)
    save(out / 'PROTOCOL.json', {
        'arms': DEVELOPMENT if development else HISTORICAL + (
            PLANNED_FALLBACK if planned_continuation else VERIFIED_FALLBACK if verified_continuation
            else FALLBACK if fallback else BASELINES),
        'ordinals': sorted(ordinals),
        'selection': ('All 180 archived ordinals, 90 development and 90 frozen test' if full else
            'First MMS development ordinals with a saved common prefix' if development else 'Contiguous frozen ordinals')
            + ', independent of repair results',
        'development': development,
        'fallback': fallback,
        'verified_continuation': verified_continuation,
        'planned_continuation': planned_continuation,
        'full': full,
        'reuse_sources': {source: sha(study(source) / 'PROTOCOL.json')
            for source in ('repair_matched_90', 'repair_fallback_93')} if full else {},
        'frozen_knowledge_sha256': sha(source / 'FROZEN_MEMORY.json') if development else None,
        'model': 'deepseek-flash', 'physical_new_token_cap': token_cap,
        'physical_new_call_cap': count * (len(DEVELOPMENT) if development else
            len(PLANNED_FALLBACK) if planned_continuation else len(FALLBACK) if fallback else len(BASELINES)) * original.CASE_CALLS,
        'case_caps': {'model_calls': original.CASE_CALLS, 'tokens_including_reservations': original.CASE_TOKENS,
            'queries': original.NATIVE_QUERIES, 'replays': original.NATIVE_REPLAYS, 'actions_per_replay': 10},
        'scope': ('Development-only MMS mechanism check. Shared frozen experience and skills; no test generalization claim.'
                  if development else 'Controlled tau2 recovery on previously used development corpus. No official dialogue or SOTA claim.'),
        'comparison': ('Both arms run the original fallback from the same archived v28 RSI result and residual budget. '
            'The verified arm may use remaining native budget for one additional candidate after fallback fails.'
            if verified_continuation else 'ReAct receives its full suffix allowance. CoREx fallback starts from its sealed result and receives '
            'only the unspent calls, tokens, queries and replays. Retain prior successes and charge all prior CoREx costs.'
            if fallback else 'Replay only new suffixes. All arms charged the same archived initial repair and v28 diagnosis.'),
        'planner_ablation': ('Fixed and planned arms share native operations and caps. Fixed keeps the incumbent as the '
            'verification anchor; planned may select a tied native trial with strictly better public transport evidence.'
            if planned_continuation else None),
        'methods': {'react_repair': 'ReAct adaptation for snapshot replays',
            'reflexion_repair': 'ReAct adaptation plus a verbal lesson after each unsuccessful replay',
            'strong_fixed_search': 'Existing StrongLedger fixed executor with its native search'},
        'code': {str(p.relative_to(HERE.parent)): sha(p) for p in code},
        'cohort_sha256': sha(out / 'COHORT.json'), 'case_files': cases,
        'previous': previous, 'prior_prediction_sha256': prior_pin,
    })
    save(out / 'STATUS.json', {'stage': 'prepared', 'n': count, 'completed': 0})


def schedule_repair(response, previous_replays, history, queries_left):
    """Select one grounded operation using feedback from earlier native attempts."""
    changes = response.get('changes')
    known = isinstance(changes, list) and digest(changes) in previous_replays
    tried = {digest(observation['query']) for turn in history
             for observation in turn.get('observations', ())}
    candidates = response.get('queries')
    fresh = [query for query in candidates if isinstance(query, dict) and digest(query) not in tried
             ] if isinstance(candidates, list) and queries_left > 0 else []
    last = history[-1] if history else {}
    failed_replay = 'outcome' in last and not last['outcome'].get('success')
    if fresh and (known or not isinstance(changes, list) or failed_replay):
        reason = 'avoid_duplicate_replay' if known else 'inspect_before_next_intervention'
        return 'diagnose', reason, fresh[:1]
    if isinstance(changes, list):
        return 'replay', 'reuse_exact_receipt' if known else 'test_new_intervention', []
    if response.get('stop') is True:
        return 'stop', 'no_grounded_intervention_proposed', []
    return 'replan', 'no_new_executable_action', []


def act(model, env, context, reflect, previous_replays=None, *, scheduled=False):
    if scheduled and previous_replays is None:
        previous_replays = {}
    best = context['initial']
    history, lessons = [], []
    diagnosis = context['diagnosis_receipt']['decision']
    inputs = {'public_requirements': env.public_instructions, 'v28_diagnosis': diagnosis,
        'initial_diagnostics': env.execute()['public_diagnostics'], 'tools': env.replay_specification(),
        'action_budget': 10, 'prefix_feedback': context['initial_feedback']}
    prompt = REACT
    if previous_replays:
        inputs['prior_native_replays'] = list(previous_replays.values())[-6:]
        prompt += ('\nPrior replays are actual results from the same original snapshot. Preserve witnessed prerequisites '
            'and test a remaining blocker with a different query or plan. If useful fixes address different blockers, '
            'combine them in a single replay and verify the final result. Avoid exact plans already evaluated.')
    if scheduled:
        prompt += ('\nIf one read-only diagnostic can discriminate an unresolved prerequisite, include it in '
            'queries. You may provide one candidate diagnostic together with changes; the scheduler chooses '
            'which to execute first. If no grounded action remains, return JSON {"stop":true}.')

    def ask(prompt, evidence):
        return model.generate({'messages': [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False)}]})

    while model.calls < model.max_calls and env.replays < env.replay_cap and not best['outcome']['success']:
        evidence = dict(inputs, incumbent=best, recent_interactions=history[-8:], lessons=lessons[-3:])
        response = ask(prompt, evidence)
        turn = {'response': response}
        decision = 'replay' if isinstance(response.get('changes'), list) else 'diagnose'
        queries = response.get('queries', [])
        if scheduled:
            decision, reason, queries = schedule_repair(
                response, previous_replays, history, env.query_cap - env.queries)
            turn['dispatch'] = {'action': decision, 'reason': reason,
                                'queries_left': env.query_cap - env.queries,
                                'replays_left': env.replay_cap - env.replays}
        history.append(turn)
        if decision == 'stop':
            break
        if decision == 'replay':
            try:
                key = digest(response['changes'])
                known = previous_replays.get(key) if previous_replays is not None else None
                outcome = known['outcome'] if known is not None else env.execute(response['changes'])
                trial = {'changes': response['changes'], 'outcome': outcome}
                turn['outcome'] = outcome
                if known is not None:
                    turn['reused_native_replay'] = True
                elif previous_replays is not None:
                    previous_replays[key] = trial
                if RepairSession.quality(trial) < RepairSession.quality(best):
                    best = trial
            except (ValueError, KeyError, TypeError) as exc:
                turn['error'] = str(exc)
            if reflect and not best['outcome']['success'] and model.calls + 1 < model.max_calls:
                lesson = ask(REFLECT, dict(evidence, failed_replay=turn)).get('lesson')
                if isinstance(lesson, str):
                    lessons.append(lesson[:2000])
        elif decision == 'diagnose':
            observations = turn['observations'] = []
            for query in queries[:min(6, env.query_cap - env.queries)]:
                try:
                    observations.append({'query': query, 'value': env.diagnose(
                        query['name'], query.get('arguments', {}), query.get('requestor', 'user'))})
                except (ValueError, KeyError, TypeError) as exc:
                    observations.append({'query': query, 'error': str(exc)})
    return {'success': bool(best['outcome']['success']), 'best': best, 'history': history, 'lessons': lessons}


def permission_anchor_eligible(env, trial, public):
    plan = trial.get('changes')
    if (not isinstance(plan,list) or len(plan)>=10 or trial['outcome'].get('errors')
            or trial['outcome'].get('interventions_executed')!=plan
            or env.replays+(2 if plan else 1)>env.replay_cap):
        return False
    refuels = [a for a in plan if a['name']=='refuel_data']
    if refuels:
        try:
            amounts = [float(a['arguments']['gb_amount']) for a in refuels]
        except (ValueError,KeyError,TypeError):
            return False
        amount = sum(amounts)
        if public['allowed_gb'] is None or not all(v>0 for v in amounts) or not 0<amount<=public['allowed_gb']:
            return False
    return True


def transport_witnesses(trial):
    """Publicly observed MMS transport prerequisites, scoped to one native plan."""
    observations = trial['outcome'].get('public_diagnostics',{})
    network = dict(line.split(': ',1) for line in observations.get('check_network_status','').casefold().splitlines()
                   if ': ' in line)
    witnesses = {key for key,expected in (
        ('airplane mode','off'),('sim card status','active'),('cellular connection','connected'),
        ('mobile data enabled','yes')) if network.get(key)==expected}
    if network.get('cellular network type') in {'3g','4g','5g','lte'}:
        witnesses.add('mms-capable network')
    if 'MMSC URL (for picture messages): http' in observations.get('check_apn_settings',''):
        witnesses.add('configured MMSC')
    return witnesses


def plan_permission_anchor(env, best, trials, public, grants):
    current = transport_witnesses(best)
    candidates = [t for t in trials.values() if permission_anchor_eligible(env,t,public)
                  and not t['outcome'].get('success')
                  and t['outcome'].get('absolute_error')==best['outcome']['absolute_error']
                  and transport_witnesses(t)>current
                  and (not grants or any(action not in t['changes'] for action in grants.values()))]
    return max(candidates,key=lambda t:(len(transport_witnesses(t)),-len(t['changes'])),default=best)


def witnessed_wifi_correction(history, trials):
    """Reuse an actual OFF transition only when the original state was observed ON."""
    on = any(obs.get('query',{}).get('name')=='check_wifi_calling_status'
             and obs.get('value',{}).get('text')=='Wi-Fi Calling is currently turned ON.'
             for turn in history for obs in turn.get('observations',[]))
    if on:
        for trial in trials.values():
            outcome = trial['outcome']
            executed,receipts = outcome.get('interventions_executed',[]),outcome.get('tool_results',[])
            if len(executed)!=len(receipts):
                continue
            for action,receipt in zip(executed,receipts,strict=True):
                if (action['name']==receipt.get('name')=='toggle_wifi_calling'
                        and action['requestor']==receipt.get('requestor')=='user'
                        and receipt.get('result','').startswith('Wi-Fi Calling is now OFF.')):
                    return action
    return None


def verified_permission_continuation(env, result, trials, *, planned=False):
    """Compose witnessed grants onto one selected failed plan using its spare budget."""
    if result['success'] or env.queries>=env.query_cap:
        return
    public = public_inputs(env.public_instructions)
    best = result['best']
    if 'mms' not in public['goal_text'].casefold() or not permission_anchor_eligible(env,best,public):
        return
    witnesses = {}
    for trial in trials.values():
        outcome = trial['outcome']
        executed, receipts = outcome.get('interventions_executed',[]), outcome.get('tool_results',[])
        if len(executed)!=len(receipts):
            continue
        for action, receipt in zip(executed,receipts,strict=True):
            if (action.get('requestor')!='user' or action.get('name')!='grant_app_permission'
                    or receipt.get('requestor')!='user' or receipt.get('name')!='grant_app_permission'):
                continue
            app = action['arguments'].get('app_name')
            permission = action['arguments'].get('permission')
            if isinstance(app,str) and isinstance(permission,str) and receipt.get('result','').startswith(
                    f"Success. Permission '{permission}' granted to app '{app}'."):
                witnesses.setdefault(app,{})[permission] = action
    wifi = witnessed_wifi_correction(result['history'],trials) if planned else None
    if len(witnesses)>1 or (not witnesses and wifi is None):
        return
    app, grants = next(iter(witnesses.items()),(None,{}))
    anchor = plan_permission_anchor(env,best,trials,public,grants) if planned else best
    plan = anchor['changes']
    if wifi and any(action['name'] in ('toggle_wifi_calling','set_wifi_calling','reset_network_settings') for action in plan):
        wifi = None
    if app is None and wifi is None:
        return
    turn = {'dispatch':{'action':'verified_permission_continuation','anchor':'alternate' if anchor is not best else 'incumbent',
                        'anchor_hash':digest(plan),'transport_witnesses':sorted(transport_witnesses(anchor)),
                        'planned_wifi_correction':bool(wifi)}}
    result['history'].append(turn)
    try:
        additions = []
        if app is not None:
            query = {'name':'check_app_permissions','requestor':'user','arguments':{'app_name':app}}
            turn['query'] = query
            args = query['name'],query['arguments'],query['requestor']
            observation = env.diagnose_after(plan,*args) if plan else env.diagnose(*args)
            turn['observation'] = observation
            current = observed_permissions(query,observation)
            if current is None:
                return
            additions = [action for permission,action in grants.items()
                         if permission.casefold() not in current and action not in plan]
        if len(additions)>2:
            return
        if wifi:
            additions.append(wifi)
        if not additions or len(plan)+len(additions)>10:
            return
        end = next((i for i,action in enumerate(plan) if action['name']=='can_send_mms'),len(plan))
        changes = plan[:end]+additions+plan[end:]
        if digest(changes) in trials:
            return
        turn['response'] = {'changes':changes}
        turn['outcome'] = env.execute(changes)
        candidate = {'changes':changes,'outcome':turn['outcome']}
        if RepairSession.quality(candidate)<RepairSession.quality(best):
            result['best'] = candidate
            result['success'] = bool(candidate['outcome']['success'])
    except (ValueError,KeyError,TypeError,RuntimeError) as exc:
        turn['error'] = str(exc)


def fallback_from_archive(model, env, context, archived, *, scheduled=False, verified_continuation=False,
                          planned_continuation=False):
    replays = {}
    for record in archived.get('feedback', []):
        trial = record.get('trial')
        if not trial or not trial.get('changes'):
            continue
        outcome = trial['outcome']
        if 'interventions_executed' in outcome:
            replays[digest(trial['changes'])] = {'changes': trial['changes'], 'outcome': outcome}
    result = act(model, env, dict(context, initial=archived['best']), False,
                 previous_replays=replays, scheduled=scheduled)
    if verified_continuation:
        verified_permission_continuation(env,result,replays,planned=planned_continuation)
    return result


def strong(model, env, context, case_id):
    engine = ProgramAgent(model, phase='repair', arm='fixed_u', env=env,
        diagnosis=context['diagnosis_receipt']['decision'], initial=context['initial'],
        initial_feedback=context['initial_feedback'], max_calls=model.max_calls,
        max_replays=env.replay_cap - env.replays, max_queries=env.query_cap - env.queries,
        host_paired_revisions=True, evidence_feedback=True)
    episode = StrongLedgerEpisode(engine, StrongLedgerPolicy.seed(), task_key=case_id,
        split='test', namespace='matched_repair_reference', within=False, recursive=False)
    result = episode.run(maximum=24)
    return {'success': bool(engine.incumbent['outcome']['success']), 'best': engine.incumbent, 'report': result}


def frozen_corex(model, env, context, knowledge, variant):
    experience = ExperienceLedger([{k: v for k, v in n.items() if k != 'id'} for n in knowledge['experience']['notes']])
    experience.freeze()
    skills = SkillLedger(knowledge['skills']['anchors'])
    skills.active = copy.deepcopy(knowledge['skills']['active'])
    skills.archive = copy.deepcopy(knowledge['skills']['archive'])
    skills.freeze()
    session_type = ReplayMemoryRepairSession if variant else AdditiveRepairSession
    runner = session_type(model, env, attachment=DiagnosisAttachment(**context['diagnosis_receipt']),
        experience=experience, skills=skills, max_calls=model.max_calls, rounds=8,
        initial=context['initial'], initial_feedback=context['initial_feedback'])
    try:
        result = runner.run()
    except Exception as exc:
        result = runner.result()
        result['error'] = {'type': type(exc).__name__, 'message': str(exc)[:1000]}
    return {'success': bool(result['best']['outcome']['success']), 'best': result['best'],
        'report': result, 'reused_native_replays': sum(
            e['stage'] == 'exact_native_replay_reused' for e in result['additive_attachment_events']),
        **({'error': result['error']} if 'error' in result else {})}


def load_full_reuse(out, protocol):
    reused = {}
    manifest = {}
    for name, pin in protocol['reuse_sources'].items():
        source = study(name)
        assert sha(source / 'PROTOCOL.json') == pin
        assert read(source / 'STATUS.json')['stage'] == 'complete'
        prediction = source / 'PREDICTIONS.json'
        seal = sha(prediction)
        assert read(source / 'PREDICTIONS_FROZEN.json')['sha256'] == seal
        manifest[name] = seal
        for row in read(prediction):
            for arm in FALLBACK:
                if arm in row and not budget_interrupted(row[arm]):
                    reused[(row['ordinal'], arm)] = dict(row[arm], reused_from=name)
    save(out / 'REUSE_FROZEN.json', {'source_prediction_sha256': manifest,
        'predictions': [{'ordinal': i, 'arm': a, 'result': r} for (i, a), r in sorted(reused.items())]})
    return reused


def summarize(results, arms, target):
    scores = {}
    for arm in arms:
        wins = [r['ordinal'] for r in results if r[target]['success'] and not r[arm]['success']]
        losses = [r['ordinal'] for r in results if r[arm]['success'] and not r[target]['success']]
        scores[arm] = {'success': sum(r[arm]['success'] for r in results), 'n': len(results),
            'corex_only': wins, 'baseline_only': losses,
            'errors': [r['ordinal'] for r in results if r[arm].get('error')],
            'reused_native_replays': sum(r[arm].get('reused_native_replays', 0) for r in results),
            'logical_calls': sum(r[arm].get('total_logical_calls', 0) for r in results),
            'logical_tokens': sum(r[arm].get('total_known_plus_reserved_tokens', 0) for r in results)}
    return scores


def execute(name):
    out = study(name)
    protocol = read(out / 'PROTOCOL.json')
    assert sha(out / 'COHORT.json') == protocol['cohort_sha256']
    for rel, pin in protocol['code'].items():
        assert sha(HERE.parent / rel) == pin
    for files in protocol['case_files'].values():
        for rel, pin in files.items():
            path = HERE / rel
            assert (sha(path) if path.exists() else None) == pin
    previous = study(protocol['previous']) if protocol.get('previous') else None
    prior = {}
    if previous:
        assert sha(previous / 'PREDICTIONS.json') == protocol['prior_prediction_sha256']
        prior = {r['ordinal']: r for r in read(previous / 'PREDICTIONS.json')}
    session_path = HERE / 'RESEARCH_SESSION_2026-11-05.json'
    assert not read(session_path).get('active_paid_run')
    rows = read(out / 'COHORT.json')
    development = protocol.get('development', False)
    fallback = protocol.get('fallback', False)
    verified_continuation = protocol.get('verified_continuation', False)
    planned_continuation = protocol.get('planned_continuation', False)
    full = protocol.get('full', False)
    knowledge = None
    if development:
        state_path = study('v28_additive_86') / 'FROZEN_MEMORY.json'
        assert sha(state_path) == protocol['frozen_knowledge_sha256']
        knowledge = read(state_path)
    original.environment(rows[0]['task_id']).execute()
    load_config()
    assert os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash') == protocol['model']
    assert os.environ.get('DEEPSEEK_API_BASE', 'https://api.deepseek.com').rstrip('/') == 'https://api.deepseek.com'
    with (out / 'STARTED.json').open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, handle)
    save(session_path, dict(read(session_path), active_paid_run=name, no_active_paid_queue=False))
    try:
        reused = load_full_reuse(out, protocol) if full else {}
        install()
        shared.transport.transport.MAX_CALLS = protocol['physical_new_call_cap']
        shared.transport.transport.MAX_TOKENS = protocol['physical_new_token_cap']
        gate = install_io_safety()(out)
        results = [r for r in prior.values() if r['ordinal'] not in protocol['ordinals']]
        for row in rows:
            ordinal = row['ordinal']
            paths = list(protocol['case_files'][str(ordinal)])
            context = read(HERE / paths[0]) if protocol['case_files'][str(ordinal)][paths[0]] else None
            historic = {arm: read(HERE / path) for arm, path in zip(HISTORICAL, paths[1:])}
            item = {'ordinal': ordinal, 'family': row['family'], 'split': row['stream_split'],
                'shared_prefix_available': context is not None}
            if not development:
                for arm, result in historic.items():
                    item[arm] = {key: result[key] for key in ('success', 'total_logical_calls',
                        'total_known_plus_reserved_tokens', 'native_queries', 'native_replays', 'error') if key in result}
            prefix = historic['v28_base']
            prefix_calls = prefix['shared_prefix_calls']
            prefix_tokens = prefix['shared_prefix_tokens'] + prefix.get('shared_prefix_unknown_reserved_tokens', 0)
            if full:
                for arm in HISTORICAL:
                    item[arm].setdefault('total_logical_calls', prefix_calls)
                    item[arm].setdefault('total_known_plus_reserved_tokens', prefix_tokens)
            active_arms = DEVELOPMENT if development else (
                PLANNED_FALLBACK if planned_continuation else VERIFIED_FALLBACK if verified_continuation
                else FALLBACK if fallback else BASELINES)
            for arm in active_arms:
                if (ordinal, arm) in reused:
                    item[arm] = reused[(ordinal, arm)]
                    continue
                if ordinal in prior and not budget_interrupted(prior[ordinal][arm]):
                    item[arm] = prior[ordinal][arm]
                    continue
                folder = out / 'cases' / str(ordinal) / arm
                archived = historic['v28_rsi'] if arm in PLANNED_FALLBACK else None
                spent_calls = archived.get('total_logical_calls', prefix_calls) if archived else prefix_calls
                spent_tokens = archived.get('total_known_plus_reserved_tokens', prefix_tokens) if archived else prefix_tokens
                model = shared.Model(gate, folder / 'model', calls=original.CASE_CALLS - spent_calls,
                    token_cap=original.CASE_TOKENS - spent_tokens)
                if ordinal in prior:
                    previous_model = previous / 'cases' / str(ordinal) / arm / 'model'
                    for request in previous_model.glob('call_*/REQUEST.json'):
                        journal = request.with_name('api.json')
                        response = request.with_name('RESULT.json')
                        if not journal.exists() or not response.exists():
                            continue
                        receipt, = read(journal)['receipts']
                        raw = read(response)
                        if receipt['status'] == 'COMPLETE':
                            key = digest(model.prepare(read(request))[0])
                            assert key == receipt['request_hash']
                            assert digest(raw) == receipt['parsed_response_hash']
                            gate.bank[key] = (raw, receipt['usage']['total_tokens'], str(response))
                env = NativeBudget(original.environment(row['task_id']), queries=original.NATIVE_QUERIES,
                    replays=original.NATIVE_REPLAYS) if context else None
                if env:
                    env.queries, env.replays = context['native_queries'], context['native_replays']
                    env.events = copy.deepcopy(context['native_observations'])
                    if archived:
                        env.queries = archived.get('native_queries', env.queries)
                        env.replays = archived.get('native_replays', env.replays)
                try:
                    if not context:
                        result = {'success': False, 'error': 'Archived shared prefix unavailable'}
                    elif context['solved_in_shared_prefix']:
                        result = {'success': True, 'shared_prefix_success': True}
                    elif archived and archived['success']:
                        result = {'success': True, 'archived_corex_success': True}
                    elif archived and archived.get('logical_suffix_unknown_reserved_tokens'):
                        result = {'success': False, 'error': 'Archived unresolved request; fallback blocked'}
                    elif gate.stop:
                        result = {'success': False, 'error': 'Frozen batch budget or transport stop'}
                    elif archived:
                        result = fallback_from_archive(model, env, context, archived,
                            verified_continuation=arm in PLANNED_FALLBACK[1:],
                            planned_continuation=arm=='corex_planned_continuation')
                    elif development:
                        result = frozen_corex(model, env, context, knowledge, arm == 'corex_replay_memory')
                    elif arm == 'strong_fixed_search':
                        result = strong(model, env, context, row['case_id'])
                    else:
                        result = act(model, env, context, arm == 'reflexion_repair')
                except Exception as exc:
                    result = {'success': False, 'error': {'type': type(exc).__name__, 'message': str(exc)[:1000]}}
                result.update(total_logical_calls=spent_calls + model.calls,
                    total_known_plus_reserved_tokens=spent_tokens + model.used_tokens + model.unknown_reserved_tokens,
                    native_queries=env.queries if env else None, native_replays=env.replays if env else None)
                assert result['total_logical_calls'] <= original.CASE_CALLS
                assert result['total_known_plus_reserved_tokens'] <= original.CASE_TOKENS
                assert not env or (env.queries <= original.NATIVE_QUERIES and env.replays <= original.NATIVE_REPLAYS)
                save(folder / 'RESULT.json', result)
                item[arm] = {key: value for key, value in result.items() if key not in ('best', 'history', 'lessons', 'report')}
            results.append(item)
            save(out / 'PREDICTIONS_PARTIAL.json', results)
            save(out / 'STATUS.json', {'stage': 'running', 'completed': len(results), 'n': max(len(rows), len(prior))})
            print('REPAIR_COMPARISON', ordinal, {a: item[a]['success'] for a in protocol['arms']}, flush=True)
        results.sort(key=lambda row: row['ordinal'])
        save(out / 'PREDICTIONS.json', results)
        save(out / 'PREDICTIONS_FROZEN.json', {'sha256': sha(out / 'PREDICTIONS.json')})
        scores = {}
        lines = ['| 方法 | 修好 / 总数 | CoREx 独胜 | 对照独胜 | 平均逻辑调用 | 平均 token（含预留） |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
        target = ('corex_replay_memory' if development else 'corex_planned_continuation' if planned_continuation
                  else 'corex_verified_continuation' if verified_continuation
                  else 'corex_evidence_fallback' if fallback else 'v28_rsi')
        scores = summarize(results, protocol['arms'], target)
        for arm in protocol['arms']:
            score = scores[arm]
            n = score['n']
            lines.append(f"| {arm} | {score['success']}/{n} | {len(score['corex_only'])} | "
                f"{len(score['baseline_only'])} | {score['logical_calls']/n:.1f} | {score['logical_tokens']/n:.0f} |")
        report = {'scores': scores, 'batch_stop': gate.stop, 'scope': protocol['scope'],
            'budget_interrupted': {a: [r['ordinal'] for r in results if budget_interrupted(r[a])] for a in active_arms},
            'previous': protocol.get('previous')}
        if full:
            report['by_split'] = {split: summarize([r for r in results if r['split'] == split], protocol['arms'], target)
                for split in ('train', 'test')}
            report['frozen_by_family'] = {family: summarize(
                [r for r in results if r['split'] == 'test' and r['family'] == family], protocol['arms'], target)
                for family in sorted({r['family'] for r in results if r['split'] == 'test'})}
            report['shared_prefix_unavailable'] = [r['ordinal'] for r in results if not r['shared_prefix_available']]
            report['frozen_scores_comparable'] = not gate.stop and not any(
                i >= 90 for items in report['budget_interrupted'].values() for i in items)
            report['reused_branches'] = len(reused)
            lines.extend(['', '冻结测试（后 90 条）', '',
                '| 方法 | 修好 / 总数 | 新版 CoREx 独胜 | 对照独胜 |',
                '| --- | ---: | ---: | ---: |'])
            for arm, score in report['by_split']['test'].items():
                lines.append(f"| {arm} | {score['success']}/{score['n']} | "
                    f"{len(score['corex_only'])} | {len(score['baseline_only'])} |")
        save(out / 'RESULTS.json', report)
        (out / 'TABLE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        save(out / 'STATUS.json', {'stage': 'complete', 'completed': len(results), 'n': len(results)})
    except BaseException as exc:
        save(out / 'STATUS.json', {'stage': 'worker_failed', 'error': str(exc)})
        raise
    finally:
        save(session_path, dict(read(session_path), active_paid_run=None, no_active_paid_queue=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--stage', choices=('prepare', 'execute'), required=True)
    parser.add_argument('--start', type=int, default=90)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--tokens', type=int, default=6000000)
    parser.add_argument('--previous')
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--fallback', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--verified-continuation', action='store_true')
    parser.add_argument('--planned-continuation', action='store_true')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.run, args.start, args.count, args.tokens, args.previous, args.development, args.fallback, args.full,
                args.verified_continuation,args.planned_continuation)
    else:
        execute(args.run)
