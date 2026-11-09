"""Verify prospective repair scores and the origin of each winning replay."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from run_attribution import HERE, save
from v28_rsi.core import digest
from v28_rsi.program_runtime import ImprovementProgram


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def ordered_effects(predictions):
    """Compare only the same task snapshot and multiset of executed actions."""
    groups = defaultdict(dict)
    for prediction in predictions:
        for trial in prediction['trials']:
            plan = (trial.get('proposal') or {}).get('changes')
            outcome = trial.get('outcome', {})
            if not plan or plan != outcome.get('interventions_executed') or outcome.get('errors') != []:
                continue
            key = tuple(sorted(digest(action) for action in plan))
            groups[key][digest(plan)] = (outcome['success'], outcome['absolute_error'])
    comparable = [group for group in groups.values() if len(group) > 1]
    conflicts = [group for group in comparable if len(set(group.values())) > 1]
    return {'ordered_plan_multisets_compared': len(comparable), 'goal_outcome_changed_groups': len(conflicts),
            'examples': conflicts[:3]}


def audit():
    root = HERE / 'studies/role_sealed_repair_24'
    protocol = read(root / 'protocol.json')
    preflight = read(root.with_name(root.name + '_preflight') / 'protocol.json')
    if protocol['code'] != preflight['code'] or protocol['args']['shared_oracle']:
        raise ValueError('Sealed run did not use the frozen independent-arm protocol')
    frozen = read(root / 'PREDICTIONS_FROZEN.json')
    cohort = {r['case_id']: r['evaluation_stratum'] for r in read(root / 'cohort.json')['rows']}
    scores = read(root / 'scores.json')
    if len(cohort) != 8 or len(frozen) != 32 or len(scores) != 32:
        raise ValueError('Sealed replication lost a case or arm')
    rows = []
    per_case = defaultdict(list)
    successes = defaultdict(dict)
    for score in scores:
        case, arm = score['case_id'], score['arm']
        path = root / 'repair' / case / (arm + '.json')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != frozen[str(path.relative_to(root))]:
            raise ValueError(f'Frozen repair changed: {case}/{arm}')
        data = json.loads(raw)
        per_case[case].append(data)
        records = data['records']
        success = bool(data['best']['outcome']['success'])
        if success != score['score']['success']:
            raise ValueError(f'Score receipt mismatch: {case}/{arm}')
        if data.get('cross_arm_response_reuses'):
            raise ValueError('Sealed control consumed another arm response')
        seed = next((r['program_hash'] for r in records if r['stage']=='program_execution'
                     and r.get('function')=='improve'), None)
        wins = [r for r in records if r['stage']=='actual_evaluation' and r['receipt']['outcome'].get('success')]
        if success and not wins:
            raise ValueError('Expected a real terminal receipt in this fresh cohort')
        winner = wins[0] if wins else None
        origin = 'unsolved'
        if winner:
            proposal_hash = digest(winner['receipt']['proposal']['changes'])
            planned = {p['proposal_hash'] for r in records if r['stage']=='public_action_frontier'
                       for p in r['hypotheses']}
            winner_hash = winner['program_hash']
            if proposal_hash in planned:
                origin = 'documented_action_frontier'
            elif winner_hash == seed:
                origin = 'seed_task_method'
            else:
                programs = {key: ImprovementProgram(data['programs'][key]) for key in (seed, winner_hash)}
                if any(key!=program.hash for key,program in programs.items()):
                    raise ValueError('Frozen program source hash mismatch')
                changed = programs[seed].function_hash('improve') != programs[winner_hash].function_hash('improve')
                same_meta = programs[seed].function_hash('revise') == programs[winner_hash].function_hash('revise')
                if changed and same_meta and any(r['search_parent_hash']==winner_hash for r in data['neutral_explorations']):
                    origin = 'neutral_task_only_variant'
                else:
                    origin = 'other_executed_program'
        successes[case][arm] = success
        rows.append({'case_id': case, 'stratum': cohort[case], 'arm': arm, 'success': success,
                     'first_success_origin': origin, 'first_success_mode': winner['mode'] if winner else None,
                     'first_success_program': winner['program_hash'] if winner else None,
                     'logical_calls': score['logical_stage_calls'], 'replays': data['replays'],
                     'adopted': score['adopted'], 'verified_meta_gain': score['meta_gains']})
    comparisons = {}
    for a, b in [('strong_fixed','frontier_off'),('fixed_meta','strong_fixed'),
                 ('recursive','strong_fixed'),('recursive','fixed_meta')]:
        pairs = Counter((x[a],x[b]) for x in successes.values())
        comparisons[f'{a}_versus_{b}'] = {'a_only': pairs[True,False], 'b_only': pairs[False,True],
                                        'both': pairs[True,True], 'neither': pairs[False,False]}
    stats = {}
    for arm in protocol['arms']:
        selected = [r for r in rows if r['arm']==arm]
        stats[arm] = {'n': len(selected), 'success': sum(r['success'] for r in selected),
                      'logical_calls': sum(r['logical_calls'] for r in selected),
                      'replays': sum(r['replays'] for r in selected),
                      'origin_counts': dict(Counter(r['first_success_origin'] for r in selected)),
                      'by_stratum': {s: sum(r['success'] for r in selected if r['stratum']==s) for s in set(cohort.values())}}
    result = {'run': root.name, 'arms': stats, 'paired_case_discordances': comparisons, 'rows': rows,
              'same_actions_different_order': {case: ordered_effects(items) for case,items in per_case.items()},
              'scope': 'Frozen prospective exact-instance replication with independent arm draws. Neutral variant provenance does not establish causal code gains. Receipts are not the full interactive tau2 benchmark.'}
    save(HERE / 'SEALED_REPAIR_AUDIT.json', result)
    return result


if __name__ == '__main__':
    result = audit()
    print(json.dumps({'arms': result['arms'], 'pairs': result['paired_case_discordances'],
                      'order_changed_goal_outcome': sum(x['goal_outcome_changed_groups']
                                                         for x in result['same_actions_different_order'].values())}))
