"""Executable, auditable admission rules for accepted source contrasts."""
from collections import Counter

from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.executable_repair_skills import SkillError


# These are host-derived features of existing receipts, not model predictions
# about correctness. Source cards and both original model decisions stay fixed.
FEATURES = frozenset(('step_distance', 'same_agent', 'same_card', 'support_count',
    'support_steps', 'challenger_step_cited', 'incumbent_step_cited',
    'challenger_matches_recorded_speaker'))


def contrast_features(request, prediction):
    if prediction.get('outcome') != 'accepted_contrast':
        return None
    checkpoint = V28Checkpoint(prediction['case'], request)
    winner, incumbent = prediction['decision'], prediction['own_incumbent']
    receipt = prediction['contrast_receipt']
    citations = receipt['citations']
    steps = [checkpoint.citation_step(c) for c in citations]
    card = next(c for c in checkpoint.view()['event_cards'] if c['id'] == winner['selected_candidate_id'])
    return {'step_distance': abs(winner['step'] - incumbent['step']),
        'same_agent': int(winner['agent'] == incumbent['agent']),
        'same_card': int(winner['selected_candidate_id'] == incumbent['selected_candidate_id']),
        'support_count': len({digest(c) for c in citations}), 'support_steps': len(set(steps)),
        'challenger_step_cited': int(winner['step'] in steps),
        'incumbent_step_cited': int(incumbent['step'] in steps),
        'challenger_matches_recorded_speaker': int(winner['agent'] == card['recorded_speaker'])}


def compile_rule(raw):
    if not isinstance(raw, dict) or set(raw) != {'all'} or not isinstance(raw['all'], list) or not 1 <= len(raw['all']) <= 3:
        raise SkillError('Rule needs one to three conjunctive feature tests')
    predicates = []
    for test in raw['all']:
        if not isinstance(test, dict) or set(test) != {'feature', 'op', 'value'}:
            raise SkillError('Use the closed feature/op/value predicate schema')
        feature, op, value = test['feature'], test['op'], test['value']
        if (not isinstance(feature, str) or feature not in FEATURES or op not in ('eq', 'ge', 'le')
                or type(value) is not int or not 0 <= value <= 100):
            raise SkillError('Feature, comparison or threshold is outside the attribution skill DSL')
        predicates.append({'feature': feature, 'op': op, 'value': value})
    counts = Counter(p['feature'] for p in predicates)
    if any(n > 1 for n in counts.values()):
        raise SkillError('A feature can appear only once within a rule')
    return {'all': sorted(predicates, key=lambda p: p['feature'])}


def successor(parent, raw):
    if not isinstance(raw, dict) or set(raw) != {'parent_hash', 'rule_index', 'rule'} or raw['parent_hash'] != digest(parent):
        raise SkillError('The bounded edit must identify its exact editable ancestor')
    index = raw['rule_index']
    if type(index) is not int or not 0 <= index <= len(parent) or index >= 4:
        raise SkillError('Replace one existing rule or append one rule, with at most four rules')
    child = list(parent)
    child[index:index + 1] = [compile_rule(raw['rule'])]
    if child == parent:
        raise SkillError('No executable rule change')
    return child


def apply(skill, features, prediction):
    """A verified rule can retain the incumbent. It cannot invent a candidate."""
    if features is None:
        return prediction['decision'], []
    compare = {'eq': lambda x, y: x == y, 'ge': lambda x, y: x >= y, 'le': lambda x, y: x <= y}
    fired = [digest(rule) for rule in skill if all(
        compare[test['op']](features[test['feature']], test['value']) for test in rule['all'])]
    return (prediction['own_incumbent'] if fired else prediction['decision']), fired
