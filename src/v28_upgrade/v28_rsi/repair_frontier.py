"""Propose bounded experiments using unused public tool affordances."""
from .core import digest


def _tokens(name):
    return set(name.casefold().split('_')) - {'get', 'set', 'check', 'toggle', 'enable', 'disable'}


def _valid_trial(trial):
    outcome = trial.get('outcome', {})
    changes = (trial.get('proposal') or {}).get('changes')
    if not changes or outcome.get('errors') != [] or outcome.get('success'):
        return False
    return outcome.get('interventions_executed') == changes and isinstance(outcome.get('absolute_error'), int)


def _matches(value, schema):
    kinds = {'string': str, 'integer': int, 'number': (int, float), 'boolean': bool}
    kind = kinds.get(schema.get('type'))
    return bool(kind and isinstance(value, kind) and (kind is bool or type(value) is not bool)
                and ('enum' not in schema or value in schema['enum']))


def _grounded_actions(tool, donors):
    parameters = tool.get('parameters', {})
    if parameters.get('type') != 'object':
        return
    required = parameters.get('required', [])
    properties = parameters.get('properties', {})
    if not required:
        yield {'requestor': tool['requestor'], 'name': tool['name'], 'arguments': {}}
        return
    for donor in donors:
        args = donor['arguments']
        if donor['requestor'] != tool['requestor'] or not all(
                k in args and _matches(args[k], properties.get(k, {})) for k in required):
            continue
        yield {'requestor': tool['requestor'], 'name': tool['name'],
               'arguments': {k: args[k] for k in required}}


def frontier_tests(incumbent, trials, spec, limit):
    """Insert a previously unused documented action into a tested partial plan.

    Every result is only a hypothesis. Match tool-name concepts already in the
    experiment; a similar action can set the state that a prior toggle missed.
    """
    if not 0 < limit <= 64:
        raise ValueError('Bounded frontier proposal count required')
    max_actions = spec['max_changes']
    evaluated = set()
    executed = {}
    eligible = {}
    for receipt in [incumbent, *trials]:
        outcome = receipt.get('outcome', {})
        actions = (receipt.get('proposal') or {}).get('changes')
        if actions:
            evaluated.add(digest(actions))
        executed.update((digest(action), action) for action in outcome.get('interventions_executed', []))
        if _valid_trial(receipt) and len(actions) < max_actions:
            eligible[digest(actions)] = (outcome['absolute_error'], actions)
    if not eligible:
        return []
    best_loss = min(loss for loss, _ in eligible.values())
    anchors = [plan for loss, plan in eligible.values() if loss == best_loss]
    # Keep the protected incumbent where possible and preserve diverse longer
    # partial plans that the global scalar score cannot distinguish.
    anchors.sort(key=len, reverse=True)
    anchors = anchors[:6]
    incumbent_actions = (incumbent.get('proposal') or {}).get('changes')
    if _valid_trial(incumbent) and len(incumbent_actions) < max_actions and incumbent_actions not in anchors:
        anchors[-1] = incumbent_actions

    pool = {}
    concepts = [_tokens(action['name']) for anchor in anchors for action in anchor]
    for tool in spec['tools']:
        for action in _grounded_actions(tool, executed.values()):
            key = digest(action)
            if key not in executed:
                pool[key] = action
    def rank(action):
        words = _tokens(action['name'])
        similarity = max((len(words & c) / len(words | c) for c in concepts if words | c), default=0)
        return -similarity, action['requestor'], action['name'], digest(action)

    groups = []
    for action in sorted(pool.values(), key=rank):
        group = []
        for anchor in anchors:
            related = [i + 1 for i, old in enumerate(anchor) if _tokens(old['name']) & _tokens(action['name'])]
            for position in dict.fromkeys([len(anchor), len(anchor) - 1, *related]):
                changes = anchor[:position] + [action] + anchor[position:]
                key = digest(changes)
                if key in evaluated:
                    continue
                evaluated.add(key)
                group.append({'changes': changes, 'new_tool': action['name'], 'position': position})
        if group:
            groups.append((rank(action)[0], group))
    results = []
    for priority in dict.fromkeys(priority for priority, _ in groups):
        similar = [g for p, g in groups if p == priority]
        for i in range(max(map(len, similar))):
            for group in similar:
                if i < len(group):
                    results.append(group[i])
                    if len(results) == limit:
                        return results
    return results
