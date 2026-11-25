"""Compare proposed repairs by executing both from the same native snapshot."""

import copy


def replay_pair(make_environment, parent, child, observable, expected=None):
    """Return separate local-observation and terminal-outcome evidence.

    `observable` is one of the native public diagnostics. If supplied, `expected`
    must be chosen before observing the post-intervention result. Each plan gets
    one fresh replay under the same environment factory and tool limits.
    """
    environments = [make_environment(), make_environment()]
    starts = [env.execute() for env in environments]
    if (starts[0]['public_diagnostics'] != starts[1]['public_diagnostics']
            or starts[0]['success'] != starts[1]['success']):
        raise ValueError('Repair branches must share an identical initial state')
    if observable not in starts[0]['public_diagnostics']:
        raise ValueError('Repair probe requires an existing public diagnostic')
    before = starts[0]['public_diagnostics'][observable]
    results = {}
    for name, env, plan in zip(('parent','child'), environments, (parent, child), strict=True):
        used = env.stats['replays']
        try:
            outcome = env.execute(copy.deepcopy(plan))
        except (RuntimeError, ValueError, TypeError) as exc:
            results[name] = {'local_after': None, 'local_changed': False,
                             'local_matches_prediction': None, 'terminal_success': False,
                             'public_diagnostics': {}, 'public_tool_results': [],
                             'replays': env.stats['replays'] - used, 'error': type(exc).__name__}
            continue
        after = outcome['public_diagnostics'].get(observable)
        observed = isinstance(after, str) and not after.startswith('ERROR:') and not outcome['errors']
        results[name] = {'local_after': after if observed else None, 'local_changed': observed and after != before,
                         'local_matches_prediction': after == expected if observed and expected is not None else None,
                         'public_diagnostics': outcome['public_diagnostics'], 'public_tool_results': outcome['tool_results'],
                         'terminal_success': outcome['success'], 'replays': env.stats['replays'] - used,
                         'error': 'tool_error' if outcome['errors'] else None}
    return {'observable': observable, 'local_before': before, 'expected': expected,
            'initial_success': starts[0]['success'], 'branches': results,
            'terminal_delta': int(results['child']['terminal_success']) - int(results['parent']['terminal_success'])}
