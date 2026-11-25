"""Combine partial repairs using exact, replay-verified local effects."""
from collections import Counter
from functools import lru_cache

from .core import digest


def _removed(supersequence, subsequence):
    """Return positions added to a known ordered subsequence."""
    pos = 0
    removed = []
    for i, action in enumerate(supersequence):
        if pos < len(subsequence) and subsequence[pos] == action:
            pos += 1
        else:
            removed.append(i)
    return removed if pos == len(subsequence) else None


def _ordered_merge(left, right, prefer_left):
    """A shortest merge that preserves both action orders."""
    @lru_cache(None)
    def remaining(i, j):
        if i == len(left):
            return len(right) - j
        if j == len(right):
            return len(left) - i
        if left[i] == right[j]:
            return 1 + remaining(i + 1, j + 1)
        return 1 + min(remaining(i + 1, j), remaining(i, j + 1))

    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            merged.append(left[i])
            i += 1
            j += 1
            continue
        after_left, after_right = remaining(i + 1, j), remaining(i, j + 1)
        if after_left < after_right or (after_left == after_right and prefer_left):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    return merged + left[i:] + right[j:]


def verified_fragment_tests(trials, max_actions, limit, *, max_trials=48):
    """Propose ordered combinations of partial plans with an observed gain."""
    known = set()
    evidence = {}
    for trial in trials:
        actions = (trial.get('proposal') or {}).get('changes')
        if not isinstance(actions, list):
            continue
        key = digest(actions)
        known.add(key)
        outcome = trial.get('outcome', {})
        if (outcome.get('errors') == [] and outcome.get('interventions_executed') == actions
                and type(outcome.get('absolute_error')) is int and not outcome.get('success')):
            evidence[key] = (actions, outcome['absolute_error'])
    plans = list(evidence.values())[-max_trials:]
    witnesses = []
    for better, lower in plans:
        if not better:
            continue
        for earlier, higher in plans:
            if lower >= higher or not 1 <= len(better) - len(earlier) <= 2:
                continue
            added = _removed(better, earlier)
            if added is not None:
                witnesses.append({'base': digest(earlier), 'improved': digest(better),
                                  'goal_deficit_before': higher, 'goal_deficit_after': lower,
                                  'added_positions': added, 'plan': better})
    witnesses.sort(key=lambda x: (x['goal_deficit_after'], len(x['added_positions']), len(x['plan'])))
    anchors = sorted((p for p in plans if p[0]), key=lambda p: (p[1], len(p[0])))
    tests = []
    for witness in witnesses:
        basis = witness['plan']
        for anchor, anchor_error in anchors:
            if anchor_error > witness['goal_deficit_after'] or basis == anchor:
                continue
            left = Counter(digest(a) for a in anchor)
            right = Counter(digest(a) for a in basis)
            for preferred in (True, False):
                changes = _ordered_merge(anchor, basis, preferred)
                key = digest(changes)
                if key in known or len(changes) > max_actions:
                    continue
                # A merge must not add more toggles or repeated commercial
                # actions than were executed in either input sequence.
                if Counter(digest(a) for a in changes) - (left | right):
                    continue
                known.add(key)
                tests.append({'changes': changes, 'anchor': digest(anchor),
                              'witness': {k: v for k, v in witness.items() if k != 'plan'}})
                if len(tests) >= limit:
                    return tests, witnesses
    return tests, witnesses
