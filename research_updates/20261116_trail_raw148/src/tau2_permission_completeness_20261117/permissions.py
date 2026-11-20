"""Explicit per-permission receipts; an unobserved prerequisite is not clear."""
import re

REQUIRED = frozenset(('sms', 'storage'))
NAME = r'(?:sms|storage|phone)'
GROUP = rf'(?:both\s+)?{NAME}(?:\s*(?:,\s*(?:and\s+)?|and\s+|or\s+|&\s*){NAME})*'
OBJECT = rf'(?P<names>{GROUP})(?:\s+permissions?)?'
COPULA = r'\s*(?::|=|is|are|was|were|has been|have been)?\s*(?:currently\s+|now\s+)?'
STATE = r'not granted|not allowed|not enabled|not denied|not missing|not listed|not shown|not visible|denied|revoked|blocked|missing|unknown|unconfirmed|granted|allowed|enabled|present'
AFTER = re.compile(rf'\b{OBJECT}{COPULA}(?P<state>{STATE})\b', re.I)
BEFORE = re.compile(rf'\b(?P<state>granted|enabled|allowed|revoked|denied|missing|without|no)\s+(?:the\s+|both\s+)?{OBJECT}\b', re.I)
POSSESSION = re.compile(rf'\b(?:has|have)\s+(?:the\s+)?{OBJECT}\s+permissions?\b', re.I)
NO_HAVE = re.compile(rf"\b(?:does not have|doesn't have|do not have|don't have|lacks?)\s+(?:the\s+)?{OBJECT}\b", re.I)
UNOBSERVED = re.compile(rf"\b(?:do not see|don't see|cannot see|can't see|cannot check|can't check|not sure about|not sure whether|not sure if)\s+(?:the\s+)?{OBJECT}\b", re.I)
UNLISTED = re.compile(rf'\b{OBJECT}\s+(?:(?:is|was)\s+)?(?:not\s+(?:listed|shown|visible)|(?:is\s+)?unlisted)\b', re.I)
FUTURE = re.compile(r"\b(?:if|might|should|would|could|will|i'll|i can|plan to|going to|want to)\b", re.I)
NEGATED_ACTION = re.compile(r"\b(?:not|never|haven't|hasn't|didn't|don't|doesn't)\s*$", re.I)
CLEAR = frozenset(('granted', 'allowed', 'enabled', 'present'))
UNKNOWN = frozenset(('not denied', 'not missing', 'not listed', 'not shown', 'not visible', 'unknown', 'unconfirmed'))


def observations(text):
    """Only public reported observations; no labels, case IDs or private tool state.

    Deliberately conservative English recognizer. Every accepted observation
    records its exact normalized clause and quote; unsupported wording stays
    unknown and cannot establish a conjunction of required permissions.
    """
    text = text.replace('’', "'").replace('**', '').replace('"', '')
    events = []
    for clause_match in re.finditer(r'[^.!?;\n]+[.!?;\n]?', text):
        clause = clause_match.group()
        if clause.rstrip().endswith('?') or FUTURE.search(clause):
            continue
        # Contrast changes the scope of a report; never share one status across it.
        for part in re.split(r'\bbut\b|\bwhile\b', clause, flags=re.I):
            found = []
            for priority, pattern in enumerate((POSSESSION, BEFORE, AFTER, NO_HAVE, UNOBSERVED, UNLISTED)):
                for match in pattern.finditer(part):
                    if pattern is BEFORE and NEGATED_ACTION.search(part[:match.start()]):
                        continue
                    if pattern is POSSESSION and NEGATED_ACTION.search(part[:match.start()]):
                        continue
                    raw = match.groupdict().get('state', '').lower()
                    state = ('unknown' if pattern in (UNOBSERVED, UNLISTED) or raw in UNKNOWN else
                             'granted' if pattern is POSSESSION or raw in CLEAR else 'denied')
                    names = set(re.findall(r'\b(sms|storage)\b', match['names'], re.I))
                    for name in names:
                        found.append((match.start(), priority, name.lower(), state, match.group()))
            # Specific observation / uncertainty outranks a weaker possession phrase
            # describing the same name in the same clause; later clauses supersede.
            chosen = {}
            for start, priority, name, state, quote in sorted(found, key=lambda item: (item[1], item[0])):
                chosen[name] = dict(permission=name, state=state, quote=quote, clause=part.strip())
            if re.search(r'\bonly (?:has|have) (?:the )?phone permission', part, re.I):
                for name in REQUIRED:
                    chosen[name] = dict(permission=name, state='denied', quote=part.strip(), clause=part.strip())
            events.extend(chosen.values())
    return events


def update(states, text):
    events = observations(text)
    for event in events:
        states[event['permission']] = event['state']
    return events


def status(states):
    if not states:
        return None
    if any(states.get(name) == 'denied' for name in REQUIRED):
        return 'blocked'
    if all(states.get(name) == 'granted' for name in REQUIRED):
        return 'clear'
    return 'partial'


def permission_evidence(reports):
    states, latest = {}, -1
    for index, text in reports:
        if update(states, text):
            latest = index
    return (latest, status(states)) if states else None
