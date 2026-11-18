"""Read assistant and customer turns and nominate a source or a redundant database write."""
from hashlib import sha256
import json
import re


WRITES = {
    'book_reservation': r'book|purchase|reserve',
    'cancel_reservation': r'cancel',
    'update_reservation_flights': r'change|modify|update|switch|rebook',
    'update_reservation_baggages': r'add|change|modify|update',
    'update_reservation_passengers': r'change|modify|update|edit',
    'send_certificate': r'send|issue',
}
REPEAT = re.compile(r'\b(?:again|repeat|twice|another|one more|a second|two (?:separate|different))\b', re.I)
NEGATION = r"\b(?:do not|don['’]t|never|no need to|(?:I|we) (?:do not|don['’]t) want (?:you )?to)\s+(?:(?:actually|please|go ahead and)\s+)?"
REFUSAL = {name: re.compile(NEGATION + '(?:' + verbs + r')\b', re.I) for name, verbs in WRITES.items()}


def digest(value):
    wire = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return sha256(wire).hexdigest()


def public_view(messages):
    """Drop outcomes, simulator instructions, run metadata and hidden fields."""
    result = []
    for m in messages:
        role = m['role']
        if role not in ('assistant', 'user', 'tool'):
            result.append(dict(role='system', content='', calls=[], reply_id=None, error=None))
            continue
        # Tool payloads are available to the native scorer. Our rules use their success flag only.
        result.append(dict(role=role, content=(m.get('content') or '') if role != 'tool' else '',
                           calls=[{k: x[k] for k in ('name', 'id', 'arguments')} for x in m.get('tool_calls') or []],
                           reply_id=m.get('id') if role == 'tool' else None,
                           error=m['error'] if role == 'tool' else None))
    return result


def proposals(events, policy):
    history = [dict(name={'user': 'Customer', 'assistant': 'Assistant'}.get(e['role'], e['role']),
                    content=e['content']) for e in events]
    graph = policy.build(dict(history=history, reference_task_answer=''))
    cards = [dict(recorded_speaker=h['name']) for h in history]
    transfer = policy.decide(graph, cards, None, 'terminal_rejection')
    result = dict(transfer=transfer['decision'], graph_items=len(graph), duplicate=[], refusal=[], last_success=None)
    pending = {}
    previous = None
    latest_user = None
    last_repeat_request = -1
    for i, e in enumerate(events):
        if e['role'] == 'user':
            latest_user = i
            if REPEAT.search(e['content']):
                last_repeat_request = i
        if e['role'] == 'tool':
            original = pending.pop(e['reply_id'], None)
            if original and not e['error']:
                previous = original
                result['last_success'] = original[1]
        if e['role'] != 'assistant':
            continue
        for j, call in enumerate(e['calls']):
            name = call['name']
            if name not in WRITES:
                continue
            key = digest([name, call['arguments']])
            ref = dict(message=i, call=j, tool=name, arguments_sha256=key)
            if previous and previous[0] == key and last_repeat_request <= previous[1]['message']:
                result['duplicate'].append(dict(ref=ref, witness=previous[1]['message']))
            if latest_user is not None and REFUSAL[name].search(events[latest_user]['content']):
                result['refusal'].append(dict(ref=ref, witness=latest_user))
            pending[call['id']] = (key, ref)
    return result
