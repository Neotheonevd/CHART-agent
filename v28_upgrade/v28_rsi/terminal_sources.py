"""Make omitted terminal source visible without editing the original checkpoint."""
import copy
import json


def add_terminal_sources(request, history, *, tail_chars=1800):
    payload = json.loads(request['messages'][1]['content'])
    added = []
    for card in payload['event_cards']:
        step = card['step']
        if type(step) is not int or not 0 <= step < len(history):
            continue
        source = history[step]['content']
        if len(source) != card['source_total_chars'] or len(source) <= tail_chars:
            continue
        windows = card['source_windows']
        if any(source[w['offset']:w['offset'] + len(w['content'])] != w['content'] for w in windows):
            raise ValueError('Existing comparison window differs from the registered original step')
        tail_start = len(source) - tail_chars
        if any(w['offset'] <= tail_start and w['offset'] + len(w['content']) == len(source) for w in windows):
            continue
        windows.append({'offset': tail_start, 'content': source[tail_start:], 'partial': True})
        added.append({'card_id': card['id'], 'step': step, 'offset': tail_start, 'chars': tail_chars})
    if not added:
        return request, added
    augmented = copy.deepcopy(request)
    augmented['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
    return augmented, added
