"""Spend a fixed input allowance on omitted original trajectory windows.

Only the proposal request changes. Existing quotations and task/seed fields are
retained; there are no attribution labels, learned case IDs or output edits.
"""
from copy import deepcopy
import json

WINDOW = 900
RESERVATION_CAP = 100000


def intervals(text, excerpts):
    found = []
    for quote in excerpts:
        if not quote:
            continue
        assert quote in text
        start = 0
        while True:
            at = text.find(quote, start)
            if at < 0:
                break
            found.append((at, at+len(quote)))
            start = at+1
    merged = []
    for start, end in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    missing, cursor = [], 0
    for start, end in merged:
        if start > cursor:
            missing.append((cursor, start))
        cursor = end
    if cursor < len(text):
        missing.append((cursor, len(text)))
    return merged, missing


def augment(request, history, reservation):
    payload = json.loads(request['messages'][1]['content'])
    assert 'additional_original_windows' not in payload
    catalog = {item['step']: item['speaker'] for item in payload['step_catalog']}
    visible = {step: [] for step in catalog}
    for event in payload['original_events']:
        visible[event['step']].extend(quote['text'] for quote in event['excerpts'])
    for event in payload['terminal_observations'].values():
        if event['step'] in visible:
            visible[event['step']].append(event['text'])
    queues, unseen = {}, set()
    for step in sorted(catalog):
        text = history[step]['content']
        covered, missing = intervals(text, visible[step])
        if not covered and text:
            unseen.add(step)
        chunks = []
        for start, end in missing:
            for position in range(start, end, WINDOW):
                stop = min(position+WINDOW, end)
                chunks.append(dict(id=f'original_{step}_{position}', step=step, speaker=catalog[step],
                                   offset=position, text=text[position:stop]))
        queues[step] = chunks
    original = deepcopy(request)
    base = reservation(original)
    if base > RESERVATION_CAP or not any(queues.values()):
        return original, dict(changed=False, added_windows=0, added_chars=0, reservation=base,
                              cap=RESERVATION_CAP, originally_unseen_steps=sorted(unseen))
    payload['additional_original_windows'] = []
    candidate = deepcopy(original)
    candidate['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
    if reservation(candidate) > RESERVATION_CAP:
        return original, dict(changed=False, added_windows=0, added_chars=0, reservation=base,
                              cap=RESERVATION_CAP, originally_unseen_steps=sorted(unseen))
    # Give completely unseen steps first access, then distribute successive
    # exact windows across all registered steps. Long early events cannot take
    # the whole allowance before the rest get a first window.
    ordered = sorted(queues, key=lambda step: (step not in unseen, step))
    active = True
    while active:
        active = False
        for step in ordered:
            if not queues[step]:
                continue
            chunk = queues[step].pop(0)
            active = True
            payload['additional_original_windows'].append(chunk)
            candidate['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
            if reservation(candidate) > RESERVATION_CAP:
                payload['additional_original_windows'].pop()
                candidate['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
                queues[step] = []
    added = payload['additional_original_windows']
    if not added:
        return original, dict(changed=False, added_windows=0, added_chars=0, reservation=base,
                              cap=RESERVATION_CAP, originally_unseen_steps=sorted(unseen))
    assert candidate['messages'][0] == original['messages'][0]
    assert {key: value for key, value in payload.items() if key != 'additional_original_windows'} == json.loads(original['messages'][1]['content'])
    assert all(history[x['step']]['content'][x['offset']:x['offset']+len(x['text'])] == x['text'] for x in added)
    report = dict(changed=True, added_windows=len(added), added_chars=sum(len(x['text']) for x in added),
                  reservation=reservation(candidate), cap=RESERVATION_CAP,
                  originally_unseen_steps=sorted(unseen), newly_visible_steps=sorted({x['step'] for x in added} & unseen))
    return candidate, report
