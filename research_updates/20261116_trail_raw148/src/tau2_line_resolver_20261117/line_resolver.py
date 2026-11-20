"""Bounded identity acquisition from agent-visible native receipts only.

This is an engineered read-only policy, not a learned RSI skill. It neither
chooses a repair nor rewrites any model-selected state-changing arguments.
"""
import json
import re
from copy import deepcopy

MAX_LINES = 8
READ_TOOLS = {'get_customer_by_phone', 'get_details_by_id'}
PHONE = re.compile(r'(?<!\d)(?:\+1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)')


def phone(value):
    if not isinstance(value, str):
        return None
    digits = re.sub(r'\D', '', value)
    if len(digits) == 11 and digits.startswith('1'):
        digits = digits[1:]
    return digits if len(digits) == 10 else None


def native_dict(message):
    return message.model_dump(mode='json') if hasattr(message, 'model_dump') else deepcopy(message)


def pairs(messages):
    calls = {}
    result = []
    for index, value in enumerate(messages):
        m = native_dict(value)
        if m['role'] == 'assistant':
            for c in m.get('tool_calls') or []:
                if c['id'] in calls:
                    raise ValueError('Duplicate native call ID')
                calls[c['id']] = (index, c)
        if m['role'] != 'tool' or m.get('requestor', 'assistant') != 'assistant' or m.get('id') not in calls:
            continue
        request_index, call = calls[m['id']]
        try:
            data = json.loads(m.get('content') or '')
        except (TypeError, json.JSONDecodeError):
            data = None
        result.append(dict(index=index, request_index=request_index, call=call, data=data, error=bool(m.get('error'))))
    return result


def valid_lines(value):
    return (isinstance(value, list) and 0 < len(value) <= MAX_LINES
            and all(isinstance(x, str) and x.startswith('L') for x in value)
            and len(set(value)) == len(value))


def assess(messages):
    """Conservative trigger; a user mention is a report, not verified intent.

    Multiple distinct reported numbers defer to the native agent. Failed or
    malformed later receipts never resurrect an older apparent match.
    """
    reports = {}
    for i, value in enumerate(messages):
        m = native_dict(value)
        if m['role'] == 'user' and not m.get('tool_calls'):
            for hit in PHONE.finditer(m.get('content') or ''):
                reports.setdefault(phone(hit.group()), []).append(i)
    if len(reports) != 1:
        return dict(trigger=False, reason='missing_or_multiple_reported_numbers')
    number = next(iter(reports))
    receipts = pairs(messages)
    lookups = [p for p in receipts if p['call']['name'] == 'get_customer_by_phone']
    if not lookups:
        return dict(trigger=False, reason='no_observed_customer_lookup')
    lookup = lookups[-1]
    data = lookup['data']
    if (phone(lookup['call']['arguments'].get('phone_number')) != number
            or not any(i < lookup['request_index'] for i in reports[number])
            or lookup['error'] or not isinstance(data, dict)
            or not isinstance(data.get('customer_id'), str) or not valid_lines(data.get('line_ids'))):
        return dict(trigger=False, reason='latest_lookup_not_bound_or_invalid')
    latest = {}
    for p in receipts:
        if p['call']['name'] == 'get_details_by_id' and p['index'] > lookup['index']:
            latest[p['call']['arguments'].get('id')] = p
    known = {}
    for line in data['line_ids']:
        p = latest.get(line)
        d = p['data'] if p else None
        if p and not p['error'] and isinstance(d, dict) and d.get('line_id') == line and phone(d.get('phone_number')):
            known[line] = phone(d['phone_number'])
    matches = [line for line, num in known.items() if num == number]
    complete_unique = len(known) == len(data['line_ids']) and len(matches) == 1
    return dict(trigger=not complete_unique, reason='complete_unique_observed_binding' if complete_unique else 'unresolved_line_binding',
                phone=number, lookup_phone=lookup['call']['arguments']['phone_number'], customer_id=data['customer_id'],
                original_lines=data['line_ids'], observed_matches=matches, known_line_count=len(known),
                lookup_call_id=lookup['call']['id'], user_report_indices=reports[number])


class Resolver:
    """One fresh customer read, then at most eight listed line reads."""
    def __init__(self, initial):
        assert initial['trigger']
        self.initial = deepcopy(initial)
        self.phase = 'customer'
        self.queue = []
        self.reads = []
        self.lines = []
        self.observed = {}
        self.result = None

    def request(self):
        if self.phase == 'customer':
            return dict(name='get_customer_by_phone', arguments={'phone_number': self.initial['lookup_phone']})
        if self.phase == 'lines' and self.queue:
            return dict(name='get_details_by_id', arguments={'id': self.queue[0]})
        return None

    def finish(self, status):
        self.phase = 'done'
        matches = [line for line, value in self.observed.items() if value == self.initial['phone']]
        self.result = dict(status=status, customer_id=self.initial['customer_id'], user_reported_phone=self.initial['phone'],
                           fresh_candidate_line_ids=list(self.lines), matching_line_ids=matches,
                           target_line_id=matches[0] if status == 'resolved' else None,
                           checked_call_ids=[r['call_id'] for r in self.reads],
                           evidence_scope='Exact tool receipts; user intent remains reported and may be challenged. No repair, consent or service success inferred.')

    def consume(self, call_id, message):
        m = native_dict(message)
        if m['role'] != 'tool' or m.get('requestor', 'assistant') != 'assistant' or m.get('id') != call_id:
            raise ValueError('Resolver received an unmatched native receipt')
        request = self.request()
        assert request and request['name'] in READ_TOOLS
        try:
            data = json.loads(m.get('content') or '')
        except (TypeError, json.JSONDecodeError):
            data = None
        self.reads.append(dict(**request, call_id=call_id, error=bool(m.get('error'))))
        if self.phase == 'customer':
            if (m.get('error') or not isinstance(data, dict) or data.get('customer_id') != self.initial['customer_id']
                    or not valid_lines(data.get('line_ids'))):
                self.finish('invalid_or_changed_customer');return
            self.lines = list(data['line_ids']);self.queue = list(self.lines);self.phase = 'lines';return
        line = self.queue.pop(0)
        if (not m.get('error') and isinstance(data, dict) and data.get('line_id') == line and phone(data.get('phone_number'))):
            self.observed[line] = phone(data['phone_number'])
        if not self.queue:
            count = sum(num == self.initial['phone'] for num in self.observed.values())
            status = ('ambiguous' if count > 1 else 'incomplete' if len(self.observed) != len(self.lines)
                      else 'resolved' if count == 1 else 'no_match')
            self.finish(status)
