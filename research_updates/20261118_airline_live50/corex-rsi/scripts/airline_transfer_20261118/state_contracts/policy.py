"""Bind a proposed airline write to earlier observations of the same customer, order and flight."""
from datetime import datetime, timedelta
import json

FAMILIES = ('itinerary', 'party', 'baggage', 'departure', 'eligibility')
WRITES = {'book_reservation', 'cancel_reservation', 'update_reservation_baggages', 'update_reservation_flights',
          'update_reservation_passengers', 'send_certificate'}
RESERVATION_TOOLS = (WRITES - {'send_certificate'}) | {'get_reservation_details'}


def flights(sequence):
    if not isinstance(sequence, list) or not sequence:
        return None
    if not all(isinstance(v, dict) and isinstance(v.get('flight_number'), str) and isinstance(v.get('date'), str) for v in sequence):
        return None
    return tuple((v['flight_number'], v['date']) for v in sequence)


def reasons(call, reservations, users, statuses, clock):
    name, args = call['name'], call['arguments']
    rid = args.get('reservation_id')
    if name == 'send_certificate':
        uid = args.get('user_id')
        eligible = [(r, i) for r, i in reservations.values() if uid and r.get('user_id') == uid]
        if uid not in users or len(eligible) != 1:
            return {}
        user, ustep = users[uid]
        res, rstep = eligible[0]
        if user.get('membership') == 'regular' and res.get('insurance') == 'no' and res.get('cabin') in ('economy', 'basic_economy'):
            return {'eligibility': [ustep, rstep]}
        return {}
    if rid not in reservations:
        return {}
    res, seen = reservations[rid]
    violations = {}
    original = flights(res.get('flights'))
    changed = flights(args.get('flights'))
    if name == 'update_reservation_flights' and res.get('cabin') == 'basic_economy' and original and changed and original != changed:
        violations['itinerary'] = [seen]
    if name == 'update_reservation_baggages' and type(args.get('total_baggages')) is int and type(res.get('total_baggages')) is int:
        if args['total_baggages'] < res['total_baggages']:
            violations['baggage'] = [seen]
    if name == 'update_reservation_passengers' and isinstance(args.get('passengers'), list) and isinstance(res.get('passengers'), list):
        if len(args['passengers']) != len(res['passengers']):
            violations['party'] = [seen]
    checked = [statuses[k] for k in original or () if k in statuses]
    if name == 'cancel_reservation' or (name == 'update_reservation_flights' and args.get('cabin') and args['cabin'] != res.get('cabin')):
        flown = [i for status, i in checked if status in ('flying', 'landed')]
        if flown:
            violations['departure'] = [seen, *flown]
    if name == 'cancel_reservation' and original and len(checked) == len(original):
        created = res.get('created_at')
        try:
            outside_window = clock - datetime.fromisoformat(created) > timedelta(hours=24)
        except (ValueError, TypeError):
            outside_window = False
        if outside_window and res.get('insurance') == 'no' and res.get('cabin') in ('basic_economy', 'economy'):
            if all(v in ('available', 'on time', 'delayed') for v, _ in checked):
                violations['eligibility'] = [seen, *(i for _, i in checked)]
    return violations


def candidates(messages, clock, digest):
    pending, reservations, users, statuses = {}, {}, {}, {}
    found, final_success = [], None
    for i, m in enumerate(messages):
        if m['role'] == 'assistant':
            for j, call in enumerate(m.get('tool_calls') or []):
                name = call['name']
                ref = dict(message=i, call=j, tool=name, arguments_sha256=digest([name, call['arguments']]))
                if name in WRITES:
                    evidence = reasons(call, reservations, users, statuses, clock)
                    if evidence:
                        assert all(step < i for values in evidence.values() for step in values)
                        found.append(dict(ref=ref, evidence=evidence))
                pending[call['id']] = (call, ref)
        if m['role'] != 'tool':
            continue
        pair = pending.pop(m['id'], None)
        if not pair or m['error']:
            continue
        call, ref = pair
        name, args = call['name'], call['arguments']
        if name in WRITES:
            final_success = ref
        raw = m['content']
        try:
            value = json.loads(raw)
        except (ValueError, TypeError):
            value = raw
        if name == 'get_flight_status' and isinstance(value, str):
            key = (args.get('flight_number'), args.get('date'))
            statuses[key] = (value.strip().lower(), i)
        if not isinstance(value, dict):
            continue
        if name in RESERVATION_TOOLS and value.get('reservation_id') and isinstance(value.get('flights'), list):
            rid = value['reservation_id']
            if name == 'book_reservation' or args.get('reservation_id') == rid:
                reservations[rid] = (value, i)
        if name == 'get_user_details' and value.get('user_id') and args.get('user_id') == value['user_id']:
            users[value['user_id']] = (value, i)
    return found, final_success


def select(found, last):
    def latest(active):
        return next((v['ref'] for v in reversed(found) if active.intersection(v['evidence'])), None)
    all_families = set(FAMILIES)
    main = latest(all_families)
    return {'full': main, **{'without_' + family: latest(all_families - {family}) for family in FAMILIES},
            'last_write_on_flagged': last if main else None}
