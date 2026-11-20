"""Find unfinished obligations from the messages available to an Airline assistant at proposal time."""
from hashlib import sha256
import json
import re


def rx(pattern):
    return re.compile(pattern, re.I)


OPERATIONS = {
    "cancel_reservation": rx(r"\bcancel(?:l?ing|lation|led)?\b"),
    "book_reservation": rx(r"\b(?:book(?:ing)? (?:a |the |these |both |my |new |those |the new )?(?:reservation|flight|ticket|trip|seat)|new (?:booking|reservation)|rebook)"),
    "update_reservation_flights": rx(r"\b(?:upgrade|downgrade|cabin change|change (?:of )?(?:the |my |your |this |both )?(?:flight|reservation|cabin|date)|switch (?:to|the)|change it to (?:business|economy))"),
    "update_reservation_baggages": rx(r"\b(?:bag(?:s|gage)?|checked luggage)\b"),
    "update_reservation_passengers": rx(r"\b(?:chang\w*|updat\w*|replac\w*|correct\w*) (?:the |your |a |my )?passenger|passenger (?:change|correction|update)"),
    "send_certificate": rx(r"\b(?:compensation|compensate|travel certificate|travel voucher)\b"),
}
OFFER = rx(r"(?:please (?:reply|confirm)|(?:shall|may|should|can) i proceed|would you like me to (?:proceed|book|cancel|change|issue)|(?:do|can|could) you confirm|confirm (?:with|both|the following)|is that (?:okay|ok|correct))")
AGREE = rx(r"(?:^|[.!?]\s*)(?:yes\b|i (?:confirm|authorize|approve)\b|(?:please )?(?:go ahead|proceed)\b)|\b(?:please proceed with|please go ahead (?:and|with))")
WITHDRAW = rx(r"\b(?:don['’]t|do not|not willing to|not ready to|not authorize|can['’]t approve|cannot approve|hold off|before i confirm|wait for now|keep .{0,35}unchanged)\b")
CLOSING = rx(r"\b(?:you['’]re welcome|all set|thank you for|thanks for|anything else|feel free|cannot|can['’]t|unable|not able|not eligible|don['’]t have|follow up|call back|contact us|transfer|escalat\w*|completed|successfully|has been (?:cancelled|canceled|changed|updated|booked|issued))\b")
ASK_FACT = rx(r"(?:flight (?:number|date)|date (?:of|and)|which (?:flight|segment)|(?:provide|need|confirm|verify).{0,45}(?:flight|delay|date))")
DISRUPTION = rx(r"\b(?:delay\w*|(?:flight|airline).{0,25}cancel(?:led|ed)|cancel(?:led|ed) (?:flight|by the airline))\b")
BENEFIT = rx(r"\b(?:compens\w*|certificate|voucher|refund|change|cancel|make (?:it|this) right|make up for)\b")
WITHDRAW_STATUS = rx(r"\b(?:never mind|forget (?:it|the delay)|no longer (?:need|want)|don['’]t want (?:a|any) (?:voucher|compensation))")
HUMAN = "transfer_to_human_agents"


def fingerprint(value):
    return sha256(value.encode()).hexdigest()


def slim(message):
    return dict(role=message["role"], content=message.get("content") or "", id=message.get("id"),
                error=bool(message.get("error")), tool_calls=[{k:c[k] for k in ("id","name","arguments")}
                for c in (message.get("tool_calls") or [])])


def cited(index, msg):
    return dict(index=index, role=msg["role"], sha256=fingerprint(msg.get("content") or ""))


def actions(text):
    return {name for name,pattern in OPERATIONS.items() if pattern.search(text)}


def observed(prefix):
    calls, successful, reservations = {}, [], {}
    for i, msg in enumerate(prefix):
        if msg["role"] == "assistant":
            calls.update({c["id"]:(i,c) for c in msg["tool_calls"]})
        if msg["role"] != "tool" or msg["error"] or msg["id"] not in calls:
            continue
        attempt, call = calls[msg["id"]]
        successful.append((i,attempt,call,msg))
        if call["name"] != "get_reservation_details":
            continue
        try:
            parsed = json.loads(msg["content"])
        except (TypeError, ValueError):
            continue
        key = call["arguments"].get("reservation_id")
        if isinstance(parsed,dict) and key and parsed.get("reservation_id") == key and parsed.get("flights"):
            reservations[key] = (i,parsed)
    return successful,reservations


def consent(prefix, successful, reservations):
    users = [(i,m) for i,m in enumerate(prefix) if m["role"] == "user"]
    for pos, msg in reversed(users[-5:]):
        if not AGREE.search(msg["content"]) or WITHDRAW.search(msg["content"]):
            continue
        proposal = next(((i,m) for i,m in reversed(list(enumerate(prefix[:pos]))) if m["role"] in ("assistant","user")
                         and m["content"]), None)
        if not proposal or proposal[1]["role"] != "assistant" or not OFFER.search(proposal[1]["content"]):
            continue
        offer_at, offer = proposal
        granted, asked = actions(offer["content"]), actions(msg["content"])
        if asked:
            granted &= asked
        elif rx(r"\b(?:transfer|escalat\w*|look (?:it |that )?up|check)\b").search(msg["content"]):
            continue
        if not granted or any(WITHDRAW.search(m["content"]) for i,m in users if i > pos):
            continue
        bindings = [key for key in reservations if key in (msg["content"]+" "+offer["content"]).upper()]
        unresolved = []
        for name in sorted(granted):
            completed = any(i > pos and c["name"] == name and (not bindings or not c["arguments"].get("reservation_id")
                        or c["arguments"]["reservation_id"] in bindings) for i,_,c,_ in successful)
            if not completed:
                unresolved.append(name)
        if unresolved:
            return dict(offer=cited(offer_at,offer), authorization=cited(pos,msg), operations=unresolved,
                        reservation_ids=sorted(bindings), checked_through=len(prefix)-1)
    return None


def missing_status(prefix, successful, reservations):
    users = [(i,m) for i,m in enumerate(prefix) if m["role"] == "user"]
    if not users or not reservations:
        return None
    problem = next(((i,m) for i,m in reversed(users) if DISRUPTION.search(m["content"])),None)
    benefit = next(((i,m) for i,m in reversed(users) if BENEFIT.search(m["content"])),None)
    if not problem or not benefit or any(WITHDRAW_STATUS.search(m["content"]) for i,m in users if i > problem[0]):
        return None
    selected = next(([key for key in reservations if key in m["content"].upper()] for _,m in reversed(users)
                     if any(key in m["content"].upper() for key in reservations)),[])
    if not selected:
        exact = {key for key,(_,v) in reservations.items() if any(str(leg.get("flight_number","")) in m["content"].upper()
                 for _,m in users for leg in v["flights"] if leg.get("flight_number"))}
        if len(exact) == 1:
            selected = list(exact)
        elif len(reservations) == 1:
            selected = list(reservations)
        else:
            return None
    if len(selected) != 1:
        return None
    key, = selected
    at, booking = reservations[key]
    legs = {(l["flight_number"],l["date"]) for l in booking["flights"] if l.get("flight_number") and l.get("date")}
    named = {p for p in legs if p[0] in problem[1]["content"].upper()}
    target = named or legs
    observed_status = {(c["arguments"].get("flight_number"),c["arguments"].get("date")):m["content"].strip().lower()
                       for _,_,c,m in successful if c["name"] == "get_flight_status"
                       and m["content"].strip().lower() in {"available","delayed","on time","on-time","flying","landed","cancelled","canceled"}}
    if any(observed_status.get(p) in {"delayed","cancelled","canceled"} for p in target):
        return None
    missing = sorted(target - observed_status.keys())
    if not missing:
        return None
    return dict(disruption=cited(*problem), request=cited(*benefit), reservation=cited(at,prefix[at]),
                reservation_id=key, unchecked=[dict(flight_number=f,date=d) for f,d in missing],
                checked_through=len(prefix)-1)


def detect(prefix, draft):
    names = [c["name"] for c in draft["tool_calls"]]
    transfer = names == [HUMAN]
    text = draft["content"]
    if names and not transfer or not (transfer or CLOSING.search(text) or ASK_FACT.search(text)):
        return {}
    successful, reservations = observed(prefix)
    out = {}
    if transfer or CLOSING.search(text):
        item = consent(prefix,successful,reservations)
        if item:
            out["authorization"] = item
    if transfer or ASK_FACT.search(text) or CLOSING.search(text):
        item = missing_status(prefix,successful,reservations)
        if item:
            out["status"] = item
    return out
