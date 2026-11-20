"""Find a customer's open shipping request before submitting an item change to that order."""
from collections import defaultdict
import json
import re

from retail_evidence import ITEMS, ORDER_ID, observed

ADDRESS = "modify_pending_order_address"
SHIPPING = re.compile(
    r"\b(?:shipping|delivery|mailing)\s+address\b|"
    r"\b(?:ship(?:ped)?|sen[dt]|deliver(?:ed)?|redirect(?:ed)?)\s+(?:(?:the|my|this|that|both|it|them|order|orders|items?|package|to|be|should|please)\s+){0,5}(?:to|address)\b|"
    r"\b(?:address for (?:the |my |this )?(?:order|delivery)|change (?:its|the|my|that|this) address)\b", re.I)
WANT = re.compile(r"\b(?:need|want|like|please|must|could|can you|should|instead|use|change|update|switch|send|deliver|ship|redirect|correct|new)\b", re.I)
WITHDRAW = re.compile(
    r"\b(?:keep|leave)\b.{0,35}\b(?:original|current|existing|same|unchanged)\b|"
    r"\b(?:don['’]t|do not|no longer|never mind|cancel)\s+(?:want to |need to |the )?(?:chang\w*|updat\w*|redirect\w*)\b", re.I)
PROFILE_ACTION = re.compile(r"\b(?:change|update|modify|set)\s+(?:my |the )?(?:profile|account|default)\s+(?:(?:shipping|delivery) )?address\b", re.I)
SHOW_EXISTING = re.compile(r"\b(?:what|which|where|verify|confirm|tell me|check)\b.{0,48}\b(?:current|existing|on file|being shipped|will be shipped)\b", re.I)
PROFILE_DESTINATION = re.compile(r"\b(?:address (?:already )?(?:on (?:my )?file|in my profile)|(?:profile|default) address|one that.{0,18}in my profile)\b", re.I)
ALL = re.compile(r"\b(?:all|both)(?: of)? (?:my |the |those |these |pending )*(?:orders|shipments|packages)\b", re.I)
YES = re.compile(r"^\s*(?:yes\b|correct\b|confirmed\b|please (?:do|proceed|go ahead)\b|go ahead\b)", re.I)
CLAUSES = re.compile(r"[.!?;\n]+|\s+but\s+", re.I)
WORDS = re.compile(r"[a-z0-9]+", re.I)
GENERIC = {"product", "item", "order", "set", "case", "pack", "small", "large", "black", "white", "smart", "wireless", "digital", "portable"}
ADDRESS_FIELDS = ("address1", "address2", "city", "state", "country", "zip")


def product_index(orders):
    names = defaultdict(set)
    for order_id, (_, order) in orders.items():
        for item in order.get("items", []):
            words = WORDS.findall(str(item.get("name") or "").casefold())
            if not words:
                continue
            names[" ".join(words)].add(order_id)
            for word in words:
                if len(word) >= 4 and word not in GENERIC:
                    names[word].add(order_id)
    return names


def references(text, orders, names):
    """None is an explicitly unresolvable reference. An empty set has no named reference."""
    ids = {s.upper() for s in ORDER_ID.findall(text)}
    if ids:
        return ids if ids <= orders.keys() else None
    normalized = " " + " ".join(WORDS.findall(text.casefold())) + " "
    matches = [ids for name, ids in names.items() if " " + name + " " in normalized]
    if not matches:
        return set()
    # A shared product word alone cannot identify an order. A complete, unique product name can.
    certain = set().union(*(ids for ids in matches if len(ids) == 1))
    return certain if certain else None


def requests(text, orders, names, initial):
    context = initial
    for clause in CLAUSES.split(text):
        mentioned = references(clause, orders, names)
        if mentioned is None or mentioned:
            context = mentioned
        if not SHIPPING.search(clause):
            continue
        withdrawal = bool(WITHDRAW.search(clause))
        if not withdrawal and (not WANT.search(clause) or SHOW_EXISTING.search(clause)):
            continue
        if PROFILE_ACTION.search(clause) and not re.search(r"\b(?:order|ship to|ship it|send to|send it|deliver to)\b", clause, re.I):
            continue
        if ALL.search(clause) and mentioned is not None:
            group = {oid for oid, (_, order) in orders.items() if order["status"] == "pending"}
        else:
            group = context
            if group is not None and len(group) > 1:
                group = None
        if group == set() and len(orders) == 1:
            group = set(orders)
        yield group, withdrawal, bool(PROFILE_DESTINATION.search(clause))


def address_receipts(messages):
    calls, completed, profiles = {}, {}, {}
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            calls.update({c["id"]: c for c in message.get("tool_calls") or []})
        call = calls.get(message.get("id")) if message["role"] == "tool" and not message.get("error") else None
        if not call or call["name"] not in (ADDRESS, "get_user_details"):
            continue
        try:
            result = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or not isinstance(result.get("address"), dict):
            continue
        args = call["arguments"]
        if call["name"] == "get_user_details":
            uid = args.get("user_id")
            if uid and result.get("user_id") == uid:
                profiles[uid] = result["address"]
        elif result.get("order_id") == args.get("order_id"):
            updated = {k: args[k] for k in ADDRESS_FIELDS if k in args}
            if updated and all(result["address"].get(k) == v for k, v in updated.items()):
                completed[args["order_id"]] = i
    return completed, profiles


def same_address(left, right):
    if not left or not right or not all(left.get(k) and right.get(k) for k in ("address1", "city", "zip")):
        return False
    return all(str(left.get(k) or "").strip().casefold() == str(right.get(k) or "").strip().casefold() for k in ADDRESS_FIELDS)


def pending(messages, proposal):
    attempted = {c["arguments"].get("order_id") for c in proposal.get("tool_calls") or [] if c["name"] == ITEMS}
    if not attempted:
        return []
    orders, _, _ = observed(messages)
    attempted = {oid for oid in attempted if oid in orders and orders[oid][1]["status"] == "pending"}
    if not attempted:
        return []
    names = product_index(orders)
    open_requests = {}
    ambiguous = None
    last_plan, current = [], set()
    for i, message in enumerate(messages):
        text = message.get("content") or ""
        if message["role"] == "assistant" and text:
            last_plan = list(requests(text, orders, names, set()))
            current = references(text, orders, names)
        elif message["role"] == "user":
            if ambiguous is not None and YES.search(text) and not WITHDRAW.search(text):
                scoped = [(ids, profile) for ids, withdrawal, profile in last_plan if ids and not withdrawal]
                if len(scoped) == 1:
                    group, profile = scoped[0]
                    for oid in group:
                        open_requests[oid] = (ambiguous, i, "confirmed_order_plan", profile)
                    ambiguous = None
            for ids, withdrawal, profile in requests(text, orders, names, current):
                if ids is None:
                    ambiguous = None
                    continue
                if not ids:
                    ambiguous = None if withdrawal else i
                    continue
                for oid in ids:
                    if withdrawal:
                        open_requests.pop(oid, None)
                    else:
                        open_requests[oid] = (i, i, "customer_order_or_item", profile)
                ambiguous = None
            last_plan, current = [], set()
    completed, profiles = address_receipts(messages)
    result = []
    for oid in sorted(attempted & open_requests.keys()):
        requested_at, scoped_at, basis, profile = open_requests[oid]
        order_at, order = orders[oid]
        if completed.get(oid, -1) >= requested_at:
            continue
        if profile and same_address(order.get("address"), profiles.get(order.get("user_id"))):
            continue
        result.append(dict(order=oid, requested_at=requested_at, resolved_scope_at=scoped_at, basis=basis, order_observed_at=order_at))
    return result


def train_transitions(memory):
    return sorted({s["case"] for f in memory if f["kind"] == "transition" and f["action"] == ITEMS and f["eligible"]
                   and f["fact"][0] == "pending" and f["fact"][1] != "pending" for s in f["sources"]})
