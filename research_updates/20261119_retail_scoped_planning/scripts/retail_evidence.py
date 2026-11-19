"""Extract order-state transitions and customer-visible payment evidence without using task labels."""
from collections import defaultdict
import hashlib
import json
import re

RETURN = "return_delivered_order_items"
EXCHANGE = "exchange_delivered_order_items"
ITEMS = "modify_pending_order_items"
WRITES = {RETURN, EXCHANGE, ITEMS, "modify_pending_order_address", "modify_pending_order_payment", "cancel_pending_order", "modify_user_address"}
TENDERS = {"credit_card", "paypal", "gift_card"}
ORDER_ID = re.compile(r"#W\d+", re.I)
RESTRICTION = re.compile(r"\b(?:only|must|cannot|can.t|required|has to|have to|not (?:possible|allowed|eligible)|unable)\b", re.I)
ORIGINAL = re.compile(r"\boriginal\s+(?:account|card|payment|method|form)|\b(?:back|returned|refunded|credited) to (?:the |your )?original", re.I)
PAY = re.compile(r"refund|difference|pay(?:ment)?|charge|credit", re.I)
MOD = re.compile(r"\b(?:modif\w+|exchang\w+|price difference|pending order|changing (?:the|your) item)\b", re.I)


def digest(obj):
    b = json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    return hashlib.sha256(b).hexdigest()


def tender(name):
    return next((t for t in TENDERS if isinstance(name,str) and name.startswith(t+"_")), None)


def payment_types(text):
    terms = {"credit_card":r"credit card|visa|mastercard|amex|american express", "paypal":r"pay\s?pal", "gift_card":r"gift\s?card"}
    return {k for k,rx in terms.items() if re.search(rx,text,re.I)}


def observed(messages):
    calls,orders,profiles,facts = {},{},{},[]
    for i,m in enumerate(messages):
        if m["role"]=="assistant":
            calls.update({c["id"]:(i,c) for c in m.get("tool_calls") or []})
            continue
        if m["role"]!="tool" or m.get("error") or m.get("id") not in calls:
            continue
        try:
            value=json.loads(m.get("content") or "")
        except (ValueError,TypeError):
            continue
        if not isinstance(value,dict):
            continue
        at,call=calls[m["id"]]
        name,args=call["name"],call["arguments"]
        if name=="get_user_details" and value.get("user_id")==args.get("user_id") and isinstance(value.get("payment_methods"),dict):
            profiles[value["user_id"]]=(i,value["payment_methods"])
        order=value.get("order_id")
        if not order or order!=args.get("order_id") or not value.get("status"):
            continue
        if name in WRITES and order in orders and orders[order][1]["user_id"]==value["user_id"]:
            old_index,old=orders[order]
            method=args.get("payment_method_id")
            original=(old.get("payment_history") or [{}])[0].get("payment_method_id")
            known=profiles.get(value["user_id"],(None,{}))[1]
            kind=tender(method) if method in known else None
            facts.append(dict(action=name,before=old["status"],after=value["status"],kind=kind,
                              original=(method==original if kind and original else None),
                              before_message=old_index,call_message=at,receipt_message=i,receipt_digest=digest(m["content"])))
        orders[order]=(i,value)
    return orders,profiles,facts


def train(cases):
    evidence=defaultdict(list)
    for case,messages in cases:
        _,_,facts=observed(messages)
        for f in facts:
            keys=[("transition",f["action"],f["before"],f["after"])]
            if f["kind"] and f["original"] is not None:
                keys.append(("tender",f["action"],f["kind"],"original" if f["original"] else "different_from_original"))
            for key in keys:
                evidence[key].append(dict(case=case,**{k:f[k] for k in ("before_message","call_message","receipt_message","receipt_digest")}))
    return [dict(kind=key[0],action=key[1],fact=list(key[2:]),sources=rows,eligible=len({r["case"] for r in rows})>=2)
            for key,rows in sorted(evidence.items())]


def detect(messages,proposal):
    orders,profiles,_=observed(messages)
    calls=proposal.get("tool_calls") or []
    reasons=[]
    writes=[c for c in calls if c["name"] in WRITES]
    if writes and len(calls)>1:
        scoped=[(c["name"],c["arguments"].get("order_id"),orders.get(c["arguments"].get("order_id"))) for c in calls]
        reasons.append(dict(kind="sequence", condition="multiple_actions_including_write",
                            actions=[s[0] for s in scoped],orders=[s[1] for s in scoped],
                            observations=[{"at":v[0],"status":v[1]["status"]} if v else None for _,_,v in scoped]))
    for c in writes:
        args=c["arguments"]
        if c["name"]!=RETURN or args.get("order_id") not in orders:
            continue
        at,order=orders[args["order_id"]]
        funds=(order.get("payment_history") or [{}])[0].get("payment_method_id")
        target=args.get("payment_method_id")
        profile=profiles.get(order.get("user_id"))
        if order["status"]=="delivered" and funds and target and target!=funds and profile and target in profile[1] and tender(target) in {"credit_card","paypal"}:
            reasons.append(dict(kind="payment",condition="return_to_nonoriginal_nongift",actions=[RETURN],orders=[order["order_id"]],
                                order_message=at,profile_message=profile[0],original_type=tender(funds),requested_type=tender(target)))
    text=proposal.get("content") or ""
    paragraphs=[s for s in re.split(r"\n\s*\n",text) if MOD.search(s) and RESTRICTION.search(s) and ORIGINAL.search(s) and PAY.search(s)]
    # A paragraph explaining the original-tender rule for a separate return is a valid statement.
    claim=" ".join(s for s in paragraphs if not re.search(r"\b(?:for (?:a |the |your )?(?:delivered[- ]item )?returns?|return(?:s|ing)? (?:requires?|must)|unlike (?:a )?return)\b",s,re.I))
    if not claim:
        return reasons
    recent=[(i,m.get("content") or "") for i,m in enumerate(messages) if m["role"]=="user"][-3:]
    mentioned={k for k in ORDER_ID.findall(claim.upper()) if k in orders}
    relevant={k for k,(i,o) in orders.items() if o["status"] in {"pending","delivered"} and (not mentioned or k in mentioned)}
    # Bind a claim to an order by its actual ID or by products named both in the claim and the returned order.
    if not mentioned:
        relevant={k for k in relevant if any(len(v.get("name",""))>2 and v["name"].lower() in claim.lower() for v in orders[k][1].get("items",[]))}
    supported=[]
    for k in sorted(relevant):
        at,order=orders[k]
        profile=profiles.get(order.get("user_id"))
        if not profile:
            continue
        for i,usertext in reversed(recent):
            types=payment_types(usertext)
            if types and any(tender(m) in types for m in profile[1]):
                supported.append(dict(order=k,state=order["status"],order_message=at,user_message=i,
                                      profile_message=profile[0],requested_types=sorted(types)))
                break
    if supported:
        reasons.append(dict(kind="payment",condition="return_rule_applied_to_price_difference",orders=[s["order"] for s in supported],
                            actions=sorted({ITEMS if s["state"]=="pending" else EXCHANGE for s in supported}),sources=supported))
    return reasons


def guidance(reasons,memory):
    lines=[]
    for entry in reasons:
        lines.append(json.dumps(entry,ensure_ascii=False,sort_keys=True))
        if entry["kind"]=="sequence":
            lines.append("Choose at most one next tool. Distinguish ordered writes on one order from independent orders. Verify the first receipt before treating another action as complete. If a one-time write closes a still-needed action, resolve scope and priority with the customer.")
        else:
            lines.append("Apply the rule for the exact operation. A delivered-item return must use the original tender or an existing gift card. For item modification or exchange the price difference can use the customer's chosen eligible on-file method. A gift card needs sufficient balance for a net charge. Use actual receipts for identity, state and tender, and ask for confirmation of any changed plan.")
    actions={a for e in reasons for a in e["actions"]}
    refs=[{"action":x["action"],"kind":x["kind"],"observation":x["fact"],"independent_training_tasks":len({r["case"] for r in x["sources"]})}
          for x in memory if x["eligible"] and x["action"] in actions]
    if refs:
        lines.append("Earlier customers' successful tool receipts gave these examples. Current policy, the present order and current consent govern this decision. "+json.dumps(refs,sort_keys=True))
    return "\n".join(lines),refs
