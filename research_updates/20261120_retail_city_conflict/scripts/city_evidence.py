"""Find a named delivery city attached to a profile-address request and the same order."""
import json
import re

from retail_evidence import ITEMS, observed
from scope import ADDRESS, PROFILE_DESTINATION, WITHDRAW, product_index, references


PLACE = r"[A-Z][A-Za-z'’.-]*(?:[ \t]+(?:(?:de|del|of|the)[ \t]+)?[A-Z][A-Za-z'’.-]*){0,3}"
NAMED = (
    re.compile(r"\b(?i:my|our|the|that|this)\s+(?P<city>"+PLACE+r")\s+(?i:(?:shipping |delivery )?address)\b"),
    re.compile(r"\b(?i:(?:shipping |delivery |home )?address\s+(?:is\s+)?in|destination city is)\s+(?P<city>"+PLACE+r")"),
)
GENERIC = {"home","office","shipping","delivery","default","profile","current","new","old","mailing",
           "street","billing","work","updated","same","original","previous","email","business","saved","registered"}
PLURAL = re.compile(r"\b(?:both|all)\s+(?:of\s+)?(?:my\s+|these\s+|the\s+|those\s+)?(?:orders|items|shipments|packages)\b",re.I)
PROFILE = re.compile(r"\b(?:in|on|from) (?:my |the )?(?:account|profile|file)\b",re.I)


def city_names(text):
    matches=[]
    for rx in NAMED:
        for m in rx.finditer(text):
            candidate=m.group("city").strip(" .,-")
            words=re.findall(r"[a-z]+",candidate.lower())
            if words and not (set(words) & GENERIC):
                matches.append((m.start(),candidate))
    return [city for _,city in sorted(matches)]


def city_aliases(value):
    words=re.findall(r"[a-z]+",value.casefold())
    if not words:
        return set()
    options={" ".join(words),"".join(words)}
    if len(words)>1:
        initials="".join(w[0] for w in words)
        options.update((initials,initials+"c"))
    if words[-1]=="city" and len(words)>1:
        options.add(" ".join(words[:-1]))
    return options


def same_city(a,b):
    if not isinstance(a,str) or not isinstance(b,str):
        return False
    a_words=" ".join(re.findall(r"[a-z]+",a.casefold()))
    b_words=" ".join(re.findall(r"[a-z]+",b.casefold()))
    if not a_words or not b_words:
        return False
    if a_words.removesuffix(" city")==b_words.removesuffix(" city"):
        return True
    def acronym(value):
        return bool(re.fullmatch(r"(?:[A-Z]\.?){2,4}",value.strip()))
    return ((acronym(a) and a_words.replace(" ","") in city_aliases(b)) or
            (acronym(b) and b_words.replace(" ","") in city_aliases(a)))


def profile_cities(messages):
    calls,stored={},{}
    for i,m in enumerate(messages):
        if m["role"]=="assistant":
            calls.update({c["id"]:c for c in m.get("tool_calls") or []})
        call=calls.get(m.get("id")) if m["role"]=="tool" and not m.get("error") else None
        if not call or call["name"] not in ("get_user_details","modify_user_address"):
            continue
        try:
            value=json.loads(m.get("content") or "")
        except (TypeError,ValueError):
            continue
        uid=call["arguments"].get("user_id")
        if isinstance(value,dict) and uid and value.get("user_id")==uid:
            addr=value.get("address") or {}
            if isinstance(addr,dict) and isinstance(addr.get("city"),str) and addr["city"].strip():
                stored[uid]=(i,addr["city"])
    return stored


def scoped(text,orders,names,previous):
    mentioned=references(text,orders,names)
    if mentioned is None:
        return set()
    if mentioned:
        return mentioned
    if PLURAL.search(text):
        if re.search(r"\ball\b",text,re.I) or len(orders)==2:
            return set(orders)
    if previous and len(previous)==1:
        return previous
    return set(orders) if len(orders)==1 else set()


def conflicts(messages,proposal):
    writes=[c for c in proposal.get("tool_calls") or [] if c["name"] in (ITEMS,ADDRESS)]
    if not writes:
        return []
    orders,_,_=observed(messages)
    if not orders:
        return []
    names=product_index(orders)
    profiles=profile_cities(messages)
    claims,previous={},set()
    for i,m in enumerate(messages):
        content=m.get("content") or ""
        if m["role"]=="assistant" and content:
            previous=references(content,orders,names)
        if m["role"]!="user":
            continue
        ids=scoped(content,orders,names,previous)
        previous=set()
        if WITHDRAW.search(content):
            for oid in ids:
                claims.pop(oid,None)
            continue
        named=city_names(content)
        if not named:
            continue
        # Discard an older association when the customer supplies a new one.
        for oid in ids:
            if len({v.casefold() for v in named})!=1:
                claims.pop(oid,None)
            elif PROFILE.search(content) or PROFILE_DESTINATION.search(content):
                claims[oid]=(i,named[-1])
            elif oid in claims and not same_city(claims[oid][1],named[-1]):
                claims.pop(oid)
    matches=[]
    for c in writes:
        oid=c["arguments"].get("order_id")
        if oid not in claims or oid not in orders:
            continue
        oi,order=orders[oid]
        profile=profiles.get(order.get("user_id"))
        order_city=(order.get("address") or {}).get("city","")
        if not profile or not order_city or order.get("status")!="pending":
            continue
        pi,stored=profile
        ci,named=claims[oid]
        if same_city(stored,named) or same_city(order_city,named) or not same_city(stored,order_city):
            continue
        if c["name"]==ADDRESS and same_city(str(c["arguments"].get("city","")),named):
            continue
        matches.append(dict(order=oid,customer_at=ci,profile_at=pi,order_at=oi,customer_city=named,
                            stored_city=stored,action=c["name"]))
    return matches
