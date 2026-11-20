"""Trace an instruction, the browser action, its reported destination and the next planner assessment."""
from collections import defaultdict
from dataclasses import dataclass
import json
import re
from urllib.parse import parse_qs, urlsplit

from . import action_transfers as tr
from . import transfer_retrieval as retrieval
from . import distinguishing_actions as distinguishing


BANNER = re.compile(r"^Here is a screenshot of \[([^\r\n]{1,900}?)\]\((https?://[^\s<>]+?)\)(?=[.\s]|$)", re.M | re.I)
OP = re.compile(r"^I (clicked|typed|scrolled|pressed|input|navigated)\b", re.I)
PARSED_ARG = re.compile(r"""^I (clicked|typed)\s+(?:on\s+)?(['"])(.+?)\2(?=\s+(?:into|at|on)|[.]?\s*$)""", re.I | re.S)
HOST = re.compile(r"(?<![\w@])(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+(?:com|org|gov|edu|net|io|uk|fr|de|co|eu|ca|au|jp|invalid))\b", re.I)
YEAR = re.compile(r"(?<![\w.])(?:18|19|20)\d{2}(?!\w|\.\d)")
POLES = {
    "time": (("present",r"\b(?:current(?:ly)?|present[- ]day|today['’]s)\b"),
             ("historical",r"\b(?:historical(?:ly)?|at the time of|at the time (?:it|they|the)|as of|back in)\b")),
    "order": (("first",r"\b(?:earliest|first[- ]ever|oldest)\b"),("last",r"\b(?:latest|most recent|newest)\b")),
    "extreme": (("high",r"\b(?:highest|largest|maximum|most populous)\b"),("low",r"\b(?:lowest|smallest|minimum|least populous)\b")),
    "season": (("summer",r"\bsummer\b"),("winter",r"\bwinter\b")),
}
NEGATED = re.compile(r"(?:\bnot|\brather than|\binstead of|\bexcluding)\s+(?:the\s+)?$", re.I)
BAD = re.compile(r"\b(?:irrelevant|unrelated|incorrect|wrong|redirect(?:ed|ion)?|unhelpful|off[- ]topic|does not (?:match|correspond)|not relevant|could not find|unable to find)\b",re.I)
REPEAT = re.compile(r"\b(?:repeat\w*|loop(?:ing)?|stuck|again|same (?:page|query|search|website)|persist\w*|continu\w* to)\b",re.I)
FIELDS = ("is_request_satisfied","is_in_loop","is_progress_being_made")
ARMS = ("full","no_repair_check","no_feedback","no_local_comparison","direct_only","control")


def normal(text):
    return " ".join(text.split()).casefold()


def clean_host(value):
    return (value or "").lower().rstrip(".").removeprefix("www.")


@dataclass(frozen=True)
class Page:
    op: str
    argument: str
    title: str
    url: str
    host: str
    action_span: tuple
    title_span: tuple
    url_span: tuple
    echoed_search: bool


def parse_page(text):
    op=OP.match(text)
    banner=BANNER.search(text,0,3800)
    if not op or not banner or banner.start()>1700:
        return None
    first=text[:banner.start()].strip()
    # Do not treat a heading quoted inside arbitrary page content as the report header.
    if "\n\n" in first or "\r\n\r\n" in first:
        return None
    command=PARSED_ARG.match(first)
    if op[1].lower() in ("clicked","typed") and command is None:
        return None
    a,b=command.span(3) if command else (0,len(first))
    try:
        uri=urlsplit(banner[2])
        host=clean_host(uri.hostname)
        queries=parse_qs(uri.query, max_num_fields=200)
    except ValueError:
        return None
    if not host:
        return None
    arg=text[a:b]
    echoed=op[1].lower()=="typed" and any(normal(q)==normal(arg) for key in ("q","query","search_query","search")
                                            for q in queries.get(key,()))
    return Page(op[1].lower(),arg,banner[1],banner[2],host,(a,b),banner.span(1),banner.span(2),echoed)


@dataclass(frozen=True)
class Assessment:
    step: int
    satisfied: bool
    looping: bool
    progress: bool
    reason: str
    rejected: bool
    blocked: bool


def assessment(history,index):
    if index>=len(history) or tr.speaker(history[index])!=tr.THOUGHT:
        return None
    raw=history[index]["content"]
    if not raw.startswith(tr.LEDGER):
        return None
    try:
        obj=json.loads(raw[len(tr.LEDGER):],object_pairs_hook=tr.unique_object)
        values=[obj[k]["answer"] for k in FIELDS]
        reasons=[obj[k]["reason"] for k in FIELDS]
    except (ValueError,KeyError,TypeError):
        return None
    if any(type(v) is not bool for v in values) or any(not isinstance(v,str) or not v.strip() for v in reasons):
        return None
    text="\n".join(reasons)
    return Assessment(index,*values,text,bool(BAD.search(text)),values[1] or not values[2])


@dataclass(frozen=True)
class Attempt:
    chain: object
    page: Page
    review: Assessment | None


def attempts(history):
    seen=[]
    for c in tr.transfers(history):
        if c.kind!="delegation" or c.recipient!="WebSurfer" or c.reply is None:
            continue
        page=parse_page(history[c.reply]["content"])
        if page:
            seen.append(Attempt(c,page,assessment(history,c.reply+1)))
    return seen


def slots(text):
    result=defaultdict(dict)
    for name,pattern in (("year",YEAR),("host",HOST)):
        for m in pattern.finditer(text):
            if NEGATED.search(text[max(0,m.start()-26):m.start()]):
                continue
            value=clean_host(m[1]) if name=="host" else m[0]
            result[name].setdefault(value,m.span(1) if name=="host" else m.span())
    for name,pairs in POLES.items():
        for value,pattern in pairs:
            for m in re.finditer(pattern,text,re.I):
                if not NEGATED.search(text[max(0,m.start()-26):m.start()]):
                    result[name].setdefault(value,m.span())
    # A list of years, a range, or multiple competing conditions is ambiguous here.
    return {k:next(iter(v.items())) for k,v in result.items() if len(v)==1}


def flow(task,attempt):
    """Localize the first positive change of a concrete constraint across recorded boundaries."""
    page=attempt.page
    if page.op not in ("typed","clicked"):
        return []
    requested,order,action,landing=map(slots,(task,attempt.chain.payload,page.argument,page.title))
    # A clicked destination is positively identified by the reported navigation URL.
    if page.op=="clicked":
        landing["host"]=(page.host,page.url_span)
    rows=[]
    for slot,(dv,ds) in order.items():
        tv=requested.get(slot,(None,None))[0]
        av,act=action.get(slot,(None,None))
        lv=landing.get(slot,(None,None))[0]
        if av is None:
            continue
        witness=page.echoed_search or lv==av
        side=None
        if tv and tv!=dv and av==dv and witness:
            side="planner"
        elif dv!=av and (tv in (None,dv)) and witness:
            side="worker"
        elif tv in (None,dv) and av==dv and lv and lv!=av:
            side="after_action"
        if side:
            rows.append(dict(slot=slot,expected=tv or dv,ordered=dv,acted=av,landed=lv,
                             side=side,order_span=ds,action_span=act,echoed_query=page.echoed_search))
    return rows


def related(left,right):
    a={w for w in retrieval.words(left) if len(w)>=4 and not w.isdigit()}
    b={w for w in retrieval.words(right) if len(w)>=4 and not w.isdigit()}
    return len(a & b)>=2


def repaired(episode,following,issue):
    """Require a later, same-topic use of the requested value and observed progress."""
    for later in following:
        review=later.review
        if not review or not review.progress or review.looping or review.rejected:
            continue
        if normal(episode.chain.payload)!=normal(later.chain.payload) and not related(episode.chain.payload,later.chain.payload):
            continue
        req=slots(later.chain.payload).get(issue["slot"],(None,None))[0]
        act=slots(later.page.argument).get(issue["slot"],(None,None))[0]
        landed=(later.page.host if issue["slot"]=="host" and later.page.op=="clicked"
                else slots(later.page.title).get(issue["slot"],(None,None))[0])
        if req==act==issue["expected"] and (later.page.echoed_search or landed==act):
            return later.chain.reply
    return None


def citation(text,left,right):
    if not 0<=left<right<=len(text):
        raise ValueError("Invalid original source range")
    if right-left>220:
        right=left+220
    start=max(0,left-min(45,220-(right-left)))
    return dict(start=start,end=min(len(text),start+220),kind="observed_requirement")


def candidate(history,a,side,step,left,right,kind,**kwargs):
    text=history[step]["content"]
    return dict(agent=a.chain.author if side=="planner" else a.chain.recipient,step=step,
                action=citation(text,left,right),evidence_span=[left,right],
                evidence_sha256=tr.digest(text[left:right]),kind=kind,chain=a.chain.shape(),**kwargs)


def direct_evidence(history,question,events):
    offered=[]
    boundaries=[]
    for i,e in enumerate(events):
        for f in flow(question,e):
            side=f["side"]
            meta=dict(slot=f["slot"],expected=tr.digest(f["expected"]),ordered=tr.digest(f["ordered"]),
                      acted=tr.digest(f["acted"]),landed=tr.digest(f["landed"]) if f["landed"] else None,
                      source=e.chain.source,reply=e.chain.reply,side=side,echoed_query=f["echoed_query"])
            correction=repaired(e,events[i+1:],f)
            boundaries.append({**meta,"repair_step":correction})
            if side=="after_action":
                continue
            if side=="planner":
                step=e.chain.delivery
                raw=history[step]["content"]
                offset=len(raw)-len(raw.lstrip())
                l,r=f["order_span"]
            else:
                step=e.chain.reply
                offset=e.page.action_span[0]
                l,r=f["action_span"]
            # Require a connected topic, or a directly observed rejection, for an ordinary live trace.
            topic=related(e.chain.payload,e.page.argument) or related(question,e.chain.payload)
            offered.append(candidate(history,e,side,step,offset+l,offset+r,"scope_change",proof=meta,
                 checked=bool(e.review and (e.review.rejected or e.review.blocked)),topic=topic,repair_step=correction))
    return offered,boundaries


def repeat_evidence(history,events,seed):
    if not REPEAT.search(seed.get("reason","")):
        return []
    found=[]
    for a,b in zip(events,events[1:]):
        if (not a.review or not a.review.blocked or not b.review or not b.review.blocked
                or a.page.op not in ("typed","clicked") or a.page.op!=b.page.op
                or normal(a.page.argument)!=normal(b.page.argument) or a.page.url!=b.page.url):
            continue
        same_order=normal(a.chain.payload)==normal(b.chain.payload)
        side="planner" if same_order else "worker"
        if same_order:
            step=b.chain.delivery
            raw=history[step]["content"]
            start=len(raw)-len(raw.lstrip())
            span=(start,min(len(raw),start+180))
        else:
            step=b.chain.reply
            span=b.page.action_span
        found.append(candidate(history,b,side,step,*span,"repeated_blocked_action",proof=dict(
            first_reply=a.chain.reply,first_feedback=a.review.step,second_feedback=b.review.step,
            repeated_argument=tr.digest(normal(b.page.argument)),repeated_url=tr.digest(b.page.url),same_order=same_order),
            checked=True,topic=True,repair_step=None))
    return found


def ranked(history,events,seed):
    """Compare the actual navigation choice with a separate, prospective planner judgment."""
    actor=seed.get("agent")
    if actor not in ("WebSurfer","Orchestrator") or len(events)<2:
        return None
    usable=[e for e in events if e.review is not None]
    if len(usable)<2:
        return None
    worker=actor=="WebSurfer"
    documents=[e.page.argument+"\n"+e.page.title if worker else e.chain.payload for e in usable]
    reviews=[e.review.reason for e in usable]
    issue=tr.diagnostic(seed["reason"])[0]
    own=retrieval.Index(documents).rank(issue)
    review=retrieval.Index(reviews).rank(issue)
    if not own:
        return None
    i=own["index"]
    e=usable[i]
    steps=[v.chain.reply if worker else v.chain.delivery for v in usable]
    step=steps[i]
    # Use the exact argument or dispatch as the source certificate. A page title alone proves landing.
    chosen_texts=[v.page.argument if worker else v.chain.payload for v in usable]
    cert=distinguishing.certify(chosen_texts,steps,i,issue)
    evidence=[r["distinguishing"] for r in cert["rivals"] if r["distinguishing"]]
    if evidence:
        l,r=min(evidence,key=lambda w:w["query_span"][0])["field_span"]
    else:
        l,r=0,min(180,len(chosen_texts[i]))
    if worker:
        offset=e.page.action_span[0]
    else:
        text=history[step]["content"]
        offset=len(text)-len(text.lstrip())
    return candidate(history,e,"worker" if worker else "planner",step,l+offset,r+offset,"ranked_feedback",
        proof=dict(agreement=bool(review and review["index"]==i),owned_certificate=cert["passed"],
                   owned_terms=own["matching_terms"],observed_feedback_step=e.review.step,
                   review_sha256=tr.digest(e.review.reason),explicit_rejection=e.review.rejected),
        checked=e.review.rejected or e.review.blocked,topic=True,repair_step=None)


def trace(public,seed):
    h=public["history"]
    events=attempts(h)
    direct,observed=direct_evidence(h,public["question"],events)
    repeats=repeat_evidence(h,events,seed)
    hit=ranked(h,events,seed)
    return dict(episodes=len(events),assessments=sum(e.review is not None for e in events),
                confirmed_searches=sum(e.page.echoed_search for e in events),boundaries=observed,
                direct=direct,repeated=repeats,ranked=hit)


def choose(proof,current,seed,arm):
    if arm not in ARMS:
        raise ValueError("Unknown browser trial arm")
    if arm=="control" or not current:
        return None
    def unique(rows):
        coords={(r["agent"],r["step"]) for r in rows}
        return rows[0] if len(coords)==1 else None
    eligible=[r for r in proof["direct"] if (r["topic"] or r["checked"])
              and (r["checked"] or arm=="no_feedback")
              and (r["repair_step"] is None or arm=="no_repair_check")]
    if eligible:
        return unique(eligible)
    if arm=="direct_only":
        return None
    repeats=proof["repeated"]
    if repeats:
        return unique(repeats)
    item=proof["ranked"]
    if not item or current!={"agent":seed.get("agent"),"step":seed.get("step")}:
        return None
    meta=item["proof"]
    if arm=="no_local_comparison":
        return item if item["checked"] else None
    if meta["owned_certificate"] and (arm=="no_feedback" or (meta["agreement"] and item["checked"])):
        return item
    return None
