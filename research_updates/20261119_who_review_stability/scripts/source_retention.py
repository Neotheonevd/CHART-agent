"""Adjudicate a proposed forward move against what the two recorded events actually changed."""
from hashlib import sha256
import re

MODES = ("full","without_inherited_claim","without_unchanged_page","without_defended_incumbent",
         "without_outcome_connection","keep_every_forward_seed","control")

WORD = re.compile(r"[^\W_]+",re.UNICODE)
COMMON = set("about after again agree answer because been being both claim confirms could earlier finding first from "
             "have into just later once other our same should some stated step such that their them then there these "
             "they this those thus under used using very were what when where which while will with would".split())
INHERITS = re.compile(r"\b(?:assum(?:e|es|ing|ption)|agrees? with|as (?:previously|already|initially) "
                      r"(?:stated|found|determined)|(?:corroborat\w*|confirm\w*|reiterat\w*|support\w*) "
                      r"(?:our|the|that|this) (?:prior|earlier|initial|original|previous) "
                      r"(?:finding|conclusion|assessment|result|analysis))\b",re.I)
ACCEPTS = re.compile(r"\b(?:agree|accept|confirm|conclud|therefore|thus|endorse)\w*\b",re.I)
HYPOTHETICAL = re.compile(r"\b(?:if|whether|possibly|possibly true|suppose|assuming|might|could be)\b",re.I)
POLARITY = re.compile(r"\b(?:not|never|no longer|incorrect|reject(?:ed|s)?|false)\b",re.I)


def locator(history, step, start, end):
    text = history[step]["content"]
    if not 0 <= start < end <= len(text):
        raise ValueError("Position outside the source event")
    return dict(step=step,start=start,end=end,sha256=sha256(text[start:end].encode()).hexdigest())


def quote_ref(history, quote):
    if not quote:
        return None
    ref = locator(history,quote["step"],quote["start"],quote["end"])
    if ref["sha256"] != quote["sha256"]:
        raise ValueError("Previously bound quote no longer matches this input")
    return ref


def normalized_words(text):
    return tuple(m.group().casefold() for m in WORD.finditer(text))


def find_phrase(text, needle):
    spans = list(WORD.finditer(text))
    words = [t.group().casefold() for t in spans]
    length = len(needle)
    for i in range(len(words)-length+1):
        if tuple(words[i:i+length]) == needle:
            return spans[i].start(),spans[i+length-1].end()
    return None


def anchor_phrases(text):
    tokens = list(WORD.finditer(text))
    for length in range(min(8,len(tokens)),2,-1):
        for offset in range(len(tokens)-length+1):
            part = tokens[offset:offset+length]
            phrase = tuple(token.group().casefold() for token in part)
            content = {w for w in phrase if w.isalpha() and len(w)>=4 and w not in COMMON}
            if len(content)>=2:
                yield phrase,(part[0].start(),part[-1].end())


def inherited_claim(public, review, seed, final, engine):
    if not review or review["pair"]!={"incumbent":seed["step"],"alternative":final["step"]}:
        return None
    if review["reader_relation"]!="own_decision" or review["handoff"] in {"overwritten","reselected"}:
        return None
    old, later = (review["judgment"].get(k) for k in ("incumbent","alternative"))
    if not old or not later or (old["step"],later["step"])!=(seed["step"],final["step"]):
        return None
    history = public["history"]
    first = history[old["step"]]["content"]
    next_text = history[later["step"]]["content"]
    if HYPOTHETICAL.search(old["text"]):
        return None
    # The quoted act of re-use and its object must occur in one local passage. Include the
    # object after a quotation such as "our initial finding was", even if the quote stops there.
    start = max(0,later["start"]-40)
    excerpt = next_text[start:later["end"]+220]
    marker = INHERITS.search(excerpt)
    if not marker:
        return None
    windows = engine.e.native.flow.terminal_events([{"name":e.get("name") or e.get("role"),"content":e["content"]} for e in history])
    question = public["question"]
    support = None
    for phrase, (left,right) in anchor_phrases(old["text"]):
        match = find_phrase(excerpt,phrase)
        if not match or find_phrase(question,phrase):
            continue
        # Exclude polarity changes immediately inside or before the matched proposition.
        old_context = first[max(old["start"],old["start"]+left-22):old["start"]+right]
        new_context = excerpt[max(0,match[0]-22):match[1]]
        if bool(POLARITY.search(old_context)) != bool(POLARITY.search(new_context)):
            continue
        origin = locator(history,old["step"],old["start"]+left,old["start"]+right)
        echo = locator(history,later["step"],start+match[0],start+match[1])
        use = locator(history,later["step"],start+marker.start(),start+marker.end())
        if support is None:
            support = dict(origin=origin,echo=echo,endorsement=use,outcome=None)
        for end in reversed(list(windows.values())):
            if end["step"]<later["step"]:
                continue
            body = end["text"]
            span = find_phrase(body,phrase)
            if not span and end["step"]>later["step"] and ACCEPTS.search(body):
                mention = re.search(re.escape(seed["agent"]),body,re.I)
                if mention and re.search(re.escape(final["agent"]),body,re.I):
                    span = mention.span()
            offset = history[end["step"]]["content"].find(body)
            if span and offset>=0:
                sink = locator(history,end["step"],offset+span[0],offset+span[1])
                return dict(origin=origin,echo=echo,endorsement=use,outcome=sink)
    return support


def unchanged_page(public, seed, final, engine):
    if seed["agent"] != final["agent"]:
        return None
    h = public["history"]
    first, last = seed["step"], final["step"]
    source, destination = [engine.b.entry.nav.parse_page(h[i]["content"]) for i in (first,last)]
    if not source or not destination or not source.echoed_search or destination.op!="clicked":
        return None
    if source.url!=destination.url or source.title!=destination.title:
        return None
    label = destination.argument.splitlines()[0].strip()
    if len(normalized_words(label))<2:
        return None
    # The clicked item must already have been present below the original page banner.
    old_hit = h[first]["content"].find(label,source.url_span[1])
    if old_hit<0:
        return None
    return dict(origin=locator(h,first,*source.action_span),offered_item=locator(h,first,old_hit,old_hit+len(label)),
                original_page=locator(h,first,*source.url_span),later_click=locator(h,last,*destination.action_span),
                outcome=locator(h,last,*destination.url_span))


def defended_incumbent(public, record, seed, final):
    review = record["review"]
    if not review or review["pair"]["incumbent"]!=seed["step"] or review["pair"]["alternative"]==final["step"]:
        return None
    if not (review["status"]=="still_material" or review["selected"]=="incumbent"):
        return None
    stages = record["stages"]
    if stages["native"]!=seed or not any(stages[k]==final for k in ("owned","observed","delivery")):
        return None
    evidence = [review["judgment"].get("incumbent"),review.get("producer"),review.get("consumer")]
    source = next((v for v in evidence if v and v["step"]==seed["step"]),None)
    if not source:
        return None
    return dict(origin=quote_ref(public["history"],source),compared_alternative=review["pair"]["alternative"],
                reviewed_incumbent=review["pair"]["incumbent"],uncompared_transfer=final["step"])


def signals(public, observation, final, engine):
    seed = observation["stages"]["seed"]
    if not seed or not final or seed["step"]>=final["step"]:
        return {}
    history = public["history"]
    if any(type(c["step"]) is not int or not 0<=c["step"]<len(history) or
           c["agent"]!=(history[c["step"]].get("name") or history[c["step"]].get("role")) for c in (seed,final)):
        return {}
    candidates = dict(inherited_claim=inherited_claim(public,observation["review"],seed,final,engine),
                      unchanged_page=unchanged_page(public,seed,final,engine),
                      defended_incumbent=defended_incumbent(public,observation,seed,final))
    return {k:v for k,v in candidates.items() if v}


def choose(proofs, mode):
    if mode not in MODES:
        raise ValueError("Unknown source-retention intervention")
    if mode in ("control","keep_every_forward_seed"):
        return None
    for rule, proof in proofs.items():
        if mode == "without_"+rule:
            continue
        if rule == "inherited_claim" and not proof["outcome"] and mode != "without_outcome_connection":
            continue
        return rule,proof["origin"]
    return None
