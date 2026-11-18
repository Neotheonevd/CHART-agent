"""Locate the action described by an attribution among original speaker turns."""
from collections import Counter, defaultdict
from math import log
import re

from .outcome_review import COMMON, anchors

ARMS=("full","without_component_experience","single_signal_allowed","mismatch_only","reference")
VOCAB=re.compile(r"[A-Za-z][A-Za-z0-9_'-]*|[0-9]+(?:\.[0-9]+)?")
QUOTE=re.compile(r'`([^`\n]{4,200})`|“([^”\n]{4,200})”|"([^"\n]{4,200})"|(?<!\w)\'([^\'\n]{4,200})\'(?!\w)')
STOP=COMMON|frozenset("into only then should their these agent agents expert manager assistant user mistake incorrect responsible responsibility wrong failed failure actually trajectory original there made making stated says step".split())


def lead(text):
    """Use the action claim near the beginning; discard explicit step and turn indices."""
    text=re.sub(r"\b(?:step|turn|message)\s*(?:number\s*)?#?\s*\d+\b"," ",text,flags=re.I)
    paragraph=re.split(r"\n\s*\n",text.strip(),maxsplit=1)[0]
    sentences=re.split(r"(?<=[.!?])\s+(?=[A-Z])",paragraph,maxsplit=2)
    return " ".join(sentences[:2])[:700]


def names_stop(names):
    return STOP|{p.casefold() for name in names for p in [name,*re.findall(r"[A-Za-z]+",name)]}


def terms(text,stop):
    return [(m.group().casefold(),m.start(),m.end()) for m in VOCAB.finditer(text)
            if len(m.group())>1 and m.group().casefold() not in stop]


def exact_steps(query, docs, stop):
    qanchors=anchors(query)
    quoted={}
    for match in QUOTE.finditer(query):
        literal=match.group(match.lastindex)
        informative={token for token,_,_ in terms(literal,stop)}
        if len(informative)>=2 or (informative and re.search(r"[\d_./=()\\]",literal)):
            quoted.setdefault(literal,match.span(match.lastindex))
    mentions=defaultdict(dict)
    for step,text in docs.items():
        local=anchors(text)
        for key in qanchors.keys() & local.keys():
            if key[0]=="phrase" and len({t for t,_,_ in terms(key[1],stop) if len(t)>=4})<2:
                continue
            mentions[key][step]=(qanchors[key],local[key])
        for quote,qspan in quoted.items():
            i=text.find(quote)
            if i>=0:
                mentions["quoted",quote][step]=(qspan,(i,i+len(quote)))
    by_step=defaultdict(list)
    for (kind,_),locations in mentions.items():
        if len(locations)!=1:
            continue
        step,(qspan,span)=next(iter(locations.items()))
        if 4<=span[1]-span[0]<=220:
            by_step[step].append(({"quoted":0,"literal":1,"phrase":2}[kind],qspan,span,kind))
    evidence={}
    for step,options in by_step.items():
        used=[]
        spans=[]
        for _,q,span,kind in sorted(options,key=lambda x:(x[0],x[1][0]-x[1][1],x[1][0],x[2][0])):
            if any(a<q[1] and q[0]<b for a,b in used):
                continue
            used.append(q)
            spans.append(dict(kind=kind,start=span[0],end=span[1]))
        evidence[step]=dict(strong=sum(v["kind"] in ("quoted","literal") for v in spans),count=len(spans),span=spans[0])
    ranking=sorted(evidence,key=lambda st:(evidence[st]["strong"],evidence[st]["count"]),reverse=True)
    winner=None
    if ranking:
        one=evidence[ranking[0]]
        if len(ranking)==1 or (one["strong"],one["count"])!=(evidence[ranking[1]]["strong"],evidence[ranking[1]]["count"]):
            winner=ranking[0]
    return winner,evidence


def lexical_step(query,docs,stop):
    """BM25 within the competing source turns; require nearby distinguishing query words."""
    query_terms={t for t,_,_ in terms(query,stop)}
    tokens={st:terms(text,stop) for st,text in docs.items()}
    counts={st:Counter(t for t,_,_ in vs) for st,vs in tokens.items()}
    n=len(docs)
    mean=max(1,sum(map(len,tokens.values()))/n)
    df={t:sum(c[t]>0 for c in counts.values()) for t in query_terms}
    idf={t:log(1+(n-v+0.5)/(v+0.5)) for t,v in df.items() if v}
    scores={}
    for st,c in counts.items():
        norm=1.2*(0.25+0.75*len(tokens[st])/mean)
        scores[st]=sum(idf[t]*c[t]*2.2/(c[t]+norm) for t in sorted(idf) if c[t])
    ranking=sorted(scores,key=lambda st:(-scores[st],st))
    st=ranking[0]
    if scores[st]<=0 or (len(ranking)>1 and scores[st]<=1.5*scores[ranking[1]]):
        return None,None
    rare=[(t,a,b) for t,a,b in tokens[st] if t in idf and 2*df[t]<=n]
    best=None
    right=0
    window=Counter()
    for i,(token,start,_) in enumerate(rare):
        while right<len(rare) and rare[right][2]-start<=200:
            window[rare[right][0]]+=1
            right+=1
        if len(window)>=2:
            score=(sum(idf[t] for t in sorted(window)),len(window),-start)
            if best is None or score>best[0]:
                best=(score,dict(kind="term_window",start=start,end=rare[right-1][2]))
        if right>i:
            window[token]-=1
            if not window[token]:
                del window[token]
        else:
            right=i+1
    return (st,best[1]) if best else (None,None)


def locate(history, anchor, actor, explanation):
    choices={i:r["content"] for i,r in enumerate(history) if (r["speaker"]==actor or i==anchor) and r["content"].strip()}
    empty=dict(candidate=None,signature="none",exact=None,rank=None,original_strong=0,profile=None,
               candidates=len(choices),characters=sum(map(len,choices.values())))
    if len(choices)<2 or not any(r["speaker"]==actor for r in history):
        return empty
    query=lead(explanation)
    stop=names_stop({r["speaker"] for r in history})
    exact,evidence=exact_steps(query,choices,stop)
    rank,window=lexical_step(query,choices,stop)
    if exact is not None and rank is not None and exact!=rank:
        return dict(empty,signature="conflict",exact=exact,rank=rank)
    step=exact if exact is not None else rank
    if step is None:
        return empty
    profile=evidence.get(step,dict(strong=0,count=0,span=window))
    signature="agreement" if exact is not None and rank is not None else ("exact_only" if exact is not None else "rank_only")
    return dict(empty,candidate=step,signature=signature,exact=exact,rank=rank,profile=profile,
                original_strong=evidence.get(anchor,{}).get("strong",0))


def initial():
    return {s:dict(observations=0,wins=0,losses=0) for s in ("agreement","exact_only","rank_only")}


def observe(state, result, anchor, witnessed_step):
    chosen=result["candidate"]
    if chosen is None or chosen==anchor:
        return
    cell=state[result["signature"]]
    cell["observations"]+=1
    cell["wins"]+=int(chosen==witnessed_step and anchor!=witnessed_step)
    cell["losses"]+=int(chosen!=witnessed_step and anchor==witnessed_step)


def choose(arm, result, seed_step, same_speaker, agrees_proposer, state, trained):
    if arm not in ARMS:
        raise ValueError("Unknown localization variant")
    step=result["candidate"]
    if arm=="reference" or step is None or (step==seed_step and same_speaker):
        return False
    if arm=="mismatch_only" and same_speaker:
        return False
    if same_speaker and step!=seed_step and result["original_strong"]:
        return False
    p=result["profile"]
    if same_speaker and not (agrees_proposer or p["strong"] or p["count"]>=2):
        return False
    signature=result["signature"]
    accept=signature=="agreement"
    if arm=="single_signal_allowed":
        return True
    if trained and arm in ("full","mismatch_only"):
        cell=state[signature]
        net=cell["wins"]-cell["losses"]
        if abs(net)>=2:
            accept=net>0
    return accept
