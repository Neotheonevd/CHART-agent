"""Retrieve a previously diagnosed operation and bind it to an independently observed step."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from math import log
import re

from . import action_transfers as transfers
from . import responsibility_location as locations
from . import who_retrospective_sources as source


TOKEN = re.compile(r'[a-zA-Z][a-zA-Z0-9_-]*|\d+(?:\.\d+)?')
STOP = source.STOP | locations.STOP | set(
    'please following given will provide return using used including example first last confirm must specific '
    'step steps source answer problem program print code input output according details stated '
    'agent expert manager assistant information search webpage page file available action computer '
    'name required need check question task necessary approach proceed response actual values'.split())
OPERATIONS = {k:re.compile(v,re.I) for k,v in {
    'search': r'\b(?:search\w*|quer(?:y|ies|ied)|find|look up|look for|lookup)\b',
    'visit': r'\b(?:click\w*|visit\w*|navigat\w*|open\w*|download\w*|access\w*)\b',
    'extract': r'\b(?:extract\w*|pars\w*|filter\w*|select\w*|locat\w*|read\w*|obtain\w*|collect\w*)\b',
    'compute': r'\b(?:calculat\w*|comput\w*|compar\w*|convert\w*|count\w*|sum|mean|percent\w*|round\w*)\b',
    'verify': r'\b(?:verif\w*|confirm\w*|check\w*|validat\w*|cross.check\w*)\b',
    'conclude': r'\b(?:answer|result|conclud\w*|therefore|consequent\w*|final\w*|indicat\w*)\b',
}.items()}
NOISE = re.compile(r'^(?:Next speaker\b|TERMINATE\b|You are given\b|Your task\b|You may need\b|'
                   r'You are a helpful\b|Address:\s*https?://|Title:\s|Viewport position|\x60{3}\s*$)',re.I)
SPLIT = re.compile(r'\n+|(?<=[.!?])\s+(?=[A-Z])')
NONAUTHORS = {'human','user','system','tool','Computer_terminal'}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def family(public):
    # Preserve operators, punctuation, named entities and every byte of the supplied answer.
    return digest(json.dumps([public['question'],public['reference_task_answer']],ensure_ascii=False,separators=(',',':')))


def words(text):
    return [m[0].casefold() for m in TOKEN.finditer(text) if len(m[0])>=2 and m[0].casefold() not in STOP]


def operations(text):
    return frozenset(k for k,rule in OPERATIONS.items() if rule.search(text))


@dataclass(frozen=True)
class Window:
    step: int
    start: int
    end: int
    terms: frozenset
    pairs: frozenset
    ops: frozenset


def window(step,start,body):
    terms=words(body)
    return Window(step,start,start+len(body),frozenset(terms),frozenset(zip(terms,terms[1:])),operations(body))


def pieces(text,start,end):
    """Retain short spans that can be registered verbatim with the native attribution judge."""
    left=start
    for boundary in [*SPLIT.finditer(text,start,end),None]:
        right=boundary.start() if boundary else end
        while left<right:
            while left<right and text[left].isspace():
                left+=1
            cut=min(left+205,right)
            if cut<right:
                split=text.rfind(' ',left+100,cut)
                if split>=0:
                    cut=split
            if cut-left>=12:
                yield left,cut
            left=cut
            if left<right and text[left].isspace():
                left+=1
        if boundary:
            left=boundary.end()


def event_windows(history,step):
    event=history[step]
    who=transfers.speaker(event)
    text=event['content']
    if who in NONAUTHORS or 'termination condition' in who or text.strip().casefold() in ('terminate','done'):
        return []
    begin,end=0,len(text)
    if who==transfers.THOUGHT and text.startswith(transfers.LEDGER):
        link=transfers.planner_transfer(history,step)
        if not link:
            return []
        begin,end=link.span
    elif who in ('WebSurfer','FileSurfer'):
        # Displayed tool or browser documents are not actions spoken by the agent.
        after=re.search(r'(?im)^\s*(?:Address:\s*https?://|Viewport position|Title:\s)',text)
        if after:
            end=after.start()
    units=[]
    for l,r in pieces(text,begin,end):
        literal=text[l:r]
        if NOISE.match(literal):
            continue
        item=window(step,l,literal)
        if item.terms:
            units.append(item)
    if len(units)>12:
        units=units[:4]+units[-4:]+sorted(units[4:-4],key=lambda w:(-len(w.ops),-len(w.terms),w.start))[:4]
    return sorted(units,key=lambda w:w.start)


class Trace:
    def __init__(self,public,cards):
        self.history=public['history']
        self.cards=cards
        self.family=family(public)
        self.question=frozenset(words(public['question']))
        self.fixed=self.question | set(words(public['reference_task_answer']))
        self.units={i:u for i in range(len(self.history)) if (u:=event_windows(self.history,i))}
        self.frequency=Counter()
        for items in self.units.values():
            self.frequency.update(set().union(*(v.terms for v in items)))
        self.idf={w:log(1+(len(self.units)-n+.5)/(n+.5)) for w,n in self.frequency.items()}

    def cite(self,item):
        return source.locator(self.history,item.step,item.start,item.end)

    def coord(self,step):
        return dict(step=step,agent=self.cards[step]['recorded_speaker'])


def query_cell(reason):
    return window(-1,0,locations.lead(reason or ''))


def similarity(target,item,cue,exclude):
    terms=(item.terms & cue.terms)-exclude
    if not terms:
        return None
    dominant=sorted(terms,key=lambda w:(-target.idf[w],w))[:6]
    full_pairs={ab for ab in (item.pairs & cue.pairs) if ab[0] not in exclude and ab[1] not in exclude}
    signals={t for t in terms if target.frequency[t] <= max(1,len(target.units)//3)}
    special=any(bool(re.search(r'\d|_',w)) and len(w)>=3 for w in signals)
    shared_ops=item.ops & cue.ops
    strength=sum(target.idf[t] for t in dominant) + 1.5*min(3,len(full_pairs)) + .6*min(2,len(shared_ops))
    return dict(score=round(strength,6),distinct=len(signals),phrase=bool(full_pairs),typed=special,
                terms=len(terms),operations=sorted(shared_ops))


@dataclass(frozen=True)
class Choice:
    current: Window
    past: Window
    proof: dict


def ranked(target,cues,excluded,allowed=None):
    rows=[]
    for step,units in target.units.items():
        if allowed is not None and step not in allowed:
            continue
        best=None
        for w in units:
            for c in cues:
                proof=similarity(target,w,c,excluded)
                if not proof:
                    continue
                v=Choice(w,c,proof)
                if best is None or order(v)<order(best):
                    best=v
        if best:
            rows.append(best)
    return sorted(rows,key=order)


def order(row):
    p=row.proof
    return (-p['score'],-p['distinct'],-p['phrase'],row.current.step,row.current.start,row.past.start)


def distinctive(rows):
    if not rows:
        return False
    p=rows[0].proof
    enough=p['distinct']>=2 or (p['distinct']>=1 and (p['typed'] or p['phrase']))
    clear=len(rows)==1 or p['score']>=1.20*rows[1].proof['score']
    return enough and clear


def source_windows(trace,decision,seed):
    if decision is None or decision['step'] not in trace.cards or trace.coord(decision['step'])!=decision:
        return []
    items=trace.units.get(decision['step'],[])
    if not items or not seed or (seed['agent'],seed['step'])!=(decision['agent'],decision['step']):
        return items
    reason=query_cell(seed['reason'])
    def relevance(w):
        match=similarity(trace,w,reason,trace.fixed)
        return -(match['score'] if match else 0),w.start
    return sorted(items,key=relevance)[:6]


def local(trace,seed,only_actor=False):
    if not seed:
        return []
    allowed={step for step in trace.units if trace.coord(step)['agent']==seed['agent']} if only_actor else None
    return ranked(trace,[query_cell(seed['reason'])],trace.fixed,allowed)


def align(target,past,cues,mask=True):
    return ranked(target,cues,target.fixed | past.fixed if mask else set())


def public_choices(target,past,rows):
    return [dict(decision=target.coord(r.current.step),current=target.cite(r.current),donor=past.cite(r.past) if past else None,
                 proof=r.proof) for r in rows[:3]]


def accept(paired,recipient,mode):
    if not paired:
        return False
    if mode=='top':
        return True
    if not distinctive(paired):
        return False
    if mode=='source_only':
        return True
    if not paired[0].proof['operations']:
        return False
    return distinctive(recipient) and recipient[0].current.step==paired[0].current.step
