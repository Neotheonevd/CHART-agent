"""Nominate a preceding authored step from a later corrective statement, with source offsets."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re

from . import action_transfers as transfers
from .outcome_review import COMMON


TOKEN = re.compile(r"[a-zA-Z][a-zA-Z\d_'-]*|\d+(?:[.,]\d+)*(?:%)?")
BREAK = re.compile(r'\n+|(?<=[.!?])\s+(?=[A-Z"(])')
STOP = COMMON | frozenset('a an the this those and or for with without not nor that to of in on by as at but if is are was were be been it its their how do did any has had have no can cannot yes me my myself our we us they them his her she he you i will may might need needs must let lets which when unless each been any example source previous earlier missing issue problem means certain relevant related correct incorrect information still able unable next request tool search result results there available could current currently specific access attempt attempts trying try failed found find further provide provided using use used able unable action step steps detail details user original different initial method continue indicate indicates actually instead rather successful successfully data enough content output answer process suggests seems did most very more also domain agent approach solution identify identified task necessary based work working returned would should done code going given issue new old'.split())
EXPLICIT = re.compile(r"\b(?:incorrect(?:ly)?|mistaken(?:ly)?|mistake(?:s)?|wrong|misinterpret\w*|overlook\w*|misread|retract\w*|inaccurate|contradict\w*|should have|failed to account|missed the|not (?:accurate|correct|valid)|correction|replace[ds]?)\b", re.I)
UNRESOLVED = re.compile(r"\b(?:unable to|cannot|could not|couldn't|still (?:not|unable|missing)|failed to|does not (?:match|contain|include|support)|did not (?:match|contain|include|find)|rather than|instead of)\b", re.I)
SELF = re.compile(r"\b(?:I (?:was wrong|made (?:a|an) mistake|misread|overlooked)|my (?:previous|earlier) (?:claim|statement|assumption|calculation))\b",re.I)
NOISE = re.compile(r'UserWarning|RuntimeWarning|Model mapping may be incorrect|/workspace/\S+\.py:\d+|response\s*=\s*await|^\s*(?:WARNING:|Traceback|SCENARIO\.|Address:|Downloaded page)', re.I)
QUOTED = r'''["'“‘\x60]([^"'“”‘’\x60\n]{2,80})["'”’\x60]'''
REPLACEMENTS = [re.compile(p,re.I) for p in (r'\breplac(?:e|ed|ing)\s+'+QUOTED+r'\s+with\s+'+QUOTED,
                    r'\bnot\s+'+QUOTED+r'\s*[,;]?\s*but(?:\s+rather)?\s+'+QUOTED)]
META = ('(thought)', '(termination condition)')
ARMS = ('grounded','without_seed_support','without_terminal_check','without_local_competition','same_actor','first_source','feedback_owner','reference82')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def locator(history,step,start,end):
    text=history[step]['content']
    if not 0<=start<end<=len(text):
        raise ValueError('Invalid evidence offsets')
    return dict(step=step,start=start,end=end,sha256=digest(text[start:end]))


def terms(text):
    return {m[0].casefold() for m in TOKEN.finditer(text) if valid(m[0])}


def valid(value):
    return (len(value)>=3 or any(ch.isdigit() for ch in value) and len(value)>=2) and value.casefold() not in STOP


def identifier(word):
    return '_' in word or any(c.isdigit() for c in word) and len(word)>=3


def symbolic(word):
    return identifier(word) and any(c.isalpha() for c in word)


@dataclass
class Window:
    step: int
    start: int
    end: int
    words: dict


def window(step,text,l,r):
    words={}
    for m in TOKEN.finditer(text,l,r):
        if valid(m[0]):
            words.setdefault(m[0].casefold(),m.span())
    return Window(step,l,r,words)


def passages(step,text):
    """Offsets always address the unmodified dialogue. Keep long code or web lines bounded."""
    start=0
    for stop in [*BREAK.finditer(text),None]:
        end=stop.start() if stop else len(text)
        while start<end:
            edge=min(start+380,end)
            if edge<end:
                space=text.rfind(' ',start+185,edge)
                if space>=0:
                    edge=space
            if edge-start>=7:
                w=window(step,text,start,edge)
                if w.words:
                    yield w
            start=edge+1 if edge<end and text[edge].isspace() else edge
        start=stop.end() if stop else end


def is_authored(event):
    speaker=transfers.speaker(event)
    return speaker not in ('Computer_terminal','tool','system','user') and not any(k in speaker for k in META)


def ledger_feedback(step,event):
    text=event['content']
    if transfers.speaker(event)!=transfers.THOUGHT or not text.startswith(transfers.LEDGER):
        return []
    result=[]
    try:
        data=json.loads(text[len(transfers.LEDGER):],object_pairs_hook=transfers.unique_object)
        if not isinstance(data,dict):
            return []
        for key,flag in [('is_progress_being_made',False),('is_in_loop',True)]:
            field=data.get(key) or {}
            if not isinstance(field,dict) or field.get('answer') is not flag or not isinstance(field.get('reason'),str):
                continue
            _,offset,_=transfers.member(text,len(transfers.LEDGER),key)
            _,l,r=transfers.member(text,offset,'reason')
            if r-l>4:
                result.append(('observed_stall',window(step,text,l+1,r-1)))
    except (KeyError,ValueError,TypeError,IndexError):
        return []
    return result


def replacement(text):
    for regex in REPLACEMENTS:
        m=regex.search(text)
        if m:
            return m[1].casefold(),m[2].casefold()
    return None


def sources(public,cards,seed):
    history=public['history']
    by_step=[list(passages(i,e['content'])) for i,e in enumerate(history)]
    speakers={i:v['recorded_speaker'] for i,v in cards.items()}
    excluded=terms(public['question']) | terms(public['reference_task_answer']) | {p for s in speakers.values() for p in s.casefold().split('_')}
    feedback=[]
    docfreq=Counter()
    index=defaultdict(list)
    for i,(event,parts) in enumerate(zip(history,by_step,strict=True)):
        feedback.extend(ledger_feedback(i,event))
        if not is_authored(event):
            continue
        for part in parts:
            text=event['content'][part.start:part.end]
            if NOISE.search(text):
                continue
            cue='explicit' if EXPLICIT.search(text) else 'unresolved' if UNRESOLVED.search(text) else None
            if cue:
                feedback.append((cue,part))
            for w in part.words:
                index[w].append(part)
        docfreq.update({w for p in parts for w in p.words})
    n=max(1,sum(is_authored(e) for e in history))
    bias=terms((seed or {}).get('reason',''))-excluded
    terminal=next((i for i in reversed(range(len(history))) if is_authored(history[i]) and by_step[i]),None)
    edges={}
    for cue,f in feedback:
        words={w for w in f.words if w not in excluded and (symbolic(w) or docfreq[w]<=max(3,n//2))}
        if not words:
            continue
        ftext=history[f.step]['content'][f.start:f.end]
        switch=replacement(ftext)
        self_correction=bool(SELF.search(ftext))
        matches={}
        for term in sorted(words):
            for p in index[term]:
                if p.step>=f.step or (self_correction and speakers[p.step]!=speakers[f.step]):
                    continue
                ident=(p.step,p.start)
                if ident not in matches:
                    matches[ident]=(p,[])
                matches[ident][1].append(term)
        for p,common in matches.values():
            rare=[w for w in common if symbolic(w) or docfreq[w]<=max(3,n//4)]
            if not rare or (len(common)<2 and not any(identifier(w) for w in rare)):
                continue
            original=history[p.step]['content'][p.start:p.end].casefold()
            if switch and (switch[0] not in original or switch[1] in original):
                continue
            keys=sorted(rare,key=lambda w:(not identifier(w),docfreq[w],-len(w),w))[:4]
            material=any(identifier(w) for w in keys) or len(keys)>=2
            if not material:
                continue
            actor=speakers[p.step]
            name=actor.casefold().replace('_',' ')
            addressed=self_correction or len(name)>=4 and name in ftext.casefold().replace('_',' ')
            support=sorted(bias.intersection(common))
            mention=any(identifier(w) for w in support) or len(support)>=2
            witness=None
            continuation='unobserved'
            if terminal is not None and terminal>f.step:
                for t in by_step[terminal]:
                    last=history[t.step]['content'][t.start:t.end].casefold()
                    if NOISE.search(last):
                        continue
                    if switch and switch[1] in last and switch[0] not in last:
                        continuation='replacement_used'
                        witness=locator(history,t.step,t.start,t.end)
                        break
                    if switch and switch[0] in last and switch[1] in last:
                        continuation='mixed'
                        witness=locator(history,t.step,t.start,t.end)
                        break
                    shared=[w for w in keys if w in t.words]
                    persists=(switch[0] in last if switch else len(shared)>=2 or any(identifier(w) for w in shared))
                    if persists and not (EXPLICIT.search(last) or UNRESOLVED.search(last)):
                        continuation='source_reused'
                        witness=locator(history,t.step,t.start,t.end)
            grade=3*int(addressed)+2*int(bool(switch))+2*int(cue=='explicit')+int(cue=='observed_stall')+min(4,len(rare))+int(any(identifier(w) for w in rare))
            link=dict(origin=locator(history,p.step,p.start,p.end),challenge=locator(history,f.step,f.start,f.end),
                terminal=witness,kind=cue,continuation=continuation,exact_replacement=bool(switch),addressed=addressed,
                seed_overlap=mention,grade=grade,material=[dict(origin=locator(history,p.step,*p.words[w]),
                    challenge=locator(history,f.step,*f.words[w])) for w in keys])
            key=(p.step,f.step)
            quality=(grade,mention,continuation=='source_reused',-p.start,-f.start)
            if key not in edges or quality>edges[key][0]:
                edges[key]=(quality,link)
    return [v[1] for _,v in sorted(edges.items())]


def compete(edges,cards,incumbent,arm='grounded'):
    if arm not in ARMS:
        raise ValueError('Unknown retrospective condition')
    if arm=='reference82':
        return dict(decision=incumbent,status='retained',nominees=[],chosen=None)
    ranks={}
    for i,edge in enumerate(edges):
        origin=edge['origin']['step']
        if arm=='same_actor' and incumbent and cards[origin]['recorded_speaker']!=incumbent['agent']:
            continue
        if arm!='without_terminal_check' and edge['continuation'] in ('replacement_used','mixed'):
            continue
        witnessed=edge['continuation']=='source_reused' and arm!='without_terminal_check'
        cited=edge['seed_overlap'] and arm!='without_seed_support'
        score=edge['grade']+2*int(witnessed)+2*int(cited)
        accepted=bool(witnessed or cited and (edge['addressed'] or edge['kind']=='explicit') or edge['exact_replacement'] and edge['addressed'])
        if arm in ('without_local_competition','first_source','feedback_owner'):
            accepted=True
        key=(score,int(accepted),-edge['challenge']['step'],-i)
        if origin not in ranks or key>ranks[origin][0]:
            ranks[origin]=(key,i,accepted)
    ordered=sorted(ranks,key=lambda st:(-ranks[st][0][0],st))
    nominees=[dict(agent=cards[st]['recorded_speaker'],step=st) for st in ordered[:3]]
    result=dict(decision=incumbent,status='retained',nominees=nominees,chosen=None)
    if not ordered:
        return result
    best=min(ordered) if arm=='first_source' else ordered[0]
    (rank,edge_idx,admit)=ranks[best]
    if arm not in ('without_local_competition','first_source','feedback_owner'):
        second=max((ranks[i][0][0] for i in ordered if i!=best),default=0)
        if not admit or rank[0]-second<2:
            return result
    edge=edges[edge_idx]
    selected=edge['challenge']['step'] if arm=='feedback_owner' else best
    return dict(decision=dict(agent=cards[selected]['recorded_speaker'],step=selected),
                status='admitted',nominees=nominees,chosen=edge_idx)
