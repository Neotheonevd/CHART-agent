"""Bind an explicit rejection of an earlier factual claim to its authored value and outcome."""
from collections import defaultdict
from datetime import date
import re

from . import who_retrospective_sources as evidence


MONTHS='january february march april may june july august september october november december'.split()
MONTH='(?:'+'|'.join(sorted([*MONTHS,*(s[:3] for s in MONTHS)],key=len,reverse=True))+r')\.?'
DAY=r'(\d{1,2})(?:st|nd|rd|th)?'
DATE1=re.compile(r'\b('+MONTH+r')\s+'+DAY+r',?\s+(\d{4})\b',re.I)
DATE2=re.compile(r'\b'+DAY+r'\s+('+MONTH+r')\s*,?\s*(\d{4})\b',re.I)
ISO=re.compile(r'(?<!\d)(\d{4})-(\d\d)-(\d\d)(?!\d)')
NUMBER=re.compile(r'(?<!\w)(?:[$£€]\s*\d[\d,.]*|\d+(?:\.\d+)?\s*(?:%|percent|km|kg|miles|hours|minutes|seconds)\b|\d+(?:\.\d+)?%)(?!\w)',re.I)
CODE=re.compile(r'(?<!\w)(?=[A-Za-z0-9_.-]*[A-Za-z])(?=[A-Za-z0-9_.-]*\d)[A-Za-z0-9_][A-Za-z0-9_.-]{2,}(?!\w)')
QUOTE=re.compile(r'["“‘\x60]([^"”’\x60\n]{3,90})["”’\x60]')
PRIOR=re.compile(r'\b(?:earlier|initial(?:ly)?|previous(?:ly)?|prior|original(?:ly)?|first|formerly|original claim|my (?:own )?(?:claim|statement|estimate|assumption))\b',re.I)
CLAIM=re.compile(r'\b(?:claim\w*|stat(?:ed|ement)|assert\w*|answer|assum\w*|conclu\w*|report\w*|estimat\w*|interpret\w*|suggest\w*|said|belie\w*|identif\w*|calculat\w*|value|finding|date|amount)\b',re.I)
REJECT=re.compile(r'\b(?:contradict\w*|refut\w*|disprov\w*|invalidat\w*|retract\w*|incorrect|inaccurate|wrong|mistaken|inconsistent with|does not (?:match|support)|did not (?:match|support))\b',re.I)
UNCERTAIN=re.compile(r'\b(?:if|might|potentially|could|may|possibly)\b.{0,48}\b(?:incorrect|wrong|contradict|inconsistent)|\b(?:not|never|no evidence (?:that|of))\s+(?:actually\s+)?(?:incorrect|wrong|inconsistent|contradict\w*)',re.I)
PROSPECTIVE=re.compile(r'\b(?:will|let us|let\x27s|we need to|we should|whether|need to (?:check|verify|find)|try to|please (?:check|verify))\b',re.I)
DECLARATIVE=re.compile(r'\b(?:is|are|was|were|found|shows?|indicat\w*|conclud\w*|determined|gave|returned|correspond\w*|equals?|dated|occurred|happened|published|amounted|total(?:ed|led)|submitted|selected|recorded|identified|calculated)\b|\s=\s',re.I)
REVISION=re.compile(r';\s*|,\s*(?:but|whereas|instead|actually|in fact)\b|\b(?:the (?:actual|corrected|revised|correct) (?:date|value|answer|amount|identifier) (?:is|was))\b',re.I)
MODES=('terminal_rejection','with_graph_fallback','without_terminal','first_origin','without_source_assertion','without_repair_check','reporter','reference82')


def values(text):
    marks={}
    occupied=[]
    for pattern in (DATE1,DATE2,ISO):
        for m in pattern.finditer(text):
            try:
                if pattern==ISO:y,mo,d=map(int,m.groups())
                else:
                    mo,day,year=m.groups() if pattern==DATE1 else (m[2],m[1],m[3])
                    y,d=int(year),int(day);mo=next(i for i,v in enumerate(MONTHS,1) if v.startswith(mo.lower().rstrip('.')))
                key=('date',date(y,mo,d).isoformat())
            except (ValueError,StopIteration):continue
            marks.setdefault(key,m.span());occupied.append(m.span())
    for kind,pattern in [('quantity',NUMBER),('identifier',CODE),('quoted',QUOTE)]:
        for m in pattern.finditer(text):
            l,r=m.span(1) if kind=='quoted' else m.span()
            while r>l and text[r-1] in '.,;':r-=1
            if r<=l or any(l>=a and r<=b for a,b in occupied):continue
            z=text[l:r].casefold().strip()
            if kind=='quoted' and not (evidence.symbolic(z) or len(evidence.terms(z))>=2):continue
            key=('quantity',re.sub(r'\s+','',z).replace('percent','%')) if kind=='quantity' else (kind,' '.join(z.split()))
            marks.setdefault(key,(l,r));occupied.append((l,r))
    return marks


def rejected(text):
    if evidence.NOISE.search(text) or UNCERTAIN.search(text) or '?' in text:
        return False
    negative,prior=REJECT.search(text),PRIOR.search(text)
    return bool(negative and prior and CLAIM.search(text) and abs(negative.start()-prior.start())<=100)


def source_assertion(text):
    declarative=DECLARATIVE.search(text) or re.match(r'^\s*(?:final answer|answer|total|result)\s*[:=]',text,re.I)
    return bool(declarative and not (PROSPECTIVE.search(text) or REJECT.search(text) or '?' in text or evidence.NOISE.search(text)))


def final_single_value(text):
    extracted=values(text)
    if len(extracted)!=1:return None
    key,(l,r)=next(iter(extracted.items()))
    rest=text[:l]+' '+text[r:]
    return key if not re.search(r'[\w\d]',re.sub(r'\b(?:final|answer|is|the|on|approximately)\b','',rest,flags=re.I)) else None


def build(public):
    history=public['history'];index=defaultdict(list);items=[]
    active=[i for i,e in enumerate(history) if evidence.is_authored(e) and e['content'].strip() and e['content'].strip().casefold().rstrip('.!') not in ('terminate','done','thank you')]
    if not active:return []
    final=active[-1];reference=final_single_value(public['reference_task_answer'])
    by_step={}
    for step in active:
        raw=history[step]['content'];by_step[step]=[]
        passages=list(evidence.passages(step,raw))
        if not passages and values(raw):passages=[evidence.window(step,raw,0,len(raw))]
        for w in passages:
            text=raw[w.start:w.end]
            if evidence.NOISE.search(text):continue
            marks=values(text);by_step[step].append((w,text,marks))
            for key,(l,r) in marks.items():
                index[key].append((w,source_assertion(text),evidence.locator(history,step,w.start+l,w.start+r)))
    for challenger in active:
        for w,text,marks in by_step[challenger]:
            if not marks or not rejected(text):continue
            reject=REJECT.search(text)
            split=REVISION.search(text,reject.end())
            for key,(l,r) in marks.items():
                # An asserted earlier value and the negative claim must occur in the same displayed clause.
                if abs(l-reject.start())>156 or (split and l>=split.start()):continue
                earlier=[(v,p,ref) for v,p,ref in index[key] if v.step<challenger]
                if not earlier:continue
                terminal_ref=evidence.locator(history,challenger,w.start,w.end) if challenger==final else None
                changed_values={v for v,(left,_) in marks.items() if split and left>=split.end() and v[0]==key[0] and v!=key}
                reference_used=challenger==final and changed_values=={reference}
                for later in active:
                    if later<challenger:continue
                    for outcome,statement,facts in by_step[later]:
                        if later==challenger and outcome.start<=w.start:continue
                        if not (source_assertion(statement) or final_single_value(statement)):continue
                        substitutes={v for v in facts if v[0]==key[0] and v!=key}
                        if later==challenger:changed_values.update(substitutes)
                        if later==final and key not in facts:
                            if changed_values.intersection(facts):terminal_ref=evidence.locator(history,final,outcome.start,outcome.end)
                            if substitutes=={reference}:reference_used=True
                eligible={};mentions={}
                for src,asserted,ref in earlier:
                    item=dict(action=evidence.locator(history,src.step,src.start,src.end),value=ref)
                    mentions.setdefault(src.step,item)
                    if asserted:eligible.setdefault(src.step,item)
                items.append(dict(challenger=challenger,challenge=evidence.locator(history,challenger,w.start,w.end),
                    rejected_value=evidence.locator(history,challenger,w.start+l,w.start+r),value_kind=key[0],
                    value_identity=evidence.digest(key[0]+'|'+key[1]),assertions=list(eligible.values()),mentions=list(mentions.values()),
                    terminal=terminal_ref,reference_repaired=reference_used))
    return items


def decide(items,cards,base,mode,graph=None):
    if mode not in MODES:raise ValueError('Unknown rejected-claim comparison')
    fallback=graph if mode=='with_graph_fallback' and graph else base
    if mode=='reference82':return dict(decision=base,used=[])
    found={}
    for i,entry in enumerate(items):
        if mode!='without_terminal' and not entry['terminal']:continue
        if mode!='without_repair_check' and entry['reference_repaired']:continue
        citations=entry['mentions'] if mode=='without_source_assertion' else entry['assertions']
        origins={v['action']['step'] for v in citations}
        if not origins or (mode!='first_origin' and len(origins)!=1):continue
        target=entry['challenger'] if mode=='reporter' else min(origins)
        found.setdefault(target,[]).append(i)
    if len(found)!=1:return dict(decision=fallback,used=[])
    step,indices=next(iter(found.items()))
    return dict(decision=dict(step=step,agent=cards[step]['recorded_speaker']),used=indices)
