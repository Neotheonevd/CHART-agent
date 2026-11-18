"""Register a blind coordinate only when the action in its rationale distinguishes it from rivals."""
import re

from . import action_transfers as transfers, independent_nomination as nom, responsibility_location as location
from . import who_retrospective_sources as retrospective


MODES=('contrastive','without_rebinding','without_distinction','adjacent_only','external','blind_parent','native')


def discriminates(public,cards,chosen,rivals,reason):
    stop=location.names_stop({x['recorded_speaker'] for x in cards.values()})
    excluded=retrospective.terms(public['question'])|retrospective.terms(public['reference_task_answer'])|stop
    query=retrospective.terms(reason)-excluded
    text=public['history'][chosen]['content']
    support=query & retrospective.terms(text)
    evidence=[]
    for other in sorted(set(rivals)-{chosen}):
        unique=support-retrospective.terms(public['history'][other]['content'])
        if not (len(unique)>=2 or any(retrospective.symbolic(k) for k in unique)):
            return None
        terms=sorted(unique,key=lambda k:(not retrospective.symbolic(k),-len(k),k))[:2]
        spans=[]
        for term in terms:
            m=next(m for m in retrospective.TOKEN.finditer(text) if m[0].casefold()==term)
            spans.append(retrospective.locator(public['history'],chosen,*m.span()))
        evidence.append(dict(rival=other,source_terms=spans))
    return evidence or None


def proposal(public,cards,parsed,reason):
    if not parsed:
        return None
    raw=parsed.get('predicted_step');actor=parsed.get('predicted_agent')
    if not isinstance(raw,str) or not re.fullmatch(r'[0-9]{1,9}',raw):
        return None
    anchor=int(raw)
    if not actor or not any(c['recorded_speaker']==actor for c in cards.values()):
        return None
    direct=nom.register(parsed,cards)
    if direct:
        return (direct,'exact_coordinate',anchor)
    history=[dict(speaker=cards[i]['recorded_speaker'],content=v['content']) for i,v in enumerate(public['history'])]
    found=location.locate(history,anchor,actor,reason)
    candidate=found['candidate']
    if candidate is None or cards[candidate]['recorded_speaker']!=actor:
        return None
    strongly_quoted=(found['signature']=='exact_only' and (found.get('profile') or {}).get('strong',0)>0)
    if found['signature']!='agreement' and not strongly_quoted:
        return None
    return (dict(agent=actor,step=candidate),'rebound_'+found['signature'],anchor)


def review(public,cards,raw_text,parsed,native,pairs,old_vote,old_decision):
    claim=transfers.diagnostic(nom.rationale(raw_text))[0]
    form=proposal(public,cards,parsed,claim)
    outcomes={m:native for m in MODES};outcomes['blind_parent']=old_decision
    if not form:
        return outcomes,None
    coord,kind,anchor=form;step=coord['step'];local={p[k] for p in pairs for k in ('origin','reporter')}
    rivals=set(local)
    if native:rivals.add(native['step'])
    if anchor in cards:rivals.add(anchor)
    if kind.startswith('rebound'):
        rivals.update(i for i,v in cards.items() if v['recorded_speaker']==coord['agent'])
    proofs=discriminates(public,cards,step,rivals,claim)
    witness=nom.witness(public['history'][step]['content'],claim)
    citation=retrospective.locator(public['history'],step,witness['start'],witness['end']) if witness else None
    confirmed=bool(proofs and (citation or kind=='rebound_agreement'))
    local_ok=step in local
    if confirmed:
        outcomes['external']=coord
        if local_ok:
            outcomes['contrastive']=coord
            if kind=='exact_coordinate':outcomes['without_rebinding']=coord
            if kind=='exact_coordinate' or abs(anchor-step)==1:outcomes['adjacent_only']=coord
    if local_ok and (citation or kind=='rebound_agreement' or (old_vote and old_vote['action'] and old_vote['coord']==coord)):
        outcomes['without_distinction']=coord
    return outcomes,dict(coordinate=coord,raw_step=anchor,kind=kind,source=citation,rival_contrasts=proofs,
                         distinguished=confirmed,within_local_pair=local_ok)
