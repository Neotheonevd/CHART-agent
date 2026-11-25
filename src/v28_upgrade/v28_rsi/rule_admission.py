"""External development-only rule admission. No model calls or learned judge.

Labels belong only to this host scorer after all candidate predictions are
sealed. The caller supplies a prospectively frozen development gate; evaluation
labels cannot be used. Small development gains do not ensure generalization.
"""
from .core import digest


def scores(predictions,labels):
    if set(predictions)!=set(labels):raise ValueError('All frozen development rows remain in the denominator')
    out={}
    for key,truth in labels.items():
        pred=predictions[key]
        agent=bool(pred and pred.get('agent')==truth['agent'])
        step=bool(pred and str(pred.get('step'))==str(truth['step']))
        out[key]={'agent':agent,'step':step,'joint':agent and step,'valid':pred is not None}
    return out


def assess(parent,candidate,labels,*,frozen_gate_ids,prediction_seal):
    if set(labels)!=set(frozen_gate_ids):raise ValueError('Only the frozen development gate is eligible')
    expected=digest({'parent':parent,'candidate':candidate})
    if expected!=prediction_seal:raise ValueError('Candidate predictions must be sealed before scoring')
    before,after=scores(parent,labels),scores(candidate,labels)
    counts=lambda rows:{m:sum(r[m] for r in rows.values()) for m in ('agent','step','joint','valid')}
    a,b=counts(before),counts(after)
    regressions=[k for k in labels if before[k]['joint'] and not after[k]['joint']]
    accepted=(a['valid']==len(labels) and b['valid']==len(labels)
        and b['joint']>a['joint'] and not regressions
        and all(b[m]>=a[m] for m in ('agent','step','valid')))
    return {'promoted':accepted,'parent':a,'candidate':b,'joint_regressions':regressions,
        'denominator':len(labels),'prediction_seal':prediction_seal,
        'criterion':'all gate requests valid; strict joint gain, no previous joint success lost, agent/step nondecreasing',
        'limitation':'Development admission only, no guaranteed held-out gain'}


def rule_ids(policy,target):
    data=policy.export()
    return [r['id'] for r in data['lessons'][target]+data['corrections'][target]]


def extend_selection(parent,child,selection,targets):
    result={k:list(v) for k,v in selection.items()}
    for target in targets:
        old=set(rule_ids(parent,target))
        result[target]=sorted(set(result.get(target,[]))|{r for r in rule_ids(child,target) if r not in old})
    return result
