"""Require a learned review change to survive removal of any one public task family."""
from collections import Counter,defaultdict
from itertools import combinations
from . import who_review_experience as native

CONTEXTS=native.CONTEXTS
ZERO=(0,)*(2*len(CONTEXTS))
RULES=('native','stable_planner','stable_component','stable_both')


def contribution(row):
    """Net votes for changing the default reviewer and for suppressing a proposed switch."""
    result=list(ZERO)
    group=row.get('context')
    witness=row.get('witness')
    if group not in CONTEXTS or witness is None:
        return ZERO
    i=CONTEXTS.index(group)*2
    standard=native.default_head(group)
    other='direct' if standard=='facts' else 'facts'
    heads=row['head_decisions']
    if heads[standard]!=heads[other]:
        result[i]=int(heads[other]==witness)-int(heads[standard]==witness)
    if row['candidate'] in heads.values():
        result[i+1]=int(witness==row['incumbent'])-int(witness==row['candidate'])
    return tuple(result)


def plus(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def max_each(a,b):
    return tuple(max(x,y) for x,y in zip(a,b,strict=True))


def state_key(net,biggest,rule):
    if rule not in RULES:
        raise ValueError('Unknown experience stability policy')
    stable=(rule in ('stable_planner','stable_both'),rule in ('stable_component','stable_both'))
    return ''.join('1' if total-(largest if stable[i%2] else 0)>=2 else '0'
                   for i,(total,largest) in enumerate(zip(net,biggest,strict=True)))


def state_from_key(key):
    if len(key)!=len(ZERO) or set(key)-{'0','1'}:
        raise ValueError('Invalid memory state')
    out={}
    for i,context in enumerate(CONTEXTS):
        default=native.default_head(context)
        alternate='direct' if default=='facts' else 'facts'
        out[context]=dict(head=alternate if key[2*i]=='1' else default,hold_switch=key[2*i+1]=='1')
    return out


def fit(examples,question_for,rule='stable_both'):
    votes=defaultdict(lambda:ZERO)
    for item in examples:
        group=question_for[item['case']]
        votes[group]=plus(votes[group],contribution(item))
    total,biggest=ZERO,ZERO
    for v in votes.values():
        total=plus(total,v)
        biggest=max_each(biggest,v)
    return state_from_key(state_key(total,biggest,rule))


def exact_distribution(examples,metadata,auto_count,hand_count,keep_families):
    """Integer multiplicities for all size- and format-matched calibration subsets."""
    groups=defaultdict(list)
    for item in examples:
        family,team=metadata[item['case']]
        if team not in ('Algorithm-Generated','Hand-Crafted'):
            raise ValueError('Unknown team format')
        groups[family].append((team,contribution(item)))
    population=Counter({(0,0,ZERO,ZERO):1})
    for members in groups.values():
        modes=Counter()
        sizes=(0,len(members)) if keep_families else range(len(members)+1)
        for size in sizes:
            for selected in combinations(members,size):
                auto=sum(g=='Algorithm-Generated' for g,_ in selected);vote=ZERO
                for _,part in selected:
                    vote=plus(vote,part)
                modes[(auto,len(selected)-auto,vote)]+=1
        next_states=Counter()
        for (before_a,before_h,net,max_vote),ways in population.items():
            for (more_a,more_h,v),weight in modes.items():
                new_a,new_h=before_a+more_a,before_h+more_h
                if new_a<=auto_count and new_h<=hand_count:
                    key=(new_a,new_h,plus(net,v),max_each(max_vote,v))
                    next_states[key]+=ways*weight
        population=next_states
    distributions={rule:Counter() for rule in RULES}
    for (na,nh,net,largest),ways in population.items():
        if (na,nh)==(auto_count,hand_count):
            for rule,out in distributions.items():
                out[state_key(net,largest,rule)]+=ways
    return {name:dict(sorted(counts.items())) for name,counts in distributions.items()}
