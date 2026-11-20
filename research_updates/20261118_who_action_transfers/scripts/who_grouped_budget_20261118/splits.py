"""Assign complete exact-question families to fixed-size, team-stratified calibration sets."""
from collections import Counter, defaultdict
from hashlib import sha256

GROUPS=('Algorithm-Generated','Hand-Crafted')
DESIGNS=('original','closest','hash_a','hash_b')


def grouped(rows,design):
    if design not in DESIGNS:
        raise ValueError('Unknown partition')
    if design=='original':
        return {r['case']:r['phase'] for r in rows}
    families=defaultdict(list)
    counts=Counter()
    for r in rows:
        families[r['family']].append(r)
        if r['phase']=='calibration':
            counts[r['group']]+=1
    limit=tuple(counts[g] for g in GROUPS)
    # Each state retains the best public-data-only cost and the selected whole families.
    solutions={(0,0):(0,0,())}
    for key,members in sorted(families.items()):
        weight=tuple(sum(r['group']==g for r in members) for g in GROUPS)
        delta=sum(1 if r['phase']=='evaluation' else -1 for r in members) if design=='closest' else 0
        order=int.from_bytes(sha256((design+'|'+key).encode()).digest()[:8],'big')
        priority=(order-2**63)*len(members)
        options=dict(solutions)
        for (x,y),(moves,rank,selected) in solutions.items():
            size=(x+weight[0],y+weight[1])
            if size[0]>limit[0] or size[1]>limit[1]:
                continue
            choice=(moves+delta,rank+priority,(*selected,key))
            if size not in options or choice<options[size]:
                options[size]=choice
        solutions=options
    if limit not in solutions:
        raise ValueError('No whole-question partition satisfies both team quotas')
    picked=set(solutions[limit][2])
    assignment={r['case']:('calibration' if r['family'] in picked else 'evaluation') for r in rows}
    assert Counter(r['group'] for r in rows if assignment[r['case']]=='calibration')==counts
    assert all(len({assignment[r['case']] for r in values})==1 for values in families.values())
    return assignment
