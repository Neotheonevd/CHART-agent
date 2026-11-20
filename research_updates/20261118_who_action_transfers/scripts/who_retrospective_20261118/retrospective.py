"""Augment the complete pre-budgeted CoREx with physically cited correction candidates."""
from collections import Counter
from contextlib import ExitStack,closing
from pathlib import Path
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_cohort_allocation_20261118'))
import cohort_trial as previous
from selective_worktree_rules import who_retrospective_sources as policy

a,s=previous.a,previous.s


def admitted_seed(db,row,public,expected):
    slot=db.execute("SELECT key,checksum,raw,status FROM slots WHERE case_key=? AND ordinal=0 AND stage='seed'",(row['case'],)).fetchone()
    request=a.io.Request.build('seed',a.io.public_messages(public,row['group'],'seed'))
    if not slot or slot[3]!='complete' or slot[:2]!=(request.key,expected['response']):
        raise a.io.UnresolvedExchange('No completed receipt for this public input')
    # Decode the already returned bytes with the original response parser; the provider is not called here.
    reply=a.io.Session(lambda n,q:slot[2]).ask(request)
    assert reply.charge==expected
    return a.e.executable_seed(reply,public)


def check_citations(public,edges):
    h=public['history']
    def read(ref):
        i,l,r=ref['step'],ref['start'],ref['end']
        val=h[i]['content'][l:r]
        assert policy.locator(h,i,l,r)==ref
        return val
    for edge in edges:
        left,right=edge['origin'],edge['challenge']
        assert left['step']<right['step']
        read(left);read(right)
        if edge['terminal']:
            assert edge['terminal']['step']>right['step']
            read(edge['terminal'])
        for pair in edge['material']:
            for name,outer in [('origin',left),('challenge',right)]:
                inner=pair[name]
                assert inner['step']==outer['step'] and outer['start']<=inner['start']<inner['end']<=outer['end']
            assert read(pair['origin']).casefold()==read(pair['challenge']).casefold()


def one(public,seed,base):
    a.e.native.reject_gold(public)
    a.e.native.reject_gold(seed)
    cards=a.b.registry(public)
    edges=policy.sources(public,cards,seed)
    check_citations(public,edges)
    results={arm:policy.compete(edges,cards,base,arm) for arm in policy.ARMS}
    for x in results.values():
        assert all(a.b.policy.bound(c,cards) for c in x['nominees'])
        assert x['decision']==base or a.b.policy.bound(x['decision'],cards)
    chosen={v['chosen'] for v in results.values() if v['chosen'] is not None}
    top_steps={c['step'] for v in results.values() for c in v['nominees']}
    for step in top_steps:
        _,i=max((edge['grade'], -j) for j,edge in enumerate(edges) if edge['origin']['step']==step)
        chosen.add(-i)
    selected=sorted(chosen)
    kept={idx:i for i,idx in enumerate(selected)}
    for v in results.values():
        v['chosen']=kept.get(v['chosen'])
    proof=dict(graph_sha256=a.e.core.digest(edges),edge_count=len(edges),
               by_kind=dict(Counter(e['kind'] for e in edges)),by_continuation=dict(Counter(e['continuation'] for e in edges)),
               cited_edges=[edges[i] for i in selected])
    return results,proof


def execute(rows,publics,exchange_by_case,folder,limits,parent_binding):
    base,schedule=a.execute('online',rows,publics,exchange_by_case,folder,limits,work_identity=parent_binding)
    results=[]
    with ExitStack() as stack:
        books={p:stack.enter_context(closing(sqlite3.connect((folder/(p+'.sqlite')).as_uri()+'?mode=ro',uri=True))) for p in schedule}
        for row in rows:
            case=row['case'];public=publics[case];origin=base[case]
            seed=admitted_seed(books[row['phase']],row,public,origin['charges'][0])
            outputs,proof=one(public,seed,origin['decision'])
            results.append(dict(case=case,group=row['group'],phase=row['phase'],base=origin['decision'],arms=outputs,
                charges=origin['charges'],proof=proof,public_sha256=row['public_sha256']))
    return results,schedule,base
