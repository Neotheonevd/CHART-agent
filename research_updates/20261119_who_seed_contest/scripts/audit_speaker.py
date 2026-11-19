"""Isolate the first-decision effect of separating a recorded speaker's identity and event type."""
import argparse
from contextlib import closing
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sqlite3
import sys

from speaker_alias import contest
from verify_release import effects,grade,require

GRAPH_CELLS=('A_graph','B_graph','C_graph','D_graph')
CODE=(Path(__file__),Path(__file__).with_name('speaker_alias.py'))


def runtime():
    global x,norm_name
    spec=spec_from_file_location('first_pass_experiment',Path(__file__).with_name('trial.py'))
    x=module_from_spec(spec)
    sys.modules[spec.name]=x
    spec.loader.exec_module(x)
    from v28_rsi._vendor.corex_anchor_v2 import norm_name


def test_cases():
    h=[dict(role='Orchestrator (thought)',content='Chosen date is 1986.'),
       dict(role='Orchestrator (-> Worker)',content='Send the report with year 1986.'),
       dict(role='Worker',content='The reported year is 1986 and fails the final date check.')]
    j=dict(agent='Orchestrator',step=1,quote='Send the report',reason='Relays the instruction.',
           rival=dict(agent='Orchestrator',step=0,quote='Chosen date is 1986',reason='Introduces the error.'),
           outcome=dict(step=2,quote='fails the final date check'),choice='rival',relation='propagation')
    got,aliases=contest(j,h,norm_name)
    assert aliases==['first','rival'] and got['seed']['step']==0 and got['seed']['agent']=='Orchestrator'
    assert got['nodes']['first']['agent']=='Orchestrator (-> Worker)' and got['nodes']['rival']['agent']=='Orchestrator (thought)'
    assert contest(dict(j,agent='Worker'),h,norm_name)[0]['status']=='unbound_first'
    assert contest(dict(j,quote='never occurred'),h,norm_name)[0]['status']=='unbound_first'
    assert contest(dict(j,step=0),h,norm_name)[0]['status']=='unbound_first'
    repeated=[dict(h[0],content='Chosen date is 1986. Chosen date is 1986.'),*h[1:]]
    assert contest(j,repeated,norm_name)[0]['status']=='unbound_rival'
    assert contest(dict(j,outcome=dict(step=2,quote='invented endpoint')),h,norm_name)[0]['status']=='unbound_outcome'
    assert contest(dict(j,relation='replacement'),h,norm_name)[0]['status']=='contradictory_order'


def plan():
    x.checked()
    require(not (x.OUT/'scoring').exists(),'score access already occurred')
    test_cases()
    doc=dict(base=x.sha(x.OUT/'PROTOCOL.json'),supplement=x.sha(x.OUT/'SUPPLEMENT.json'),
        code={f.name:x.sha(f) for f in CODE},base_graph=x.sha(x.HERE/'seed_graph.py'),
        frozen_author_normalizer='v28_rsi._vendor.corex_anchor_v2.norm_name in the frozen original kit',
        scope='Exploratory same-wire redecoding of the first graph only. No provider calls or end-to-end score claimed.',
        development='Before opening scores, inspected A calibration48 responses. Twenty nominated Orchestrator / recorded Orchestrator (thought) mismatches across its first and rival nominees. All repeated public tasks have prior development exposure.',
        intervention='When the recorded role is an author tagged thought, termination condition or outgoing address, allow its untagged exact author name to bind the original quote. Keep the raw source role, offsets and hashes in the proof. Keep the original nominated actor and step in the submitted prediction. No other matching, relabeling or new evidence.',
        fixed='Original and candidate first, rival and endpoint must still pass every other registered requirement; causality, evidence strings, chronology and alternative selection unchanged.',
        evaluated_cells=list(GRAPH_CELLS),primary='Report original and modified initial official joint per repetition and per 48/136 phase, positive and negative paired IDs, activated node types and newly admitted contests. Publish zero and adverse effects.')
    x.seal(x.OUT/'SPEAKER_PROTOCOL.json',doc)
    print('Frozen speaker identity hypothesis; no scoring and no new model calls.',flush=True)


def predict():
    test_cases()
    root=x.OUT
    doc=x.load(root/'SPEAKER_PROTOCOL.json')
    require(doc['code']=={f.name:x.sha(f) for f in CODE} and doc['base_graph']==x.sha(x.HERE/'seed_graph.py'),'frozen decoder')
    require((root/'GITHUB_speaker.json').exists(),'speaker hypothesis not published')
    rows=x.load(x.MASK/'inputs/cohort.json')
    public=x.load(x.MASK/'inputs/public.json')
    projection={}
    for cell in GRAPH_CELLS:
        folder=root/cell
        path=folder/'COORDINATES.json'
        if not path.exists():
            path=folder/'PARTIAL_COORDINATES.json'
        original=x.load(path)
        items=[]
        with x.masked('replay'),x.treatment(x.ENGINE,'graph'):
            for row,prior in zip(rows,original,strict=True):
                c=row['case']
                require(prior['case']==c,'case')
                if prior['graph'] is None:
                    items.append(dict(case=c,available=False))
                    continue
                dbfile=folder/'reference'/(row['phase']+'.sqlite')
                with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)) as db:
                    raw,=db.execute("SELECT raw FROM slots WHERE case_key=? AND ordinal=0 AND status='complete'",(c,)).fetchone()
                p=public[c]
                req=x.ENGINE.io.Request.build('seed',x.ENGINE.io.public_messages(p,row['group'],'seed'))
                reply=x.ENGINE.io.Session(lambda n,q:raw).ask(req)
                require(reply.charge==prior['charges'][0],'seed wire')
                recorded=x.record(reply.parsed,p['history'],'graph')
                require(x.without_reason(recorded['seed'])==prior['seed'] and recorded['status']==prior['graph']['status'],'original decoder')
                changed,bindings=contest(reply.parsed,p['history'],norm_name)
                decision=x.without_reason(changed.pop('seed'))
                changed.pop('provisional')
                items.append(dict(case=c,available=True,original=prior['seed'],candidate=decision,
                    original_status=recorded['status'],bindings=bindings,graph=changed,seed_response_sha256=reply.charge['response']))
        projection[cell]=items
    before=x.seal(root/'SPEAKER_COORDINATES.json',projection)
    x.seal(root/'SPEAKER_FROZEN.json',dict(coordinates=before,protocol=x.sha(root/'SPEAKER_PROTOCOL.json')))
    print('Same-wire coordinates frozen for all four planned graphs',flush=True)


def scores(kit,folder,records,source,cohort):
    result={}
    for cell,items in records.items():
        require([r['case'] for r in items]==[r['case'] for r in cohort],'speaker case coverage')
        by_case={r['case']:r for r in items if r['available']}
        rows=[r for r in cohort if r['case'] in by_case]
        selected=[by_case[r['case']] for r in rows]
        for item,old in zip(items,source[cell],strict=True):
            if item['available']:
                require(item['seed_response_sha256']==old['charges'][0]['response'] and item['original']==old['seed'],'binding to main records')
            else:
                require(not old['charges'],'missing first decision')
        base=grade(kit,rows,selected,'original',folder/cell/'original')
        candidate=grade(kit,rows,selected,'candidate',folder/cell/'candidate')
        phase={}
        for selection in ('all','calibration','evaluation'):
            rr=[r for r in rows if selection=='all' or r['phase']==selection]
            feats=[by_case[r['case']] for r in rr]
            phase[selection]=dict(n=len(rr),old=base['groups'][selection]['official_text'],
                candidate=candidate['groups'][selection]['official_text'],paired=effects(rr,base,candidate),
                cases_with_alias=sum(bool(r['bindings']) for r in feats),
                newly_bound_first=sum('first' in r['graph']['nodes'] and r['original_status']=='unbound_first' for r in feats),
                newly_resolved=sum(r['graph']['status'] in ('selected_first','selected_rival') and
                                   r['original_status'] not in ('selected_first','selected_rival') for r in feats),
                changed_initial_coordinates=sum(r['original']!=r['candidate'] for r in feats))
        result[cell]=phase
    return dict(cells=result,model_calls=0,endpoint='Initial joint only; downstream requests and final decisions were not regenerated.')


def score():
    root=x.OUT
    require(x.sha(root/'SPEAKER_COORDINATES.json')==x.load(root/'SPEAKER_FROZEN.json')['coordinates'],'unsealed speaker experiment')
    result=scores(x.KIT,root/'speaker_scoring',x.load(root/'SPEAKER_COORDINATES.json'),
                  x.load(root/'COORDINATES.json'),x.load(x.KIT/'inputs/cohort.json'))
    x.seal(root/'SPEAKER_SCORES.json',result)
    print({c:(v['all']['old']['joint'],v['all']['candidate']['joint']) for c,v in result['cells'].items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('plan','predict','score'))
    args=parser.parse_args()
    runtime()
    {'plan':plan,'predict':predict,'score':score}[args.mode]()
