"""Compare first-pass responsibility graphs and the established full Who&When pipeline without task answers."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import contextmanager,closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

from seed_graph import ARMS,record,treatment

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=Path(os.environ.get('COREX_WHO_PRIOR_SCRIPTS',HERE.parent/'who_review_stability_20261119')).resolve()
sys.path.insert(0,str(PREVIOUS))
import run_trial as retention
from trace_banks import KIT,deployed,load,seal,sha
from observe import observe
from execution import inference_boundary,run

OUT=Path(os.environ.get('COREX_SEED_CONTEST_OUT',ROOT/'runs/who_seed_contest184_20261119_01')).resolve()
MASK=OUT/'no_task_answer'; ENGINE=deployed.study.a
# Rotate the submission order within replicates; no outcomes influence which arms run.
CELLS=('A_control','A_graph','A_no_rival','A_no_outcome','B_graph','B_no_outcome','B_control','B_no_rival','C_control','C_graph')


def exclusive(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf8') as f: json.dump(obj,f)


def redact(public):
    if set(public)!={'history','reference_task_answer','question'}: raise ValueError('Public input schema changed')
    return dict(question=public['question'],history=public['history'],reference_task_answer='')


def code_pins():
    return {p.name:sha(p) for p in [HERE/'trial.py',HERE/'seed_graph.py',PREVIOUS/'run_trial.py',
            PREVIOUS/'source_retention.py',PREVIOUS/'observe.py',PREVIOUS/'trace_banks.py']}


def plan():
    OUT.mkdir(exist_ok=False,parents=True); (MASK/'inputs').mkdir(parents=True)
    rows=load(KIT/'inputs/cohort.json'); original=load(KIT/'inputs/public.json'); caps=load(KIT/'inputs/protocol.json')
    assert len(rows)==len(original)==184 and all(v['reference_task_answer'].strip() for v in original.values())
    masked={k:redact(v) for k,v in original.items()}
    cap= dict(caps,public_sha256=seal(MASK/'inputs/public.json',masked),cohort_sha256=seal(MASK/'inputs/cohort.json',rows))
    seal(MASK/'inputs/protocol.json',cap)
    protocol=dict(cells=list(CELLS),rows=184,groups=dict(Counter(r['group'] for r in rows)),phase_caps=cap['phases'],
        original_protocol_sha256=sha(KIT/'inputs/protocol.json'),source_kit_sha256=sha(KIT/'CHECKSUMS.json'),
        full_public_sha256=sha(KIT/'inputs/public.json'),masked_public_sha256=cap['public_sha256'],cohort_sha256=cap['cohort_sha256'],
        masked_protocol_sha256=sha(MASK/'inputs/protocol.json'),code=code_pins(),partner_main='bdffd3ccfeabd8c48f3844e0476269a8298c4bb4',
        prior_release='2ba15b91cf2ba1eb20c7f599c187d995ba5c7a3c',
        setting='Question and complete original conversation. The separate original-task reference answer is removed before any model request, deterministic decision, priority calculation or cross-task update. The original conversation is preserved, including claims made by its agents. Attribution labels remain external to inference.',
        primary='Official-text agent AND exact step on the 184 tasks. Compare graph vs control separately across three fresh independent draws and on mean paired difference. Qualify for promotion only if graph wins all three primary comparisons. Also report official agent and exact step separately within both subsets for all runs, and the 48/136 phases. Task cases repeatedly exposed in development; the draws, not tasks, are new.',
        controls='Control uses the exact prior executable including full source retention, on the redacted inputs. Graph changes only the first request and its decoder. Every arm uses the same complete downstream method, role inputs, hard phase/case limits and model settings. No-repeated-request cache across cells. Every cell has its own empty, durable ledger and draws independent new responses.',
        removals='On A and B independently rerun full pipelines with the rival and its comparison removed, or the endpoint request and endpoint evidence gate removed. Also compare raw initial coordinates to the admitted graph choice on identical full-graph replies. Record literal evidence, actual changes, gains and losses at first and final stages.',
        source_selection='The first nominee survives invalid, ambiguous, unbound, contrary-order or incomplete contests. For propagation choose the originating event, replacement the new responsible event, and joint the first material prerequisite. Endpoint evidence must uniquely match one of the last three nonempty events and follow the relevant source spans.',
        model='deepseek-flash',thinking='disabled',seed_output_max=1024,native_review_output_max=2048,
        seed_temperature='unspecified, as in original seed protocol',model_seed=None,
        sampling='Run A and B on all four arms, C on control and graph. Across-arm and across-draw samples are independently generated. Mark any unresolved provider return and never repeat it. All scheduled cells and cases remain in reporting; an incomplete run cannot qualify for promotion.',
        external={'paper':'https://arxiv.org/html/2610.11600v1','table':2,'default_task_answer':'withheld',
                  'backbone_reported':'DeepSeek-V4-Flash','runs_reported':3,'Hand-Crafted':{'agent_pct':61.40,'step_pct':24.56},
                  'Algorithm-Generated':{'agent_pct':55.56,'step_pct':40.48},'joint_reported':False,
                  'limits':'Published aggregates do not specify the same request budget, exact serving version or per-case predictions. A numeric comparison is descriptive; agent and step margins do not identify joint accuracy.'},
        development='The previous A/B matched seed request on 184 had 75 differing coordinates. On the historical calibration48, 26 coordinates differed and step errors occurred both earlier and later. No case-specific exceptions or filtering.',actual_cost_cny=None)
    seal(OUT/'PROTOCOL.json',protocol); seal(OUT/'PROTOCOL_FROZEN.json',{'sha256':sha(OUT/'PROTOCOL.json')})
    print('Frozen 184 cases, two four-arm and one two-arm independent repeat.',flush=True)


def checked():
    p=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256'] and p['code']==code_pins()
    assert p['cells']==list(CELLS) and sha(KIT/'CHECKSUMS.json')==p['source_kit_sha256']
    for name,key in [('public','masked_public_sha256'),('cohort','cohort_sha256'),('protocol','masked_protocol_sha256')]:
        assert sha(MASK/'inputs'/(name+'.json'))==p[key]
    return p


@contextmanager
def masked(inference_mode):
    protected=[KIT/'inputs/public.json',KIT/'scoring',KIT/'historical',KIT/'expected',KIT/'output',KIT/'fresh-evidence']
    active=[True]
    def guard(event,args):
        if active[0] and event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]))
            if not path.is_absolute(): path=Path.cwd()/path
            if any(path.is_relative_to(p) for p in protected):
                raise PermissionError('Prediction tried to read pre-redaction inputs or evaluation evidence')
    sys.addaudithook(guard)
    try:
        with inference_boundary(MASK,MASK,inference_mode): yield
    finally: active[0]=False


def preflight():
    p=checked(); rows=load(MASK/'inputs/cohort.json'); public=load(MASK/'inputs/public.json'); original=load(KIT/'inputs/public.json')
    tests={}; prefixes={}; template=ENGINE.io.template()
    for arm in ARMS:
        hashes=[];max_reserve=0
        with masked('replay'),treatment(ENGINE,arm):
            for r in rows:
                c=r['case']; v=public[c]; assert v==redact(original[c]) and not v['reference_task_answer']
                req=ENGINE.io.Request.build('seed',ENGINE.io.public_messages(v,r['group'],'seed'))
                text=req.body['messages'][-1]['content']; start=text.rfind(template['after_seed'].split('Return exactly')[0]); assert start>0
                prefix=sha256(text[:start].encode()).hexdigest()
                if arm=='control': prefixes[c]=prefix
                assert prefixes[c]==prefix and req.body['model']=='deepseek-flash' and req.body['max_tokens']==1024
                assert 'temperature' not in req.body and req.body['thinking']=={'type':'disabled'}
                hashes.append(req.key); max_reserve=max(max_reserve,req.reserve)
        tests[arm]=dict(seed_keys=hashes,max_reservation=max_reserve)
    assert all(len({tests[a]['seed_keys'][i] for a in ARMS})==4 for i in range(len(rows)))
    # Synthetic responsibility cases exercise all accepted edge types and a rejected invented quotation.
    h=[dict(name='First',content='Recorded a decimal rate of 50.'),dict(name='Next',content='Copied this decimal rate of 50.'),
       dict(name='Last',content='The reported cost was 5000 dollars and the invoice failed.')]
    proposal=dict(agent='Next',step=1,reason='Copied the amount.',quote='Copied this decimal rate',
                  rival=dict(agent='First',step=0,reason='Introduced the amount.',quote='decimal rate of 50'),
                  outcome=dict(step=2,quote='reported cost was 5000 dollars'),choice='rival',relation='propagation')
    assert record(proposal,h,'graph')['seed']['step']==0
    assert record(dict(proposal,outcome=dict(step=2,quote='invented 888')),h,'graph')['seed']['step']==1
    assert record(dict(proposal,outcome=None),h,'no_outcome')['seed']['step']==0
    assert record(proposal,h,'no_rival')['seed']['step']==1
    assert record(dict(proposal,relation='joint'),h,'graph')['edges'][-1][1]=='required_for'
    assert record(dict(proposal,relation='replacement'),h,'graph')['status']=='contradictory_order'
    assert record(dict(proposal,relation='independent'),h,'graph')['status']=='selected_rival'
    seal(OUT/'PREFLIGHT.json',dict(protocol_sha256=sha(OUT/'PROTOCOL.json'),cases=len(rows),seed_request_sets=tests,
                                   same_question_events=True,nonempty_reference_answers_removed=len(original),model_calls=0))
    print('736 first requests rebuilt without reference answers; exact transcript prefixes agree.',flush=True)


def without_reason(seed): return {k:seed[k] for k in ('agent','step')} if seed else None


def project(cell,ref,captured):
    arm=cell.split('_',1)[1]; rows=load(MASK/'inputs/cohort.json'); public=load(MASK/'inputs/public.json')
    original=load(ref/'predictions.json')
    for r in original:
        path=captured[r['case']]; assert path['charges']==r['charges']
        path['stages']['terminal']=r['decision']; path['citations']['terminal']=r['citation']
    with patch.object(retention,'OUT',OUT),patch.object(retention,'KIT',MASK):
        retention.predict(cell,captured,ref)
    final=load(OUT/cell/'PREDICTIONS.json'); result=[]
    with closing(sqlite3.connect((ref/'calibration.sqlite').as_uri()+'?mode=ro',uri=True)) as cal,closing(sqlite3.connect((ref/'evaluation.sqlite').as_uri()+'?mode=ro',uri=True)) as ev:
        for row,last in zip(rows,final,strict=True):
            c=row['case']; assert last['case']==c
            public_case=public[c]; db=cal if row['phase']=='calibration' else ev
            raw,=db.execute('SELECT raw FROM slots WHERE case_key=? AND ordinal=0 AND stage=? AND status=?',(c,'seed','complete')).fetchone()
            req=ENGINE.io.Request.build('seed',ENGINE.io.public_messages(public_case,row['group'],'seed'))
            ans=ENGINE.io.Session(lambda n,q:raw).ask(req);assert ans.charge==last['charges'][0]
            parsed=ans.parsed; graph=record(parsed,public_case['history'],arm)
            first=without_reason(graph.pop('provisional')); selected=without_reason(graph.pop('seed'))
            assert selected==captured[c]['stages']['seed']
            relaxed=without_reason(record(parsed,public_case['history'],'no_outcome')['seed']) if arm=='graph' else None
            result.append(dict(case=c,phase=row['phase'],group=row['group'],provisional=first,seed=selected,
              relaxed_endpoint_seed=relaxed,terminal=last['arms']['control']['decision'],final=last['arms']['full']['decision'],
              retention_rule=last['arms']['full']['rule'],graph=graph,charges=last['charges']))
    seal(OUT/cell/'COORDINATES.json',result)
    seal(OUT/cell/'FINISHED.json',dict(protocol=sha(OUT/'PROTOCOL.json'),coordinates=sha(OUT/cell/'COORDINATES.json'),
         schedule=sha(ref/'schedule.json'),predictions=sha(ref/'predictions.json')))


def execute_cell(cell,mode,ref,evidence=None):
    arm=cell.split('_',1)[1]; captured={}
    with masked(mode),treatment(ENGINE,arm):
        with observe(ENGINE,captured):
            run(MASK,KIT/'source/corex-rsi',ref,mode,evidence)
        project(cell,ref,captured)


def live(cell,env_file):
    checked(); assert cell in CELLS and load(OUT/'PREFLIGHT.json')['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    from dotenv import dotenv_values
    config=dotenv_values(env_file,encoding='utf-8-sig')
    assert (config.get('DEEPSEEK_API_BASE') or 'https://api.deepseek.com').rstrip('/') in {'https://api.deepseek.com','https://api.deepseek.com/v1'}
    assert (config.get('DEEPSEEK_MODEL') or 'deepseek-flash')=='deepseek-flash'
    os.environ['DEEPSEEK_API_KEY']=config['DEEPSEEK_API_KEY']
    exclusive(OUT/cell/'STARTED.json',dict(pid=os.getpid(),protocol=sha(OUT/'PROTOCOL.json')))
    execute_cell(cell,'live',OUT/cell/'reference')


def batch(workers,env_file):
    checked(); assert (OUT/'GITHUB_protocol.json').exists(); assert 1<=workers<=len(CELLS)
    exclusive(OUT/'STARTED.json',dict(pid=os.getpid(),workers=workers,protocol=sha(OUT/'PROTOCOL.json')))
    def process(cell):
        folder=OUT/cell;folder.mkdir(exist_ok=True)
        with (folder/'console.txt').open('x',encoding='utf8') as log:
            return subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'trial.py'),'cell','--cell',cell,'--env',str(env_file)],stdout=log,stderr=log).returncode
    status={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(process,c):c for c in CELLS}
        for job in as_completed(jobs):
            c=jobs[job]; status[c]=job.result(); print(c,status[c],flush=True)
    seal(OUT/'BATCH_ENDED.json',status)
    return int(any(status.values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('phase',choices=('plan','preflight','batch','cell'))
    cli.add_argument('--cell',choices=CELLS); cli.add_argument('--workers',type=int,default=6); cli.add_argument('--env',type=Path)
    a=cli.parse_args()
    if a.phase=='plan': plan()
    elif a.phase=='preflight': preflight()
    elif a.phase=='cell': live(a.cell,a.env or ROOT/'.env')
    else: sys.exit(batch(a.workers,(a.env or ROOT/'.env').resolve()))
