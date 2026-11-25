"""Public-input adapters. Gold files are opened only by score_frozen()."""
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

from .core import digest, original, V28Checkpoint

RECOVERED=Path('C:/Users/Lenovo/Desktop/CODA-ReID/research/corex')
WHO=Path('C:/Users/Lenovo/Desktop/CODA-ReID/tmp/joint_repair_benchmark/whowhen/full_data')
PRO=RECOVERED/'cross_dataset_lab/prepared_v2'


def who_public(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    # Task answers are part of the ORIGINAL v28 protocol; attribution is not.
    return {'question':raw['question'],'reference_task_answer':raw.get('ground_truth'),
            'history':[{'name':h.get('name') or h.get('role') or 'unknown','content':str(h['content'])} for h in raw['history']]}


def pro_public(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    coordinates={};history=[]
    for i,b in enumerate(raw['blocks']):
        text=b['text']
        if b.get('body_text') and b['body_text'] not in text:text+='\n'+b['body_text']
        m=re.search(r'^Step [^\n]+? \| Agent: ([^\n]+)',text)
        agent=re.sub(r' \((?:planning|tool|analysis)\)$','',m.group(1).strip()) if m else 'Context'
        history.append({'name':agent,'content':text})
        coordinates[i]=None if b['coord'] is None else str(b['coord'])
    return {'question':raw['task']['query'],'history':history}, {'coordinates':coordinates,'framework':raw['framework'],'benchmark':raw['benchmark']}


def trail_public(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8'));events=[]
    def render(value):
        if isinstance(value,str):
            try:parsed=json.loads(value)
            except (ValueError,TypeError):return value
            return render(parsed) if not isinstance(parsed,str) else parsed
        if isinstance(value,list):return '\n\n'.join(render(v) for v in value)
        if isinstance(value,dict):return '\n'.join(str(k)+':\n'+render(v) for k,v in value.items())
        return str(value)
    def walk(spans):
        for s in spans:
            a=s.get('span_attributes',{})
            # Do NOT expose root dataset-loader logs, annotations, evaluation
            # fields, reference patches or expected answers embedded in loaders.
            if ('input.value' in a or 'output.value' in a) and a.get('openinference.span.kind'):
                content=render({k:a[k] for k in ('input.value','output.value','tool.name','tool.description','tool.parameters') if k in a})
                events.append((s['timestamp'],s['span_id'],s['span_name'],content))
            walk(s.get('child_spans',[]))
    walk(raw['spans']);events.sort(key=lambda x:(x[0],x[1]))
    history=[{'name':name,'content':text} for _,sid,name,text in events]
    return {'question':'Identify the most consequential source-grounded error in this failed agent trace. Localize the original event, distinguish inherited errors and recovery attempts, and explain its effect.',
            'history':history},{'span_ids':{i:sid for i,(_,sid,_,_) in enumerate(events)},
                                'metric':'primary_span_hit_against_any_annotated_error (custom, not official full TRAIL score)'}


def load_public(row):
    if row['dataset']=='who':return who_public(row['path']),{}
    if row['dataset']=='pro':return pro_public(row['path'])
    if row['dataset']=='trail':return trail_public(row['path'])
    raise ValueError('Unknown attribution dataset')


def freeze_cohort(path,n=2):
    rows=[]
    candidates=[]
    for p in WHO.rglob('*.json'):
        d=who_public(p);size=sum(len(h['content']) for h in d['history'])
        if 3000<=size<=35000:candidates.append((digest({'who':p.stem,'seed':'v28-rsi-20261103'}),p,size))
    for _,p,size in sorted(candidates)[:n]:
        rows.append({'dataset':'who','case_id':p.stem,'path':str(p),'public_chars':size,'historically_development':True,'use_original_preparation':True})
    manifest=json.loads((PRO/'manifest.json').read_text(encoding='utf-8'))
    records=manifest.get('records',[])
    if not records:
        # Inventory schema is preserved rather than assuming a previous key.
        records=next((v for v in manifest.values() if isinstance(v,list) and v and isinstance(v[0],dict) and 'case' in v[0]),[])
    candidates=[]
    for r in records:
        if r.get('split')=='development' and 3000<=r.get('characters',0)<=35000:
            candidates.append((digest({'pro':r['case'],'seed':'v28-rsi-20261103'}),r))
    for _,r in sorted(candidates)[:n]:
        rows.append({'dataset':'pro','case_id':r['case'],'path':str(PRO/'public'/(r['case']+'.json')),'public_chars':r['characters'],'split':'development'})
    candidates=[]
    for p in (RECOVERED/'data/trail').rglob('*.json'):
        d,meta=trail_public(p);size=sum(len(h['content']) for h in d['history'])
        if len(d['history'])>=3 and 3000<=size<=70000:candidates.append((digest({'trail':p.stem,'seed':'v28-rsi-20261103'}),p,size))
    for _,p,size in sorted(candidates)[:n]:
        rows.append({'dataset':'trail','case_id':p.stem,'path':str(p),'public_chars':size,'split':'development_transfer'})
    for r in rows:
        public,metadata=load_public(r);r['public_sha256']=digest(public);r['source_sha256']=hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()
    if any(sum(r['dataset']==d for r in rows)!=n for d in ('who','pro','trail')):raise ValueError('Cohort incomplete')
    result={'rows':rows,'selection':'Hash order, public size bounds, no attribution labels used for selection',
            'not_unseen_test':True,'n_each':n,'scoring_after_all_predictions_frozen':True}
    Path(path).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def score_frozen(row,result,metadata,*,trail_native=False):
    decision=result.get('decision')
    if row['dataset']=='who':
        raw=json.loads(Path(row['path']).read_text(encoding='utf-8'))
        agent=bool(decision and decision['agent']==raw['mistake_agent'])
        step=bool(decision and str(decision['step'])==str(raw['mistake_step']))
        return {'agent':agent,'step':step,'joint':agent and step}
    if row['dataset']=='trail':
        p=RECOVERED/'data/trail_labels'
        label=next(p.rglob(row['case_id']+'.json'))
        trail_label=json.loads(label.read_text(encoding='utf-8'));errors=trail_label.get('errors',[])
        sid=metadata['span_ids'].get(str(decision['step']),metadata['span_ids'].get(decision['step'])) if decision else None
        values={'primary_span_hit':bool(sid and any(e.get('location')==sid for e in errors)),
                'predicted_span':sid,'metric_note':metadata['metric']}
        if trail_native:
            from .trail_native import native_metrics
            values['trail_native']=native_metrics(trail_label,result.get('trail_full'))
        return values
    if row['dataset']=='pro':
        sys.path.insert(0,str(RECOVERED/'vendor/whowhen_pro'))
        from whowhen_eval.score import score
        from whowhen_eval.leaderboard import SINGLE_AGENT_FRAMEWORKS
        label=json.loads((PRO/'scoring_only/labels.json').read_text(encoding='utf-8'))[row['case_id']]
        pred=None
        if decision:
            coord=metadata['coordinates'].get(str(decision['step']),metadata['coordinates'].get(decision['step']))
            pred={'agent_name':decision['agent'],'step_coord':coord,'error_mode':result.get('error_mode')}
        values=score(pred,label['ground_truth'],label['framework'])
        return {**values,'joint':values['agent'] and values['step'],'all':all(values.values()),
                'who_applicable':label['framework'] not in SINGLE_AGENT_FRAMEWORKS,'framework':label['framework'],
                'predicted_mode':(pred or {}).get('error_mode'),'canonical_gold_mode':label['ground_truth'].get('mode',label['ground_truth'].get('error_mode'))}
