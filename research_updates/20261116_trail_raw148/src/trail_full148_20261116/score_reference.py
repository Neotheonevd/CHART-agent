"""Only after prediction seal: acquire pinned official labels and score all148."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import redirect_stdout
import argparse
import io
import urllib.parse
import urllib.request
import warnings
import numpy as np
from common import *
from run_reference import parse_prediction


def label_rows(out):
    manifest=load(out/'LABEL_SOURCE_MANIFEST.json');mapping={r['path']:r for r in manifest['files']}
    result=[]
    for row in load(out/'COHORT.json'):
        directory='processed_annotations_gaia' if row['domain']=='GAIA' else 'processed_annotations_swe_bench'
        path='benchmarking/'+directory+'/'+Path(row['path']).name;item=mapping[path]
        result.append(dict(case=row['case'],domain=row['domain'],path=path,git_blob_sha=item['sha'],size=item['size']))
    return result


def fetch_labels(out):
    frozen=load(out/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    rows=label_rows(out);folder=out/'scoring_labels';folder.mkdir(exist_ok=False)
    save(folder/'ACQUISITION_PROTOCOL.json',dict(predictions_seal_sha256=sha(out/'PREDICTIONS_FROZEN.json'),n=148,
        label_manifest_sha256=sha(out/'LABEL_SOURCE_MANIFEST.json'),model_calls=0))
    def fetch(row):
        url='https://raw.githubusercontent.com/patronus-ai/trail-benchmark/main/'+urllib.parse.quote(row['path'],safe='/')
        with urllib.request.urlopen(url,timeout=60) as response:data=response.read(5000000)
        assert len(data)==row['size'] and blob(data)==row['git_blob_sha']
        json.loads(data);target=folder/(row['case']+'.json')
        with target.open('xb') as stream:stream.write(data)
        return dict(**row,sha256=sha(target))
    completed=[];failures=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(fetch,row):row for row in rows}
        for job in as_completed(jobs):
            try:completed.append(job.result())
            except Exception as exc:failures.append(dict(case=jobs[job]['case'],error_type=type(exc).__name__))
    save(folder/'ACQUISITION.json',dict(verified=len(completed),files=sorted(completed,key=lambda r:r['case']),failures=failures))
    assert len(completed)==148 and not failures,'Do not score an incomplete label cohort'
    print(json.dumps(dict(labels_verified=148,model_calls=0)))


def aggregate(rows):
    categories=official_categories();yt=np.stack([r['y_true'] for r in rows]);yp=np.stack([r['y_pred'] for r in rows])
    tp=np.sum((yt==1)&(yp==1),axis=0);fp=np.sum((yt==0)&(yp==1),axis=0);fn=np.sum((yt==1)&(yp==0),axis=0);support=np.sum(yt,axis=0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(categories)),where=(2*tp+fp+fn)>0)
    weighted=float(np.sum(f1*support)/np.sum(support)) if np.sum(support)>0 else 0
    per_cat={name:dict(f1=float(f1[i]),support=int(support[i]),tp=int(tp[i]),fp=int(fp[i]),fn=int(fn[i])) for i,name in enumerate(categories)}
    return dict(n=len(rows),weighted_category_f1=weighted,location_accuracy=float(np.mean([r['location_accuracy'] for r in rows])),
        location_category_joint=float(np.mean([r['joint_accuracy'] for r in rows])),per_category=per_cat)


def official_main():
    # Execute only reviewed original functions, never CLI/automatic imports.
    import re,glob
    from typing import Dict,List,Tuple
    from sklearn.metrics import f1_score
    from scipy.stats import pearsonr
    tree=ast.parse(normalized_source(SCORER_SOURCE,SCORER_BLOB))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    scope=dict(json=json,re=re,glob=glob,os=os,np=np,Dict=Dict,List=List,Tuple=Tuple,f1_score=f1_score,pearsonr=pearsonr)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SCORER_SOURCE),'exec'),scope);return scope['main']


def score(out):
    frozen=load(out/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    protocol=load(out/'PROTOCOL.json');assert sha(out/'LABEL_SOURCE_MANIFEST.json')==protocol['label_manifest_sha256']
    acquisition=load(out/'scoring_labels/ACQUISITION_COMPLETE.json');assert acquisition['verified']==148 and not acquisition['failures']
    normalization=load(out/'scoring_labels/SYNTAX_NORMALIZATION.json')
    assert sha(out/'scoring_labels/SYNTAX_NORMALIZATION.json')==acquisition['syntax_normalization_sha256']
    original=(out/'scoring_labels'/(normalization['case']+'.json')).read_bytes()
    effective=(out/'scoring_labels'/normalization['effective_relative_path']).read_bytes();at=normalization['deleted_byte_index']
    assert original[at:at+1]==b',' and original[:at]+original[at+1:]==effective
    assert hashlib.sha256(effective).hexdigest()==normalization['effective_sha256']
    rows=load(out/'COHORT.json');predictions={p['case']:p for p in frozen['predictions']};labels={r['case']:r for r in acquisition['files']}
    funcs=official_functions(['normalize_category','calculate_metrics']);categories=official_categories();calculated=[];detail=[]
    for row in rows:
        path=out/'scoring_labels'/(row['case']+'.json');assert sha(path)==labels[row['case']]['sha256'] and blob(path.read_bytes())==labels[row['case']]['git_blob_sha']
        effective_path=out/'scoring_labels'/normalization['effective_relative_path'] if row['case']==normalization['case'] else path
        truth=load(effective_path);record=predictions.get(row['case']);prediction=record.get('prediction') if record else None
        valid=record is not None and record['status']=='parsed';score_error=None
        try:metrics=funcs['calculate_metrics'](truth,prediction or dict(errors=[]),categories)
        except Exception as exc:
            valid=False;score_error=type(exc).__name__;metrics=funcs['calculate_metrics'](truth,dict(errors=[]),categories)
        metrics.update(case=row['case'],domain=row['domain'],valid_prediction=valid,original_gold_valid=row['case']!=normalization['case']);calculated.append(metrics)
        detail.append(dict(case=row['case'],domain=row['domain'],status=record['status'] if record else 'unattempted',valid_prediction=valid,
            scoring_error=score_error,gt_errors=len(truth.get('errors',[])),predicted_errors=len((prediction or {}).get('errors',[])),
            location_accuracy=metrics['location_accuracy'],joint_accuracy=metrics['joint_accuracy'],
            gt_categories=metrics['gt_categories'],gen_categories=metrics['gen_categories']))
    totals={};checks={};native=official_main()
    for domain in ('GAIA','SWE Bench','ALL'):
        selected=[m for m in calculated if domain=='ALL' or m['domain']==domain];valid=[m for m in selected if m['valid_prediction']]
        totals[domain]=dict(all_scheduled=aggregate(selected),parsed_only=aggregate(valid) if valid else None,valid=len(valid),invalid_or_missing=len(selected)-len(valid))
        # Run the entire original main function against actual raw text in an
        # isolated export directory to verify normalization, denominator and F1.
        area=out/'official_scorer_exports'/domain.replace(' ','_');gold_dir=area/'gold';generated_dir=area/'generated'
        gold_dir.mkdir(parents=True,exist_ok=False);generated_dir.mkdir(exist_ok=False)
        for m in selected:
            case=m['case'];label_path=out/'scoring_labels'/normalization['effective_relative_path'] if case==normalization['case'] else out/'scoring_labels'/(case+'.json')
            (gold_dir/(case+'.json')).write_bytes(label_path.read_bytes())
            raw=out/case/'RAW_MODEL_OUTPUT.txt'
            if raw.exists():(generated_dir/(case+'.json')).write_bytes(raw.read_bytes())
        captured=io.StringIO()
        with redirect_stdout(captured),warnings.catch_warnings():
            warnings.simplefilter('ignore');result=native(str(gold_dir),str(generated_dir))
        (area/'ORIGINAL_SCORER_LOG.txt').write_text(captured.getvalue(),encoding='utf-8')
        clean={k:float(result[k]) for k in ('weighted_f1','location_accuracy','joint_accuracy')}
        save(area/'ORIGINAL_SCORER_RESULT.json',result)
        ours=totals[domain]['parsed_only']
        checks[domain]=dict(original=clean,parsed_only_agrees=bool(ours and all(abs(clean[a]-ours[b])<1e-12 for a,b in (
            ('weighted_f1','weighted_category_f1'),('location_accuracy','location_accuracy'),('joint_accuracy','location_category_joint')))))
        # The official source contains one invalid gold JSON. Keep its original
        # skip behavior as a distinct comparison, never silently change gold.
        raw_gold=area/'unmodified_gold';raw_gold.mkdir(exist_ok=False)
        for m in selected:
            case=m['case'];(raw_gold/(case+'.json')).write_bytes((out/'scoring_labels'/(case+'.json')).read_bytes())
        captured=io.StringIO()
        with redirect_stdout(captured),warnings.catch_warnings():
            warnings.simplefilter('ignore');raw_result=native(str(raw_gold),str(generated_dir))
        (area/'UNMODIFIED_GOLD_SCORER_LOG.txt').write_text(captured.getvalue(),encoding='utf-8')
        save(area/'UNMODIFIED_GOLD_SCORER_RESULT.json',raw_result)
        raw_valid=[m for m in valid if m['original_gold_valid']];raw_expected=aggregate(raw_valid)
        raw_clean={k:float(raw_result[k]) for k in ('weighted_f1','location_accuracy','joint_accuracy')}
        checks[domain]['unmodified_gold_original_scorer']=dict(n=len(raw_valid),**raw_clean)
        checks[domain]['unmodified_gold_agrees']=all(abs(raw_clean[a]-raw_expected[b])<1e-12 for a,b in (
            ('weighted_f1','weighted_category_f1'),('location_accuracy','location_accuracy'),('joint_accuracy','location_category_joint')))
        totals[domain]['unmodified_gold_all_scorable']=aggregate([m for m in selected if m['original_gold_valid']])
        totals[domain]['unmodified_gold_parsed_only']=raw_expected
    result=dict(scope=protocol['scope'],n=148,counts=load(out/'SUMMARY.json'),scores=totals,original_scorer_crosscheck=checks,per_case=detail,
        meaning='Official joint/location metrics are set intersections divided by ground-truth sets: recall-style metrics, not exact set accuracy. Category F1 is per-trace presence/absence weighted by category support.',
        inference_labels_access=False,predictions_sealed_before_label_acquisition=True,actual_cost_cny=None,gold_syntax_normalization=normalization,
        comparison='Changing backbone to current DeepSeek and declaring context rejections is not proof of scaffold improvement or current SOTA.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_OFFICIAL_RAW_FULL148_SCORES_20261116.json',result)
    print(json.dumps(dict(scores={k:{j:v for j,v in val['all_scheduled'].items() if j!='per_category'} for k,val in totals.items()},original_scorer_crosscheck=checks)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['fetch','score']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='fetch':fetch_labels(args.out)
    else:score(args.out)
