"""Inspect only the frozen12 development labels: endpoint/hierarchy coverage."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trail_full148_20261116'))
from common import *
from inspect_inputs import walk

reference=ROOT/'runs/trail_official_raw_full148_merged_20261116_01';pilot=ROOT/'runs/trail_lossless_pilot12_20261116_01'
cohort=load(pilot/'COHORT.json');ref={r['case']:r for r in load(reference/'PREDICTIONS_FROZEN.json')['predictions']}
new={r['case']:r for r in load(pilot/'PREDICTIONS_FROZEN.json')['predictions']};report=[]
for row in cohort:
    value=load(DATA/row['path']);nodes={}
    def visit(node,path=()):
        if isinstance(node,dict):
            if isinstance(node.get('span_id'),str):
                ident=node['span_id'];nodes.setdefault(ident,[]).append(dict(path='/'.join(path),
                    parent=node.get('parent_span_id'),span_name=node.get('span_name'),has_body='body' in node,
                    has_span_attributes='span_attributes' in node,body_keys=list(node.get('body',{})) if isinstance(node.get('body'),dict) else None))
            for k,v in node.items():visit(v,path+(k,))
        elif isinstance(node,list):
            for i,v in enumerate(node):visit(v,path+(str(i),))
    visit(value);truth=load(reference/'scoring_labels'/(row['case']+'.json'))
    result=dict(case=row['case'],domain=row['domain'],unique_source_ids=len(nodes))
    for name,errors in [('gold',truth.get('errors',[])),('raw',(ref.get(row['case'],{}).get('prediction') or {}).get('errors',[])),('packed',(new.get(row['case'],{}).get('prediction') or {}).get('errors',[]))]:
        result[name]=[dict(location=e.get('location'),category=e.get('category'),in_source=e.get('location') in nodes,
            nodes=nodes.get(e.get('location'),[])) for e in errors]
    report.append(result)
save(ROOT/'reports/TRAIL_DEVELOPMENT12_LOCATION_DIAGNOSIS_20261116.json',dict(scope='Only predeclared12 development cases. No remaining128/130 scoring labels opened.',cases=report))
for row in report:
    print(canonical(dict(case=row['case'],domain=row['domain'],source_ids=row['unique_source_ids'],
        gold=len(row['gold']),gold_ids_absent=sum(not e['in_source'] for e in row['gold']),
        raw=len(row['raw']),raw_ids_absent=sum(not e['in_source'] for e in row['raw']),
        packed=len(row['packed']),packed_ids_absent=sum(not e['in_source'] for e in row['packed']),
        gold_nodes=[dict(location=e['location'],category=e['category'],node_kinds=[('body' if n['has_body'] else n['span_name']) for n in e['nodes']]) for e in row['gold']],
        packed_nodes=[dict(location=e['location'],category=e['category'],node_kinds=[('body' if n['has_body'] else n['span_name']) for n in e['nodes']]) for e in row['packed']])) )
