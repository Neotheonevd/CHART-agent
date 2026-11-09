"""Offline adapter regression on already-paid model outputs. No model requests.

Re-executing a recorded candidate is an engineering check, not a new model
trial or a substitute for a clean paired experiment.
"""
import argparse
import json
from pathlib import Path

from corex_rsi.tau2_adapter import Tau2Recovery
from corex_rsi.tools import SourceTools

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',type=Path,required=True)
args=parser.parse_args()
manifest=json.loads((args.run/'manifest.json').read_text(encoding='utf-8'))
cases={c['case_id']:c for c in manifest['cases'] if c['dataset']=='tau2'}
rows=[]
for path in args.run.glob('*/session.json'):
    session=json.loads(path.read_text(encoding='utf-8'))
    if session['case_id'] not in cases:continue
    item=cases[session['case_id']]
    workflow=Tau2Recovery(manifest['tau2_root'],item['task_id'],actors=tuple(item['actors']),max_changes=item['max_changes'],max_replays=500)
    tools=SourceTools(workflow.case(),workflow)
    tested=admission_rejections=successes=0
    for entry in session['log']:
        if entry['type']!='model':continue
        response=entry.get('normalized_response',entry.get('response',{}))
        for raw in response.get('actions',[]):
            if raw.get('kind')!='replay':continue
            result=tools.execute({k:raw[k] for k in ('kind','changes') if k in raw})
            tested+=1
            admission_rejections+=result.get('execution_admitted') is False
            successes+=bool(result['success'])
    rows.append({'session':path.parent.name,'replayed_candidate_count':tested,'typed_admission_rejections':admission_rejections,
                 'successful_recorded_candidates':successes,'adapter_exceptions':0})
receipt={'scope':'Offline engineering re-execution of already-paid responses after adapter fixes; NOT new model/RSI results.',
         'model_requests':0,'sessions':rows}
(args.run/'offline_adapter_replay.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt))
