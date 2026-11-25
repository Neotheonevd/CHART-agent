"""Check frozen attribution procedure contracts without reading scoring labels."""
import argparse
from collections import Counter
import hashlib
import json

from run_attribution import HERE,save


def audit(name):
    root=(HERE/'studies'/name).resolve()
    if root.parent!=(HERE/'studies').resolve():
        raise ValueError('Use a study name within this project')
    manifest=json.loads((root/'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    rows=[]
    for relative,expected in manifest.items():
        path=root/relative
        if path.name not in {'strong_fixed.json','fixed_meta.json','recursive.json'}:
            continue
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('Frozen prediction changed')
        data=json.loads(raw)
        counts=Counter()
        for record in data.get('records',[]):
            request=record.get('request',{})
            messages=request.get('messages',[])
            if (messages and isinstance(messages[0].get('content'),str)
                    and messages[0]['content'].startswith(('Construct one source-grounded challenger',
                                                         'Draft ONE complete source-grounded challenger'))):
                counts['drafts']+=1
                response=record.get('response') or {}
                patch=response.get('patch')
                if patch is None:
                    counts['null_patch']+=1
                elif isinstance(patch,dict):
                    payload=json.loads(messages[1]['content'])
                    current=payload['task_input']['current_decision']['selected_candidate_id']
                    distinct=patch.get('card_id')!=current
                    counts['distinct_card_patch' if distinct else 'current_card_patch']+=1
                    test=response.get('test')
                    counts['matching_card_pair']+=int(isinstance(test,dict) and
                        test.get('cards')==[current,patch.get('card_id')] and distinct)
            if record.get('stage')=='source_contrast':
                counts['source_'+record['receipt']['status']]+=1
            if record.get('stage')=='source_action_acquisition':
                counts['action_acquisitions']+=1
            if record.get('stage')=='proposal_validation_failure':
                counts['invalid_proposal']+=1
        rows.append({'dataset':path.parent.parent.name,'case_id':path.parent.name,
                     'arm':path.stem,**dict(counts)})
    total=Counter()
    for row in rows:
        total.update({k:v for k,v in row.items() if type(v) is int})
    result={'run':name,'selected_predictions':len(rows),'summary':dict(total),'rows':rows,
        'scope':'Inference-interface development diagnostic, not attribution accuracy or an RSI comparison. Original prediction hashes checked; no score/gold file opened.'}
    save(root/'SOURCE_INTERFACE_AUDIT.json',result)
    return result['summary']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.run),ensure_ascii=False))
