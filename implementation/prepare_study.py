"""Freeze a cross-dataset DEVELOPMENT study using public metadata, not labels."""
import argparse
import hashlib
import json
from pathlib import Path

from corex_rsi.data import digest

ROOT = Path(__file__).resolve().parent
LEGACY = Path('C:/Users/Lenovo/Desktop/CODA-ReID/research/corex')
WHO = Path('C:/Users/Lenovo/Desktop/CODA-ReID/tmp/joint_repair_benchmark/whowhen/full_data')
TAU = ROOT.parents[1] / '初步实验' / 'tau2-bench'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = []
    provenance = json.loads((LEGACY/'audit/public_dataset_provenance.json').read_text(encoding='utf-8'))
    public_records = {r['case']: r for r in provenance['rows']}
    for family in ('Algorithm-Generated', 'Hand-Crafted'):
        candidates = []
        for p in WHO.glob(family+'-*.json'):
            if p.stem == 'Algorithm-Generated-1':
                continue  # separately reported earlier interface pilot
            raw = json.loads(p.read_text(encoding='utf-8'))
            chars = sum(len(h['content']) for h in raw['history'])
            if 3 <= len(raw['history']) <= 24 and chars <= 40000:
                candidates.append(p)
        selected = min(candidates, key=lambda p: digest({'seed':'corex-rsi-v3-development-20261103','case':p.stem}))
        sha = hashlib.sha256(selected.read_bytes()).hexdigest()
        assert sha == public_records[selected.stem]['local_sha256']
        cases.append({'dataset':'whowhen','case_id':selected.stem,'path':str(selected), 'sha256':sha,
                      'public_url':provenance['repository']+'/blob/'+provenance['commit']+'/'+public_records[selected.stem]['public_path'],
                      'split':'previously exposed development population'})
    pro_root = LEGACY/'cross_dataset_lab/prepared_v2'
    pro_manifest = json.loads((pro_root/'manifest.json').read_text(encoding='utf-8'))
    for framework in ('macnet','mathchat'):
        candidates = [r for r in pro_manifest['records'] if r['framework']==framework and r['split']=='development'
                      and r['characters'] <= 40000 and 3 <= r['steps'] <= 24]
        row = min(candidates,key=lambda r:digest({'seed':'corex-rsi-v3-development-20261103','case':r['case']}))
        p = pro_root/'public'/(row['case']+'.json')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['public_sha256']
        cases.append({'dataset':'whowhen_pro','case_id':row['case'],'path':str(p),'sha256':row['public_sha256'],
                      'framework':framework,'task_group':row['task_group'],'split':'existing task-group development split'})
    tasks_path=TAU/'data/tau2/domains/telecom/tasks.json'
    tasks=json.loads(tasks_path.read_text(encoding='utf-8'))
    mobile='[mobile_data_issue]airplane_mode_on|data_mode_off|data_usage_exceeded[PERSONA:Hard]'
    mms_candidates=[r['id'] for r in tasks if r['id'].startswith('[mms_issue]') and r['id'].count('|')==2 and '[PERSONA:Hard]' in r['id']]
    if not mms_candidates:
        mms_candidates=[r['id'] for r in tasks if r['id'].startswith('[mms') and '[PERSONA:Hard]' in r['id']]
    for task_id in [mobile, min(mms_candidates,key=lambda n:digest({'seed':'corex-rsi-v3-development-20261103','task':n}))]:
        assert any(t['id']==task_id for t in tasks)
        cases.append({'dataset':'tau2','case_id':'tau2-'+digest({'task':task_id,'actors':('user','assistant')})[:16],
                      'task_id':task_id,'source_sha256':hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
                      'actors':['user','assistant'],'max_changes':5,'split':'controlled development state recovery; not full dialogue'})
    plan={'protocol':'corex-cross-dataset-development-v3','selection_before_model_outputs':True,
          'selection_rule':'Two Who&When families and two Pro frameworks: seeded public-ID hash after public text-size feasibility filter; no label-based selection. Two named/seeded telecom task families.',
          'scope':'Small engineering/development study, not a final benchmark score or untouched holdout.',
          'cases':cases,'tau2_root':str(TAU), 'pro_taxonomy':str(LEGACY/'cross_dataset_lab/taxonomy.yaml'),
          'pro_labels_scorer_only':str(pro_root/'scoring_only/labels.json'), 'pro_harness':str(LEGACY/'vendor/whowhen_pro'),
          'pro_public_source':json.loads((LEGACY/'data/whowhen_pro/download_receipt.json').read_text(encoding='utf-8')),
          'budgets':{'global_calls':192,'global_tokens':1500000,'calls_per_arm':32,'rounds':3,'max_output_tokens':3200},
          'arms':['fixed_u','rsi'],'ablation':'D/R editable in both; U edits only in RSI. Shared start. U adoption requires changed descendant plus blind diagnostic preference or executed repair utility.',
          'scoring':'Freeze all predictions before loading any attribution labels; retain missing/error cases in planned denominators.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(plan,f,ensure_ascii=False,indent=2)
    print(json.dumps({'cases':[{k:c[k] for k in ('dataset','case_id','split')} for c in cases],'budgets':plan['budgets']},ensure_ascii=False))


if __name__=='__main__':
    main()
