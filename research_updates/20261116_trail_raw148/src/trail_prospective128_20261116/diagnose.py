"""Post-seal failure decomposition; no candidate edits or API calls."""
from analyze import *


def main(out):
    scores=load(out/'SCORES.json');rows=load(out/'COHORT.json')
    raw={r['case']:r for r in load(REFERENCE/'PREDICTIONS_FROZEN.json')['predictions']}
    packed={r['case']:r for r in load(out/'PREDICTIONS_FROZEN.json')['predictions']}
    owners={r['case']:r for r in load(out/'RAW_OWNER_FROZEN.json')['predictions']}
    labeldir=REFERENCE/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
    normalize=official_functions(['normalize_category'])['normalize_category'];categories=official_categories()
    def parts(value):
        errors=(value or {}).get('errors',[]);locations=[e.get('location','') for e in errors]
        cats=[normalize(e.get('category'),categories) for e in errors if e.get('category')]
        return set(locations),set(zip(locations,cats))
    details=[]
    for row in rows:
        case=row['case'];truth=load(labeldir/normal['effective_relative_path'] if case==normal['case'] else labeldir/(case+'.json'))
        _,gold=parts(truth)
        predictions=dict(raw_identity=raw.get(case,{}).get('prediction'),raw_owner=owners[case]['prediction'],
            packed_identity=packed.get(case,{}).get('prediction'),packed_owner=packed.get(case,{}).get('owner_prediction'))
        detail=dict(case=case,domain=row['domain'])
        for arm,prediction in predictions.items():
            locations,pairs=parts(prediction);missed=gold-pairs
            detail[arm]=dict(gold_pairs=len(gold),correct_pairs=len(gold&pairs),predicted_pairs=len(pairs),
                missed_location_pairs=sum(loc not in locations for loc,cat in missed),
                wrong_category_at_found_location=sum(loc in locations for loc,cat in missed),extra_predicted_pairs=len(pairs-gold))
            assert detail[arm]['correct_pairs']+detail[arm]['missed_location_pairs']+detail[arm]['wrong_category_at_found_location']==len(gold)
        details.append(detail)
    totals={domain:{arm:{key:sum(r[arm][key] for r in details if domain=='ALL' or r['domain']==domain) for key in details[0][arm]} for arm in ARMS} for domain in ('GAIA','SWE Bench','ALL')}
    interaction={domain:paired([r['raw_owner']['joint'] for r in scores['per_case'] if domain=='ALL' or r['domain']==domain],
        [r['packed_owner']['joint'] for r in scores['per_case'] if domain=='ALL' or r['domain']==domain]) for domain in ('GAIA','SWE Bench','ALL')}
    result=dict(posthoc=True,new_model_calls=0,totals=totals,packed_owner_minus_raw_owner=interaction,per_case=details,
        interpretation='Error-location/category set counts, not pertrace-average metrics. Prospective candidate already sealed; this diagnostic now exposes these128 to development. No new independent holdout claim for later tuning. Compression is a different model request and has single-run variation; do not attribute each loss solely to compression.')
    save(out/'FAILURE_DECOMPOSITION.json',result);print(canonical({k:v for k,v in result.items() if k!='per_case'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.out)
