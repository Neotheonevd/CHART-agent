"""Cross-check pooled scores against the complete pinned original CLI function."""
from contextlib import redirect_stdout
import io
import warnings
from analyze import *
from score_reference import official_main


def main(out):
    result=load(out/'SCORES.json');rows=load(out/'COHORT.json')
    packed={r['case']:r for r in load(out/'PREDICTIONS_FROZEN.json')['predictions']}
    raw={r['case']:r for r in load(REFERENCE/'PREDICTIONS_FROZEN.json')['predictions']}
    owners={r['case']:r for r in load(out/'RAW_OWNER_FROZEN.json')['predictions']}
    percase={r['case']:r for r in result['per_case']}
    normal=load(REFERENCE/'scoring_labels/SYNTAX_NORMALIZATION.json')
    area=out/'original_main_crosscheck';area.mkdir(exist_ok=False)
    golds={name:area/name for name in ('unmodified_gold','syntax_normalized_gold')}
    for folder in golds.values():folder.mkdir()
    for row in rows:
        case=row['case'];source=REFERENCE/'scoring_labels'/(case+'.json')
        (golds['unmodified_gold']/(case+'.json')).write_bytes(source.read_bytes())
        effective=REFERENCE/'scoring_labels'/normal['effective_relative_path'] if case==normal['case'] else source
        (golds['syntax_normalized_gold']/(case+'.json')).write_bytes(effective.read_bytes())
    checks={};native=official_main();calculate=official_functions(['calculate_metrics','normalize_category'])['calculate_metrics'];categories=official_categories()
    for arm in ARMS:
        generated=area/arm;generated.mkdir();predictions={}
        for row in rows:
            case=row['case'];record=(raw if arm.startswith('raw') else packed).get(case,{})
            if record.get('status')!='parsed':continue
            prediction=record.get('prediction') if arm.endswith('identity') else owners[case]['prediction'] if arm=='raw_owner' else record['owner_prediction']
            predictions[case]=prediction
            if arm.endswith('identity'):
                source=(REFERENCE if arm.startswith('raw') else out)/case/'RAW_MODEL_OUTPUT.txt'
                (generated/(case+'.txt')).write_bytes(source.read_bytes())
            else:save(generated/(case+'.txt'),prediction)
            # Official main matches the gold filename, even when content is text.
            (generated/(case+'.txt')).rename(generated/(case+'.json'))
        checks[arm]={}
        for variant,gold in golds.items():
            expected=[]
            for row in rows:
                case=row['case']
                if case not in predictions or percase[case][arm]['scoring_error']:continue
                if variant=='unmodified_gold' and case==normal['case']:continue
                expected.append(calculate(load(gold/(case+'.json')),predictions[case],categories))
            expected_summary=aggregate(expected);captured=io.StringIO()
            with redirect_stdout(captured),warnings.catch_warnings():
                warnings.simplefilter('ignore');actual=native(str(gold),str(generated))
            (area/(arm+'_'+variant+'.log')).write_text(captured.getvalue(),encoding='utf-8')
            clean={k:float(actual[k]) for k in ('weighted_f1','location_accuracy','joint_accuracy')}
            agrees=all(abs(clean[a]-expected_summary[b])<1e-12 for a,b in (('weighted_f1','weighted_category_f1'),('location_accuracy','location_accuracy'),('joint_accuracy','location_category_joint')))
            checks[arm][variant]=dict(n=len(expected),original=clean,agrees=agrees)
    evidence=dict(passed=all(r['agrees'] for arm in checks.values() for r in arm.values()),checks=checks,
        official_scorer_blob=SCORER_BLOB,comparison='Original main skips missing/invalid; validate its own parsed denominator, not the primary all128 denominator.',new_model_calls=0)
    save(out/'ORIGINAL_MAIN_CROSSCHECK.json',evidence);assert evidence['passed'];print(canonical(evidence))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.out)
