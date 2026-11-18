"""Compute a post-score mathematical upper bound for this fixed two-route family."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/who_evidence_routing184_20261118_01'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report=load(RUN/'SCORES.json')
    assert load(RUN/'DONE.json')['score_sha256']==sha(RUN/'SCORES.json')
    assert report['predictions_sha256']==sha(RUN/'PREDICTIONS.json') and report['passed']
    rows=report['per_case']
    features=('all_represented','missing_original_step')
    pairs=Counter((row['arms']['compact']['joint'],row['arms']['expanded']['joint']) for row in rows)
    assert all(not row['arms']['compact']['joint'] and not row['arms']['expanded']['joint']
               for row in rows if row['feature']=='invalid_seed')
    fixed=[]
    for arms in product(('compact','expanded'),repeat=2):
        choice=dict(zip(features,arms,strict=True))
        count=sum(row['arms'][choice.get(row['feature'],'compact')]['joint'] for row in rows)
        fixed.append(dict(mapping=choice,joint=count))
    union=pairs[True,True]+pairs[True,False]+pairs[False,True]
    evaluation=report['summary']['evaluation']
    win=len(evaluation['learned_vs_removal']['wins'])
    loss=len(evaluation['learned_vs_removal']['losses'])
    n=win+loss
    p_two=min(1,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n) if n else 1
    numerator=evaluation['arms']['learned']['tokens']
    denominator=evaluation['arms']['learning_removed']['tokens']
    result=dict(n=len(rows),passed=True,new_calls=0,scores_sha256=sha(RUN/'SCORES.json'),
        both_right=pairs[True,True],only_compact=pairs[True,False],only_expanded=pairs[False,True],
        neither_right=pairs[False,False],fixed_feature_policies=fixed,fixed_feature_max=max(x['joint'] for x in fixed),
        arbitrary_casewise_selection_upper_bound=union,
        reported_external_reference=79,additional_correct_cases_needed_to_tie_beyond_union=max(0,79-union),
        holdout_wins=win,holdout_losses=loss,holdout_ties=evaluation['learned_vs_removal']['ties'],
        exact_two_sided_sign_p=p_two,holdout_logical_token_change=numerator/denominator-1,
        limitations='A post-score mathematical bound on the two archived completed output options. It is not an executable selector or a new score. New proposals, Reader evidence or decisions can change the bound. The external79 uses unshared raw historical traces; retain the protocol distinction.',
        interpretation='Changing when to use these same two final outputs cannot by itself reach79 on these184 frozen cases. Spend the next experiments on generating or adjudicating different candidates.')
    output=ROOT/'reports/WHO_ROUTING_CEILING_20261118.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
