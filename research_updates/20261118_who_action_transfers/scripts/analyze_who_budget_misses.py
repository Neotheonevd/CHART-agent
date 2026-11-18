"""Locate remaining errors after both prediction seals, without feeding scores to either policy."""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'runs'
ALLOC = ROOT / 'who_cohort_allocation184_20261118_01'
FRONT = ROOT / 'who_budget_frontier184_20261118_01'
PREV = ROOT / 'who_reopened_review184_20261118_01'
PROPOSAL = ROOT / 'who_proposal_recall184_20261118_01'


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sealed(run):
    finished = load(run/'DONE.json')
    score = load(run/'SCORES.json')
    assert finished['passed'] and finished['score_sha256'] == sha(run/'SCORES.json')
    assert finished['audit_sha256'] == score['audit_sha256'] == sha(run/'AUDIT.json')
    assert score['predictions_sha256'] == sha(run/'PREDICTIONS.json')
    cases = {r['case']: r for r in score['per_case']}
    assert len(cases) == len(score['per_case']) == 184
    return cases


def main():
    studies = {k: sealed(run) for k, run in [('allocation', ALLOC), ('frontier', FRONT), ('previous_reopens', PREV), ('earlier_proposals', PROPOSAL)]}
    base = studies['allocation']
    assert all(cases.keys() == base.keys() for cases in studies.values())
    recall = load(PROPOSAL/'COVERAGE.json')
    assert recall['after_grading'] and load(PROPOSAL/'SCORES.json')['coverage_sha256'] == sha(PROPOSAL/'COVERAGE.json')
    sources = list(recall['arms'].values())
    proposed = {cid for v in sources for cid in v['correct_in_proposal_pool']}
    shown = {cid for v in sources for cid in v['correct_reached_final']}
    assert shown <= proposed <= base.keys()
    missed = {}
    for cid, record in base.items():
        v = record['arms']['online']
        if v['joint']:
            continue
        correct_arms = {name: [k for k, x in cases[cid]['arms'].items() if x['joint']] for name, cases in studies.items()}
        missed[cid] = dict(phase=record['phase'], group=record['group'],
            error='step_only' if v['actor'] else 'actor_only' if v['step'] else 'both',
            final_correct_in={k: x for k, x in correct_arms.items() if x},
            correct_proposed_in_earlier_pool=cid in proposed, correct_reached_earlier_final=cid in shown)
    caps = {}
    for names in [('allocation',), ('allocation','frontier'), tuple(studies)]:
        rescued = [k for k, v in missed.items() if any(name in v['final_correct_in'] for name in names)]
        caps['+'.join(names)] = dict(oracle_joint=len(base)-len(missed)+len(rescued), beyond_primary=rescued)
    stages = Counter('presented_to_final' if v['correct_reached_earlier_final'] else 'proposed_only' if v['correct_proposed_in_earlier_pool'] else 'absent_from_proposals' for v in missed.values())
    result = dict(after_grading=True, reference='allocation/online', n=len(base), errors=len(missed),
        error_types=dict(Counter(v['error'] for v in missed.values())), prior_proposal_coverage=dict(stages),
        final_output_union=caps, per_case=missed, scores_sha256={p.name:sha(p/'SCORES.json') for p in [ALLOC,FRONT,PREV,PROPOSAL]},
        earlier_coverage_sha256=sha(PROPOSAL/'COVERAGE.json'), script_sha256=sha(Path(__file__)),
        scope='Oracle unions use labels post hoc and include only emitted predictions in the stated studies. Earlier proposal coverage combines seven historical arms; absence does not certify impossibility for a new proposal.')
    file=ALLOC/'FAILURE_COVERAGE.json'
    file.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print({k:v for k,v in result.items() if k in {'errors','error_types','prior_proposal_coverage','final_output_union'}})


if __name__=='__main__':
    main()
