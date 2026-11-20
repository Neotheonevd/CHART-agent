"""Freeze all independent removals before checking native-path compatibility."""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_permission_obligation_20261117'))
import study_obligation as OStudy
from study_obligation import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
import policies as V

OWN = Path(__file__).resolve().parent
PARENT = ROOT / 'runs/tau2_permission_obligation114_live_20261117_01'
PROGRESS = OStudy.PARENT
STOP = T.STOP
TARGET = ROOT / 'runs/tau2_permission_progress_regression1_20261117_01'
VARIANTS = tuple(V.FLAGS)


def source_pins():
    files = [OWN / name for name in ('policies.py', 'test_policies.py', 'probe_ablations.py')]
    return {**OStudy.source_pins(), **{str(f.relative_to(ROOT)): sha(f) for f in files}}


def reference_data():
    p, rows = OStudy.verify(PARENT)
    sealed(PARENT, 'STUDY_FROZEN.json')
    audits = {key: load(folder / 'OFFLINE_AUDIT.json') for key, folder in (('full', PARENT), ('progress', PROGRESS))}
    assert audits['full']['passed'] and audits['full']['n'] == audits['full']['solved'] == 114
    assert audits['progress']['passed'] and audits['progress']['candidate_solved'] == 113
    summaries = {key: load(folder / 'SUMMARY.json') for key, folder in (('full', PARENT), ('progress', PROGRESS))}
    options = []
    for row in rows:
        index = row['index']
        choices = [ROOT / summaries[key]['per_case'][index]['reference'] for key in ('full', 'progress')]
        choices.append(BASE / row['case'] / 'full_learning')
        older = STOP / row['case']
        if (older / 'CASE_FROZEN.json').exists():
            assert load(older / 'CASE_SUMMARY.json')['status'] == 'scored'
            choices.append(older)
        older = TARGET / row['case']
        if (older / 'CASE_SUMMARY.json').exists():
            assert load(older / 'CASE_SUMMARY.json')['status'] == 'scored'
            choices.append(older)
        options.append(list(dict.fromkeys(str(f.relative_to(ROOT)) for f in choices)))
    reference_pins = {str(path.relative_to(ROOT)): sha(path) for path in (
        PARENT / 'OFFLINE_AUDIT.json', PARENT / 'SUMMARY.json', PARENT / 'STUDY_FROZEN.json',
        PROGRESS / 'OFFLINE_AUDIT.json', PROGRESS / 'SUMMARY.json', PROGRESS / 'STUDY_FROZEN.json',
        STOP / 'STOP_STUDY_FROZEN.json', TARGET / 'FROZEN.json', BASE / 'OFFLINE_AUDIT.json')}
    return p, rows, audits, reference_pins, options


def prepare(out):
    parent, rows, audits, refs, options = reference_data()
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    p = {key: parent[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    p.update(n=114, code=source_pins(), variants=list(VARIANTS), flags={k: list(v) for k, v in V.FLAGS.items()},
             mechanism_names=list(V.MECHANISMS), references=refs, reference_options=options, new_model_calls=0,
             parser_contract='The exact public per-permission observation parser remains shared infrastructure for semantic progress and bounded action selection. no_permission_facts restores only upstream planner facts/report_facts/permission graph evidence. no_progress_guard retains observed state for the independent action selector but removes both redundant-probe suppression guards.',
             independent_removal='Each arm disables exactly one mechanism relative to the same full114 candidate. full is an equality canary; no_permission_action also has a previous complete113 reference. No cumulative deletion and no label-conditioned policy selection.',
             source_order='Full candidate path; progress-only candidate path; original full-learning path; completed prior permission-correction path; completed targeted progress path. Deduplicate exact folders, retain first wholly matching path, regardless of reward.',
             checkpoint='Original full-learning before-task state for each arm/case. Candidate feedback recorded separately, not propagated across these conditional comparisons.',
             live_budget_rule='Later live study must freeze every changed arm/case before calls. A precisely replayed known local role-call/token cap is an absorbing failure for task completion under that cap; never retry it. Native ALL remains null when no native terminal trajectory exists. Unknown transport/evaluator/local errors stop the study. Keep denominators114 and report native-scored coverage separately.',
             distinction='Engineering mechanism ablations only. Core explanation-graph/local-competition/RSI removals and chronological learning validation remain separate required work.',
             limitations='Public development cohort already exposed. Exact historical-response coupling is not independent sampling or a fresh online RSI/SOTA score.')
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, n=114, variants=list(VARIANTS), new_calls=0)))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert p['code'] == source_pins() and p['flags'] == {k: list(v) for k, v in V.FLAGS.items()}
    parent, rows, audits, refs, options = reference_data()
    assert refs == p['references'] and options == p['reference_options']
    return p, rows, audits


def replay_reference(folder, row, variant):
    proxy = SimpleNamespace(active=lambda: V.active(variant))
    with patch.object(F, 'progress', proxy):
        return F.replay_reference(folder, row)


def run(out):
    p, rows, audits = verify(out)
    assert not (out / 'STARTED.json').exists()
    save(out / 'STARTED.json', dict(pid=os.getpid(), protocol_sha256=sha(out / 'PROTOCOL.json')))
    records = []
    for row, options in zip(rows, p['reference_options'], strict=True):
        item = dict(index=row['index'], case=row['case'], variants={})
        for variant in VARIANTS:
            attempts, selected = [], None
            for rel in options:
                folder = ROOT / rel
                try:
                    proof = replay_reference(folder, row, variant)
                except A.ReplayMismatch as exc:
                    attempts.append(dict(reference=rel, divergence=exc.kind))
                    continue
                budget = logical_budget(folder, p)
                selected = dict(reference=rel, reward=proof['reward'], **budget,
                                experience_sha256=digest(proof['experience']),
                                feedback_changed=proof['experience']['native_feedback'] != checkpoint(folder)['native_feedback'],
                                after_state_changed=proof['experience']['after'] != checkpoint(folder)['after'])
                if variant == 'full':
                    expected = audits['full']['per_case'][row['index']]
                    assert digest(proof['experience']) == expected['experience_sha256']
                    assert proof['reward'] == expected['reward'] and budget['calls'] == expected['calls']
                    assert rel == options[0], 'Full must match immediate parent, never fallback to another result'
                attempts.append(dict(reference=rel, divergence=None))
                break
            item['variants'][variant] = dict(needs_live=selected is None, selected=selected, attempts=attempts)
        assert item['variants']['full']['selected'] is not None
        records.append(item)
        save(out / 'RECORDS_PARTIAL.json', records)
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(dict(probed=len(records), new_calls=0,
                changed={name: sum(x['variants'][name]['needs_live'] for x in records) for name in VARIANTS})), flush=True)
    summaries = {}
    for variant in VARIANTS:
        values = [x['variants'][variant] for x in records]
        summaries[variant] = dict(changed_indices=[x['index'] for x in records if x['variants'][variant]['needs_live']],
                                  reusable=sum(x['selected'] is not None for x in values),
                                  known_successes=sum(x['selected'] is not None and x['selected']['reward'] == 1 for x in values),
                                  full_score_known=all(x['selected'] is not None for x in values))
    assert summaries['full']['known_successes'] == 114 and not summaries['full']['changed_indices']
    assert not summaries['no_permission_action']['changed_indices'] and summaries['no_permission_action']['known_successes'] == 113
    result = dict(passed=True, n=114, new_calls=0, variants=summaries, per_case=records,
                  protocol_sha256=sha(out / 'PROTOCOL.json'), limitations=p['limitations'])
    save(out / 'RESULT.json', result)
    save(out / 'DONE.json', dict(result_sha256=sha(out / 'RESULT.json'), passed=True))
    save(ROOT / 'reports/TAU2_INDEPENDENT_ABLATION114_IMPACT_20261117.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'probe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else run)(args.out.resolve())
