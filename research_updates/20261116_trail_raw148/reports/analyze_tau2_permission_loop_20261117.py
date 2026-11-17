"""Distinguish the active repeat controller from a falsified alias hypothesis."""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tau2_permission_progress_20261117'))
import progress as P
from adapter import PlannerExperience, PROFILE, checkpoint, unpack, sha, load, save
sys.path.insert(0, str(ROOT / 'src/tau2_permission_action_identity_20261117'))
import guard as alias


def main():
    history = alias.stopped_public_history()[:-1]
    out = ROOT / 'runs/tau2_permission_completeness114_live_20261117_01'
    audit = load(out / 'STOP_AUDIT.json')
    case = audit['stopped_case']['case']
    stream = PlannerExperience(PROFILE)
    vars(stream).update(unpack(checkpoint(ROOT / 'runs/tau2_full_ceri114_compat_20261117_01' / case / 'full_learning')['before']['state']))
    with P.I.active(unanswered=True):
        before = P.I.checks.revision_for(history, 'mms')
        old_plan = P.I.planner.propose_probe(before, stream)
        old_check = P.I.checks.next_check(history)
    with alias.active():
        alias_check = P.I.checks.next_check(history)
    with P.active():
        after = P.I.checks.revision_for(history, 'mms')
        new_plan = P.I.planner.propose_probe(after, stream)
        new_check = P.I.checks.next_check(history)
    assert old_check == alias_check and old_check['check'] == 'mms_retest'
    assert old_plan[0] == 'permissions' and new_plan[0] != 'permissions'
    assert before.facts == after.facts and after.facts['permissions'][1] == 'partial'
    result = dict(passed=True, case=case, new_model_calls=0, source_stop_audit_sha256=sha(out / 'STOP_AUDIT.json'),
                  source_frozen_sha256=sha(out / 'STOP_STUDY_FROZEN.json'),
                  original_planner=old_plan, original_pre_escalation=old_check, alias_only_pre_escalation=alias_check,
                  progress_planner=new_plan, progress_pre_escalation=new_check,
                  facts_preserved=before.facts == after.facts, progress_receipt=after.permission_probe_progress,
                  original_bound_questions=audit['stopped_case']['repeated_bound_permission_questions'],
                  rejected_hypothesis='The alias-only change failed its recorded-loop test (5/6 pass,1 fail). The pre-escalation selector '
                                      'returned mms_retest, while the actual earlier planner kept choosing permissions. Alias mismatch alone did not explain this loop.',
                  confirmed_function_mechanism='propose_probe treats a later partial-report timestamp as fresh eligibility, even when the per-permission '
                                              'observed state is identical. The repeated check refreshes the timestamp and selects itself again.',
                  correction='Compare the semantic permission state at the most recent question with the current reported state. '
                             'Do not reopen unchanged partial evidence in either selector; preserve all facts/provenance. New partial information remains eligible.',
                  tests=dict(permission_v2=18, progress_guard=8, alias_only=dict(passed=5, failed=1)),
                  supersedes='Only the suggested next/root-cause text in STOP_AUDIT.json. Its native replay,21 repeated checks,budget/usage and incomplete-cohort counts remain valid.',
                  limitation='Function-level source diagnosis and tests; targeted real regression result is separate and is not a full114 score.')
    save(ROOT / 'reports/TAU2_PERMISSION_LOOP_CONTROLLER_DIAGNOSIS_20261117.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('original_planner', 'progress_planner')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
