"""Diagnose the sealed full-cohort loss; hidden evaluator facts stay post hoc."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tau2_progress_full114_20261117'))
import full_study as S
import json

RUN = ROOT / 'runs/tau2_progress_full114_live_20261117_01'


def main():
    audit, summary = S.load(RUN / 'OFFLINE_AUDIT.json'), S.load(RUN / 'SUMMARY.json')
    assert audit['passed'] and audit['n'] == summary['scored'] == 114
    assert audit['summary_sha256'] == S.sha(RUN / 'SUMMARY.json')
    S.sealed(RUN, 'STUDY_FROZEN.json')
    cohort = S.load(S.BASE / 'COHORT.json')
    records = []
    for case in summary['paired']['losses']:
        row = next(row for row in cohort if row['case'] == case)
        folder = RUN / case
        raw = S.load(folder / 'LAST_TRAJECTORY.json')['messages']
        classes = {'assistant': S.N.messages.AssistantMessage, 'user': S.N.messages.UserMessage,
                   'tool': S.N.messages.ToolMessage, 'system': S.N.messages.SystemMessage}
        messages = [classes[item['role']].model_validate(item) for item in raw]
        stop = next(i for i, item in enumerate(raw) if item['role'] == 'assistant'
                    and any(call['name'] == 'transfer_to_human_agents' for call in item.get('tool_calls') or []))
        public = S.visible_messages(messages[:stop])
        permission_reports = []
        for index, message in enumerate(public):
            if message.role == 'user' and message.content:
                events = S.progress.I.observations(message.content)
                if events:
                    permission_reports.append(dict(public_turn=index, native_turn=messages.index(message),
                                                   text=message.content, observations=events))
        stream = S.C.starting_stream(row)
        with S.progress.active():
            revision = S.progress.I.checks.revision_for(public, 'mms')
            next_check = S.progress.I.checks.next_check(public)
            route, hint, decision = S.progress.I.planner.propose_probe(revision, stream)
        simulated = S.load(folder / 'EVALUATED_SIMULATION.json')
        failed_actions = [item['action']['name'] for item in simulated['reward_info']['action_checks']
                          if not item['action_match']]
        assert revision.facts['permissions'][1] == 'partial'
        assert revision.permission_probe_progress['current_states'] == {'storage': 'granted', 'sms': 'unknown'}
        assert revision.stalled_probes == ('permissions',)
        assert route is None and hint is None and next_check is None
        records.append(dict(case=case, index=row['index'], reward=0, termination='user_stop',
                            permission_reports=permission_reports,
                            public_permission_fact=revision.facts['permissions'],
                            semantic_progress=revision.permission_probe_progress,
                            proposed_probe=route, revision_hint=hint, planner_decision=decision, next_check=next_check,
                            final_action='transfer_to_human_agents',
                            posthoc_only_failed_action_matches=failed_actions,
                            posthoc_only_environment_goal_met=False,
                            source_trajectory_sha256=S.sha(folder / 'LAST_TRAJECTORY.json'),
                            source_case_summary_sha256=S.sha(folder / 'CASE_SUMMARY.json'),
                            diagnosis='Public facts correctly retain SMS unknown/storage granted. After no-information repeated reads, both selectors defer and produce no unresolved-prerequisite hint. The model later asserts all prerequisites are met and escalates. Loop prevention alone does not establish the required permission.'))
    original = S.load(S.BASE / 'OFFLINE_AUDIT.json')
    result = dict(passed=True, n=114, candidate_solved=summary['candidate_solved'], parent_solved=summary['parent_solved'],
                  paired=summary['paired'], new_calls=summary['new_calls'], new_tokens=summary['new_tokens'],
                  logical_calls=summary['candidate_logical_calls'], logical_tokens=summary['candidate_logical_tokens'],
                  decision='reject_as_accuracy_improvement; retain original full-learning reference',
                  losses=records, source_audit_sha256=S.sha(RUN / 'OFFLINE_AUDIT.json'),
                  native_parent_audit_sha256=S.sha(S.BASE / 'OFFLINE_AUDIT.json'),
                  next_hypothesis='When a required prerequisite remains explicitly unconfirmed after a no-progress check, preserve the uncertainty in the actual next action request. Use a bounded single-permission verification or supported user-assisted action, then retest; never invent a denied/clear observation or repeat the same broad probe.',
                  acceptance='Before any new cohort claim, test both known regressions and near-miss cases: granted, denied, unavailable, intention only, explicit transfer, and success. Freeze one policy across all114 and retain every regression. Separate source-level selector repair from online RSI claims.',
                  limitations='Post-seal diagnosis. Hidden simulator action checks are used only to diagnose this finished experiment, not consumed by an inference rule. The actual candidate needs only agent-visible messages and the public task policy. No new API calls or new score in this report.')
    S.save(ROOT / 'reports/TAU2_PROGRESS_FULL114_DIAGNOSIS_20261117.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'losses'}))


if __name__ == '__main__':
    main()
