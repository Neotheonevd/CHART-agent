"""Summarize completed learning ablation without exporting raw task messages."""
from collections import Counter
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def signature(message):
    # Source UUIDs, provider usage/raw receipts and timestamps are not behavior.
    return dict(role=message['role'], content=message.get('content'),
                tool_calls=[dict(name=x['name'], arguments=x['arguments']) for x in message.get('tool_calls') or []],
                name=message.get('name'), requestor=message.get('requestor'), error=message.get('error'))


def main():
    audit = load(RUN / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['completed_pairs'] == 114 and audit['pairs_sha256'] == sha(RUN / 'PAIRS.json')
    activations, changed = [], []
    for case in [x for x in audit['cases'] if x['arm'] == 'full_learning']:
        if case['policy_changed']:
            activations.append(dict(index=case['index'], case=case['case'], before=case['policy_before'], after=case['policy_after'],
                                    decision_counts=dict(Counter(x.get('decision') for x in case['source_events'])),
                                    lineage_sha256=hashlib.sha256(json.dumps(case['source_lineage'], sort_keys=True).encode()).hexdigest()))
        pair = load(RUN / case['case'] / 'PAIR_FROZEN.json')
        frozen = pair['branches']['frozen_learning']
        if frozen.get('cache'):
            continue
        full = pair['branches']['full_learning']
        histories = {arm: load(RUN / case['case'] / arm / 'LAST_TRAJECTORY.json')['messages'] for arm in ('full_learning', 'frozen_learning')}
        left, right = histories['full_learning'], histories['frozen_learning']
        first = next((i for i, (a, b) in enumerate(zip(left, right)) if signature(a) != signature(b)), min(len(left), len(right)))
        changed.append(dict(index=case['index'], case=case['case'], full_reward=full['reward'], frozen_reward=frozen['reward'],
                            full_calls=full['calls'], frozen_calls=frozen['calls'], full_tokens=full['tokens'], frozen_tokens=frozen['tokens'],
                            first_behavior_difference_index=first,
                            full_role_at_difference=left[first]['role'] if first < len(left) else None,
                            frozen_role_at_difference=right[first]['role'] if first < len(right) else None,
                            full_decision_counts=dict(Counter(x.get('decision') for x in case['source_events'])),
                            source_steps_sha256=hashlib.sha256(json.dumps(case['source_events'], sort_keys=True).encode()).hexdigest()))
    assert len(activations) == audit['source_policy_updates'] and len(changed) == audit['exact_counterfactual_changed_paths']
    report = dict(passed=True, n=114, activations=activations, changed_paths=changed,
                  arms=audit['arms'], paired=audit['paired_complete'], audit_sha256=sha(RUN / 'OFFLINE_AUDIT.json'),
                  interpretation='Real source policy updates and later path differences occurred. '
                                 'Changed frozen controls were freshly sampled from task start, so pre-policy stochastic differences can confound single-case causal attribution. '
                                 'Do not claim a policy hash change or a single score difference establishes learning benefit/harm.',
                  motivating_failure=dict(case='task_d9c7ca300a94fcf5', full=0, frozen=1,
                      observed='Full asked several checks at once, user requested one at a time; unanswered Wi-Fi Calling check never completed before escalation. '
                               'Frozen path checked and disabled Wi-Fi Calling. Public-history old next_check returned None while corrected function requests one focused check.',
                      causality='This is a diagnosed source guard omission. Environmental deletion experiment separately tests realized action dependencies; '
                                'neither proves that cross-task learning alone caused the loss.'))
    save(ROOT / 'reports/TAU2_FULL_CERI114_DIAGNOSIS_20261117.json', report)
    save(ROOT / 'reports/TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json', dict(completed_pairs=114,
         activations=activations, changed_native_paths=len(changed), audit_sha256=report['audit_sha256']))
    print(json.dumps(dict(activations=len(activations), changed_paths=len(changed), paired=report['paired'], arms=report['arms'])))


if __name__ == '__main__':
    main()
