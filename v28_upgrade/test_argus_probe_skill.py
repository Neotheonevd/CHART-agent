"""Checks for the paired probe contract and the evidence visibility ablation."""

import copy
import json
from pathlib import Path

import pytest

from draft_rsi import relation_experiment as runtime
from draft_rsi.probe_skill import ProbeTrial
from draft_rsi.relation_revision import initial_active_policy


@pytest.mark.parametrize('mode,losses,expected', [('fixed', 0, 0), ('evolving', 0, 1), ('evolving', 1, 0)])
def test_only_prospective_pair_gains_promote_a_probe(mode, losses, expected):
    trial = ProbeTrial(mode, {'skill': initial_active_policy(), 'probe_evidence': True})
    original = trial.active_hash
    fact = {'kind': 'precondition'}
    action = {'op': 'read_original', 'anchor': 'requested', 'scope': 'full', 'required': True}
    draft = trial.propose_probe({'base_hash': original, 'kind': fact['kind'], 'action': action}, [{'dispute': fact}])
    assert draft['validation'] == 'pending' and trial.active_hash == original
    assert trial.shadow_action({'kind': 'origin'}) is None
    for parent, child in [(False, True), (False, True), (bool(losses), False), (False, False)]:
        trial.record_pair({'parent_separates': parent, 'child_separates': child})
    assert trial.updates == expected
    assert (trial.active_hash != original) == bool(expected)
    assert trial.inherited_drafts[-1]['losses'] == losses
    assert trial.active_policy['probes'][fact['kind']]['op'] == ('read_original' if expected else 'failure_backtrace')


@pytest.mark.parametrize('paired',[False,True])
def test_masked_run_keeps_probe_and_budget_but_hides_report(tmp_path, monkeypatch, paired):
    fixture = Path(__file__).parent / 'studies/argus_reader_handoff_120/workspace/runtime_contract_replay'
    corpus = json.loads((fixture / 'FIXTURE.json').read_text(encoding='utf-8'))
    item = next(row for row in corpus['rows'] if row['completed_model_outputs']['before'].get('dispute'))
    responses = item['completed_model_outputs']
    seed = copy.deepcopy(corpus['skill'])
    kind = responses['before']['dispute']['kind']
    seed['reader'][kind] = [{'op': 'read_original', 'anchor': 'requested', 'scope': 'full', 'required': True}]
    row = {'case': 'offline-probe-replay', 'request': item['request'], 'incumbent': item['incumbent'],
           'source_path': str(fixture / item['public_file'])}
    monkeypatch.setattr(runtime, '_trial', None)
    calls_by_mode = []
    for expose in (False, True):
        runtime.configure_trial('fixed', {'skill': seed, 'probe_evidence': expose, 'update_after': []})
        if paired:
            draft = runtime._trial.propose_probe({'base_hash': runtime._trial.active_hash, 'kind': kind,
                'action': {'op':'failure_backtrace','anchor':'failure','scope':'full','required':True}},
                [{'dispute': {'kind': kind}}])
            assert draft['validation'] == 'pending'
        calls = []

        class ReplayGate:
            def generate(self, folder, request, output=4096):
                stage = folder.name
                payload = json.loads(request['messages'][1]['content'])
                calls.append((stage, payload))
                assert len(calls) <= 3
                if stage == 'judge':
                    def report(quotes):
                        ids = [quotes[0]['id']] if quotes else []
                        return {'incumbent': {'status': 'contradicted' if ids else 'unknown', 'locators': ids},
                                'alternative': {'status': 'supported' if ids else 'unknown', 'locators': ids}}
                    if paired:
                        assert set(payload)=={'incumbent_prediction','alternative_prediction','quote_groups'}
                        groups=payload['quote_groups']
                        assert all(q['id'].startswith(label+'_') for label,qs in groups.items() for q in qs)
                        return {label:report(qs) for label,qs in groups.items()}
                    assert set(payload) <= {'incumbent_prediction', 'alternative_prediction', 'search_term', 'observed_quotes'}
                    return report(payload['observed_quotes'])
                if stage == 'after':
                    return dict(copy.deepcopy(responses['after']), decision=copy.deepcopy(responses['v28']))
                return copy.deepcopy(responses[stage])

        result = runtime.run_case(tmp_path / str(expose), ReplayGate(), row, seed, judge='always')
        assert [stage for stage, _ in calls] == ['before', 'judge', 'after'], result['errors']
        assert result['probe_judgment']['separating'] and result['prediction_support']['separating'] is expose
        if paired:
            assert 'probe_pair' in result and not result['probe_pair']['error']
            assert 'quote_groups' not in calls[-1][1]
            assert all(h.startswith('r') for h in result['probe_judgment']['alternative_locators'])
        assert not result.get('scored_reattribution')
        assert result['evidence_exposed'] is expose
        calls_by_mode.append(calls)
    masked, visible = calls_by_mode
    assert masked[:2] == visible[:2]
    assert {k: v for k, v in masked[-1][1].items() if k != 'independent_evidence'} == {
        k: v for k, v in visible[-1][1].items() if k != 'independent_evidence'}
