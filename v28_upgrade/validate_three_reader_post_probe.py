"""Native interface validation using recorded model actions, with zero API calls.

This is a host test fixture, NOT a learned policy, RSI improvement, new repair
prediction or benchmark sample. No assertion contents or task-id fault clues are
used; only a previously observed plan and previously observed public query.
"""
from types import SimpleNamespace

from run_attribution import save
from run_capability_pilot import read, study, sha
from run_three_capability_trial import make_env
from v28_rsi.capability_agent import SkillAPI
from v28_rsi.program_agent import ProgramAgent, InvocationAPI
from v28_rsi.program_runtime import ImprovementProgram


if __name__ == '__main__':
    source = study('three_capability_real_65')
    assert sha(source / 'PREDICTIONS.json') == read(source / 'PREDICTIONS_FROZEN.json')['predictions_sha256']
    row = read(source / 'COHORT.json')['repair'][0]
    records = read(source / 'repair/0/fixed_three/RESULT.json')['records']
    receipt = next(e['receipt'] for e in records if e.get('stage') == 'actual_evaluation')
    query = next(e['query'] for e in records if e.get('stage') == 'read_only_tool_observation'
                 and e['query']['name'] == 'can_send_mms')
    class NoModel:
        config = SimpleNamespace(max_total_tokens=600000)
        def generate(self, *_): raise AssertionError('No model requests in native validation')
    engine = ProgramAgent(NoModel(), phase='repair', env=make_env(row), max_calls=1,
        max_replays=2, max_queries=1, contrastive_repair=True, evidence_feedback=True)
    program = ImprovementProgram('def improve(ctx, api):\n    return api.diagnose_after(ctx["query"], ctx["proposal_id"])\n\ndef revise(ctx, api):\n    return {"source":None}\n')
    api = InvocationAPI(engine, program, 'native_interface_fixture')
    observed = api.evaluate(receipt['proposal'])
    # Match the actual next-round Reader lifetime, not the evaluator invocation.
    api = InvocationAPI(engine, program, 'native_fresh_reader_fixture')
    result = program.run('improve', {'query': query, 'proposal_id': observed['proposal_id']}, SkillAPI(api, 'reader'))
    assert engine.replays == 2 and engine.diagnostic_queries == 1 and engine.calls == 0
    save(source.parent.parent / 'THREE_READER_POST_NATIVE_VALIDATION.json', {
        'source_prediction_seal': sha(source / 'PREDICTIONS_FROZEN.json'),
        'source_result_sha256': sha(source / 'repair/0/fixed_three/RESULT.json'),
        'source_receipt_id': receipt['proposal_id'], 'query': query,
        'observation': result, 'charged_replays': engine.replays,
        'charged_queries': engine.diagnostic_queries, 'new_paid_model_requests': 0,
        'cross_invocation': True,
        'interpretation': 'Native protected fresh Reader API/charging works after an earlier evaluator invocation. Host-selected fixture, no learned-policy or RSI gain claim.'})
    print('NATIVE_READER_POST_PROBE_VALID', {'replays': engine.replays, 'queries': engine.diagnostic_queries, 'paid_calls': 0})
