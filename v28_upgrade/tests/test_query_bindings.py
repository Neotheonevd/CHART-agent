from types import SimpleNamespace
from v28_rsi.query_bindings import unbound_query_fields
from v28_rsi.capability_agent import SkillAPI


def agent():
    return SimpleNamespace(env=SimpleNamespace(public_instructions={'known_info': 'A public phone anchor'}),
        initial_public_diagnostics={}, records=[], diagnostic_queries=0)


def query(value):
    return {'name': 'get_data_usage', 'arguments': {'customer_id': value}}


def test_model_prose_attempted_arguments_and_failed_lookups_do_not_bind_ids():
    a = agent()
    a.records = [{'stage': 'capability_execution', 'result': {'customer_id': 'EXAMPLE'}},
        {'stage': 'read_only_tool_observation', 'query': query('EXAMPLE'),
         'observation': {'text': 'Customer EXAMPLE not found'}}]
    assert unbound_query_fields(a, query('EXAMPLE')) == ['customer_id']
    a.records.append({'stage': 'read_only_tool_observation',
        'observation': {'text': '{"customer_id":"ACTUAL","line_ids":["LINE-A"]}'}})
    assert unbound_query_fields(a, query('ACTUAL')) == []
    assert unbound_query_fields(a, query('ACT')) == ['customer_id']


def test_guard_rejection_costs_one_attempt_and_never_calls_the_world():
    a = agent()
    class Inner:
        diagnostic_queries = 0
        program = SimpleNamespace(hash='fixture')
        stage = 'fixture'
        def __init__(self): self.agent = a; self.real_calls = 0
        def budget(self): return {'diagnostic_queries': 2 - a.diagnostic_queries}
        def diagnose(self, q): self.real_calls += 1; return {'real_observation': True}
    inner = Inner()
    result = SkillAPI(inner, 'reader').diagnose(query('EXAMPLE'))
    assert result['not_executed'] and inner.real_calls == 0 and a.diagnostic_queries == 1
    assert a.records[-1]['world_observation'] is False
    a.records.append({'stage': 'read_only_tool_observation', 'observation': {'text': '{"customer_id":"ACTUAL"}'}})
    assert SkillAPI(inner, 'reader').diagnose(query('ACTUAL')) == {'real_observation': True}
    assert inner.real_calls == 1
