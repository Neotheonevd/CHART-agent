"""No-network checks for the actual paid-experiment boundary."""
import pytest

from run_three_capability_trial import Model, BoundedEnvironment, register_cached_completions
from run_attribution import save


class Gate:
    stop = False
    def __init__(self):
        from pathlib import Path
        self.dispatched = []
        self.out = Path(__file__).resolve().parents[1] / 'tmp' / 'unit_nonexistent_gate_root'
    def generate(self, folder, request):
        self.dispatched.append(request)
        save(folder / 'CACHE.json', {'logical_tokens': 100, 'reused_from': 'fixture'})
        return {'fixture': True}
    def accounting(self, folder): return {'logical_tokens': 100}


def request():
    return {'messages': [{'role': 'system', 'content': 'Return JSON for this offline fixture'},
                         {'role': 'user', 'content': 'offline fixture'}]}


def test_exact_cache_is_logically_charged_and_call_ceiling_stops_dispatch(tmp_path):
    gate = Gate()
    model = Model(gate, tmp_path, calls=1)
    assert model.generate(request()) == {'fixture': True}
    assert model.used_tokens == 100 and model.last_reuse
    with pytest.raises(RuntimeError): model.generate(request())
    assert len(gate.dispatched) == 1


def test_unresolved_or_token_limit_never_dispatches(tmp_path):
    gate = Gate()
    model = Model(gate, tmp_path, token_cap=1)
    with pytest.raises(RuntimeError): model.generate(request())
    assert not gate.dispatched
    gate.stop = True
    model = Model(gate, tmp_path / 'blocked')
    with pytest.raises(RuntimeError): model.generate(request())
    assert not gate.dispatched


class Environment:
    def execute(self, changes=()): return {'observed_changes': changes}
    def diagnose(self, *args, **kwargs): return {'observed': True}
    def diagnose_after(self, *args, **kwargs): return {'observed': True, 'scope': 'after'}


def test_baseline_tools_have_real_caps_and_empty_test_is_charged():
    env = BoundedEnvironment(Environment(), replay_cap=1, query_cap=1)
    env.execute()  # Initial observation is common setup, not an intervention.
    env.execute([])
    with pytest.raises(RuntimeError): env.execute([])
    env.diagnose('fixture', {}, 'user')
    with pytest.raises(RuntimeError): env.diagnose('fixture', {}, 'user')
    assert env.replays == env.queries == 1


def test_post_intervention_probe_is_charged_as_both_replay_and_query():
    env = BoundedEnvironment(Environment(), replay_cap=1, query_cap=1)
    assert env.diagnose_after([], 'fixture', {}, 'user')['scope'] == 'after'
    assert env.replays == env.queries == 1
    with pytest.raises(RuntimeError): env.diagnose_after([], 'fixture', {}, 'user')


def test_transitive_complete_cache_is_reused_without_a_physical_receipt(tmp_path):
    from types import SimpleNamespace
    from v28_rsi.core import digest
    from run_three_capability_trial import sha
    folder = tmp_path / 'cache_hit'
    model = Model(Gate(), tmp_path)
    key = digest(model.prepare(request())[0])
    save(folder / 'REQUEST.json', request())
    save(folder / 'RESULT.json', {'complete': True})
    save(folder / 'CACHE.json', {'request_hash': key, 'logical_tokens': 123, 'reused_from': 'original_complete'})
    pins = {p.relative_to(tmp_path).as_posix(): sha(p) for p in folder.glob('*.json')}
    gate = SimpleNamespace(bank={}, invalid_bank={})
    register_cached_completions(tmp_path, pins, gate)
    assert gate.bank[key][:2] == ({'complete': True}, 123)
