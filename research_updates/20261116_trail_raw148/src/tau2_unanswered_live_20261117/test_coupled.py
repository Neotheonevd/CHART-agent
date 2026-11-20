"""Transport and remaining-budget checks; never sends a model request."""
from coupled import *
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace


class CouplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='test_coupled_', dir=ROOT / 'runs')
        self.folder = Path(self.tmp.name)
        self.p = dict(max_native_calls=122, max_native_tokens=2500000,
                      role_call_caps=dict(agent=60, user=60, judge=2),
                      role_token_caps=dict(agent=1200000, user=1200000, judge=100000))
        self.messages = [N.messages.UserMessage(role='user', content='A public request')]
        self.req = request('deepseek-flash', self.messages, audit_role='agent')
        self.answer = N.messages.AssistantMessage(role='assistant', content='A recorded response',
                                                usage=dict(prompt_tokens=6, completion_tokens=4, total_tokens=10))
        part = self.folder / 'parent/network/calls/call_0001_agent'
        save(part / 'REQUEST.json', self.req)
        save(part / 'NATIVE_MESSAGE.json', self.answer.model_dump(mode='json'))
        self.live_parameters = []
        outer = self

        class FakeLive:
            def __init__(self, folder, **kwargs):
                outer.live_parameters.append(kwargs)
                self.folder = folder
                self.provider = SimpleNamespace(calls=0, used_tokens=0, unknown_reserved_tokens=0)
                self.role_counts = {r: 0 for r in kwargs['role_caps']}

            def generate(self, *args, **kwargs):
                req = request(*args, **kwargs)
                role = req['audit_role']
                self.provider.calls += 1
                self.provider.used_tokens += 10
                self.role_counts[role] += 1
                call = self.folder / 'calls' / ('call_' + str(self.provider.calls).zfill(4) + '_' + role)
                save(call / 'REQUEST.json', req)
                save(call / 'NATIVE_MESSAGE.json', outer.answer.model_dump(mode='json'))
                return outer.answer.model_copy(deep=True)

        self.bridge = CoupledBridge(self.folder / 'child', self.folder / 'parent', self.p, live_factory=FakeLive)

    def tearDown(self):
        self.tmp.cleanup()

    def test_equal_request_uses_recorded_message_without_provider(self):
        self.bridge.generate('deepseek-flash', self.messages, audit_role='agent')
        self.assertIsNone(self.bridge.live)
        self.assertEqual(self.bridge.accounting()['cached_tokens'], 10)

    def test_new_request_deducts_common_prefix_calls_and_tokens(self):
        self.bridge.generate('deepseek-flash', self.messages, audit_role='agent')
        self.bridge.generate('deepseek-flash', [N.messages.UserMessage(role='user', content='Different')], audit_role='agent')
        options = self.live_parameters[0]
        self.assertEqual(options['max_calls'], 121)
        self.assertEqual(options['max_total_tokens'], 2499990)
        self.assertEqual(options['role_caps']['agent'], 59)
        self.assertEqual(options['role_token_caps']['agent'], 1199990)

    def test_mismatch_never_reenters_cache(self):
        different = [N.messages.UserMessage(role='user', content='Different')]
        self.bridge.generate('deepseek-flash', different, audit_role='agent')
        self.bridge.generate('deepseek-flash', self.messages, audit_role='agent')
        self.assertEqual(self.bridge.accounting()['cached_calls'], 0)
        self.assertEqual(self.bridge.accounting()['new_calls'], 2)

    def test_native_divergence_blocks_even_equal_model_request(self):
        self.bridge.stop_prefix('changed_native_action')
        self.bridge.generate('deepseek-flash', self.messages, audit_role='agent')
        self.assertEqual(self.bridge.accounting()['cached_calls'], 0)

    def test_changed_frozen_response_fails_sequence_integrity(self):
        self.bridge.generate('deepseek-flash', self.messages, audit_role='agent')
        part = self.folder / 'parent/network/calls/call_0001_agent/NATIVE_MESSAGE.json'
        save(part, dict(tampered=True))
        with self.assertRaises(AssertionError):
            SequenceReplay(self.folder / 'child')


def native_preflight(out):
    """Exercise coupling on whole native paths with the correction disabled."""
    out.mkdir(parents=True, exist_ok=False)
    import study_full
    p, rows = study_full.verify(BASE)
    records = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(correction, 'active', nullcontext))
        for name in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline preflight')))
        for index in (0, 83, 84):
            row = rows[index]
            folder = out / row['case']
            result = run_case(folder, row, p)
            assert result['status'] == 'scored' and result['new_calls'] == 0 and result['prefix_end'] is None, result
            assert checkpoint(folder) == checkpoint(BASE / row['case'] / 'full_learning')
            assert result['reward'] == load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')['reward']
            replay = replay_case(folder, row)
            records.append(dict(index=index, reward=result['reward'], cached_calls=result['calls'], exact_replay=replay['passed']))
    report = dict(passed=True, new_model_calls=0, cases=records,
                  tests='Complete native coupling with correction disabled, including original failure; exact requests, state hashes, source feedback and scores retained.')
    save(out / 'RESULT.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'native':
        native_preflight(Path(sys.argv[2]).resolve())
    else:
        unittest.main()
