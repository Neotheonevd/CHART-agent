"""Offline adapter accounting/validation checks; no HTTP requests."""
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import refresh_source_anchors as runner
from v28_rsi.core import original
from v28_rsi.terminal_sources import add_terminal_sources


class FakeProvider:
    def __init__(self, response):
        self.response = response
        self.calls = self.used_tokens = self.unknown_reserved_tokens = 0
        self.receipts = []

    def prepare(self, request):
        return request, 100

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 100
        self.receipts.append({'status':'COMPLETE'})
        self.request = copy.deepcopy(request)
        return copy.deepcopy(self.response)


def fixture(out):
    row = {'dataset':'trail','case_id':'engineering-fixture'}
    folder = out / row['dataset'] / row['case_id']
    folder.mkdir(parents=True)
    text = 'original visible prefix '+('x'*2200)+' tail commitment'
    old = original.make_request('engineering-fixture', {'task':'Observe the original action',
        'event_cards':[{'id':'original-card', 'agent':'Agent', 'recorded_speaker':'Agent',
            'speaker_conflict':False, 'step':0, 'source_total_chars':len(text),
            'source_windows':[{'offset':0,'content':text[:100]}], 'explanations':[]}],
        'evidence':[], 'source_observations':[], 'reference_task_answer':None})
    new, added = add_terminal_sources(copy.deepcopy(old), [{'name':'Agent','content':text}])
    decision = {'agent':'Agent','step':0,'selected_candidate_id':'original-card',
                'selected_event':{'source_step':0,'quote':'tail commitment'}, 'reason':'Engineering hypothesis'}
    runner.save(folder / 'checkpoint.json', new)
    runner.save(folder / 'old_legacy.json', {'decision':decision,'source_anchor_valid':False,
                'records':[{'stage':'original_v28_comparison','request':old,'response':decision}],'calls':1})
    plan = {'blocked':False,'needs_new_comparison':True,'old_legacy_sha256':runner.sha(folder/'old_legacy.json')}
    args = SimpleNamespace(tokens=200000,deadline=datetime.now(timezone.utc)+timedelta(minutes=5))
    return row, folder, old, new, added, decision, plan, args


class RefreshSourceAnchorTests(unittest.TestCase):
    def test_failed_old_anchor_gets_one_real_comparison_under_the_new_frozen_request(self):
        with tempfile.TemporaryDirectory(prefix='source-refresh-fixture-',dir=Path(__file__).resolve().parent) as directory:
            out = Path(directory)
            row,folder,old,new,added,decision,plan,args = fixture(out)
            before = (folder/'old_legacy.json').read_bytes()
            actual = FakeProvider(decision)
            with patch.object(runner,'provider',return_value=actual):
                result = runner.compare_case(row,plan,out,args,set())
            self.assertTrue(added)
            self.assertEqual(actual.calls,1)
            self.assertEqual(actual.request,new)
            self.assertEqual(result['records'][0]['request'],new)
            self.assertTrue(result['source_anchor_valid'])
            self.assertEqual(result['new_calls'],1)
            self.assertEqual((folder/'old_legacy.json').read_bytes(),before)
            self.assertNotEqual(old,new)

    def test_invalid_new_quote_retains_raw_response_and_failure_without_retry(self):
        with tempfile.TemporaryDirectory(prefix='source-refresh-fixture-',dir=Path(__file__).resolve().parent) as directory:
            out = Path(directory)
            row,_,_,new,_,decision,plan,args = fixture(out)
            decision['selected_event']['quote'] = 'not an original quotation'
            actual = FakeProvider(decision)
            with patch.object(runner,'provider',return_value=actual):
                result = runner.compare_case(row,plan,out,args,set())
            self.assertEqual(actual.calls,1)
            self.assertIsNone(result['decision'])
            self.assertFalse(result['source_anchor_valid'])
            self.assertEqual(result['raw_decision'],decision)
            self.assertEqual(result['records'][0]['request'],new)
            self.assertIn('validation_error',result)

    def test_unchanged_strictly_valid_comparison_can_be_referenced_at_zero_new_cost(self):
        with tempfile.TemporaryDirectory(prefix='source-refresh-fixture-',dir=Path(__file__).resolve().parent) as directory:
            out = Path(directory)
            row,folder,_,new,_,decision,plan,args = fixture(out)
            runner.save(folder/'old_legacy.json', {'decision':decision,'source_anchor_valid':True,
                'records':[{'stage':'original_v28_comparison','request':new,'response':decision}],'calls':1})
            plan['needs_new_comparison'] = False
            with patch.object(runner,'provider',side_effect=AssertionError('No new provider belongs to reuse')):
                result = runner.compare_case(row,plan,out,args,set())
            self.assertTrue(result['source_anchor_valid'])
            self.assertTrue(result['reused_historical_comparison'])
            self.assertEqual(result['new_calls'],0)
            self.assertEqual(result['records'][0]['request'],new)


if __name__=='__main__':
    unittest.main()
