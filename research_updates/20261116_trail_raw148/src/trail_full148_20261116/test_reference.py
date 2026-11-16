import io
import shutil
import socket
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
from run_reference import *

class Wire:
    status=200
    def __init__(self,body):self.body=json.dumps(body).encode()
    def read(self):return self.body
    def __enter__(self):return self
    def __exit__(self,*args):return False

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.parent=ROOT/'runs/test_tmp';self.parent.mkdir(exist_ok=True);self.tmp=Path(tempfile.mkdtemp(prefix='trail_full_',dir=self.parent))
    def tearDown(self):
        assert self.tmp.resolve().is_relative_to(self.parent.resolve());shutil.rmtree(self.tmp)
    def provider(self):return OfficialProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=100000,max_output_tokens=8000,
        response_mode='plain_text',retain_response_body=True,journal_path=str(self.tmp/'api.json')))
    def request(self):return dict(messages=[dict(role='user',content=prompt_function()('{"trace_id":"test","spans":[]}'))])
    def test_official_prompt_retained_without_extra_message_or_json_mode(self):
        provider=self.provider();request=self.request();body,reservation=provider.prepare(request)
        self.assertEqual(body['messages'],request['messages']);self.assertEqual(body['temperature'],0);self.assertEqual(body['top_p'],1)
        self.assertEqual(body['max_tokens'],8000);self.assertNotIn('response_format',body);self.assertEqual(body['thinking'],{'type':'disabled'})
    def test_completed_input_limit_rejection_keeps_unmetered_reservation(self):
        provider=self.provider();data=json.dumps(dict(error=dict(message='This model maximum context length is 1048576 tokens. Requested tokens exceed the context.'))).encode()
        error=urllib.error.HTTPError('https://api.deepseek.com/chat/completions',400,'Bad Request',{},io.BytesIO(data))
        with patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline_test_key'}),patch('urllib.request.urlopen',side_effect=error),patch.object(socket.socket,'connect',side_effect=AssertionError('No network')):
            with self.assertRaises(ValueError):provider.generate(self.request())
        receipt=load(self.tmp/'api.json')['receipts'][0]
        self.assertEqual(receipt['status'],'REJECTED_INPUT_LIMIT');self.assertIsNone(receipt['usage']);self.assertEqual(provider.used_tokens,0)
        self.assertGreater(provider.rejected_unmetered_reserved_tokens,0);self.assertEqual(provider.unknown_reserved_tokens,0)
        self.assertEqual(sha(self.tmp/receipt['rejection_file']),receipt['rejection_sha256'])
    def test_unknown_and_auth_failure_still_stop_without_resend(self):
        provider=self.provider();error=urllib.error.HTTPError('https://api.deepseek.com/chat/completions',401,'Unauthorized',{},io.BytesIO(b'{"error":{"message":"Bad key"}}'))
        with patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline_test_key'}),patch('urllib.request.urlopen',side_effect=error) as network:
            with self.assertRaises(UnknownResult):provider.generate(self.request())
            with self.assertRaises(UnknownResult):provider.generate(self.request())
        self.assertEqual(network.call_count,1);self.assertTrue(provider.blocked_unknown);self.assertGreater(provider.unknown_reserved_tokens,0)
    def test_truncated_completed_response_is_accounted_once(self):
        provider=self.provider();response=Wire(dict(id='test_receipt',model='deepseek-flash',choices=[dict(finish_reason='length',message=dict(role='assistant',content='{"errors":['))],
            usage=dict(prompt_tokens=100,completion_tokens=8000,total_tokens=8100)))
        with patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline_test_key'}),patch('urllib.request.urlopen',return_value=response) as network:
            raw=provider.generate(self.request())
            with self.assertRaises(ValueError):parse_prediction(raw['text'])
        self.assertEqual(network.call_count,1);self.assertEqual(provider.used_tokens,8100);self.assertEqual(provider.unknown_reserved_tokens,0)
    def test_original_permissive_parser_keeps_first_complete_object(self):
        self.assertEqual(parse_prediction('prefix {"errors":[]} {"extra":1} suffix'),{'errors':[]})
    def test_original_metrics_penalize_missing_predictions_on_fixed_denominator(self):
        funcs=official_functions(['normalize_category','calculate_metrics']);categories=official_categories()
        gold=dict(errors=[dict(category='Tool-related',location='s1'),dict(category='Language-only',location='s2')])
        full=funcs['calculate_metrics'](gold,gold,categories);missing=funcs['calculate_metrics'](gold,dict(errors=[]),categories)
        self.assertEqual(full['joint_accuracy'],1);self.assertEqual(missing['joint_accuracy'],0);self.assertEqual(len(categories),21)

if __name__=='__main__':unittest.main()
