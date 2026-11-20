import unittest
from region_candidate import *


class ProvenanceCandidate(unittest.TestCase):
    def test_identical_words_are_bound_to_actual_field_offsets_without_mutating_quote(self):
        content,fields=fields_for({'input.value':'repeated literal','output.value':'repeated literal'},renderer())
        events=[dict(span_id='a',content=content)];regions={'a':dict(kind='LLM',fields=fields)}
        reads=[dict(id=f'q{i}',span='a',quote='repeated literal',offset=f['value_start']) for i,f in enumerate(fields)]
        payload=dict(draft=[],reader_evidence=[dict(evidence_handle=r['id'],span='a',quote=r['quote'],comparison='c0') for r in reads])
        request=dict(messages=[dict(role='system',content='original'),dict(role='user',content=json.dumps(payload,sort_keys=True))])
        before=copy.deepcopy(request);new=annotate(request,reads,events,regions);actual=json.loads(new['messages'][1]['content'])
        self.assertEqual(request,before);self.assertEqual(actual['draft'],payload['draft'])
        for index,record in enumerate(actual['reader_evidence']):
            self.assertEqual(record['source_field_spans'][0]['field'],fields[index]['field'])
            self.assertEqual({k:v for k,v in record.items() if k not in ('source_field_spans','source_kind')},payload['reader_evidence'][index])
    def test_wrong_source_assignment_cannot_be_annotated(self):
        content,fields=fields_for({'output.value':'real quote'},renderer())
        request=dict(messages=[dict(content='system'),dict(content=json.dumps(dict(reader_evidence=[dict(evidence_handle='q0',span='b',quote='real quote')])) )])
        with self.assertRaises(AssertionError):annotate(request,[dict(id='q0',span='a',quote='real quote',offset=fields[0]['value_start'])],[dict(span_id='a',content=content)],{'a':dict(kind='LLM',fields=fields)})


if __name__=='__main__':unittest.main()
