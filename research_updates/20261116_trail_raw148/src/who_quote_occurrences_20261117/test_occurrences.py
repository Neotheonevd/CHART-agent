import unittest
from copy import deepcopy
from occurrences import annotate,quote_occurrences


def packet():
    return {'candidate_steps':{'incumbent':3,'alternative':7},
            'source_windows':{'r0':{'step':3,'text':'A\nresults = search(query, count=1)\nB'},
                              'r1':{'step':7,'text':'results = search(query, count=1)\nC'}},
            'reader_receipt':{'producer_quote':'results = search(query, count=1)',
                              'consumer_quote':'results = search(query, count=1)'}}


class Tests(unittest.TestCase):
    def test_repeated_quote_retains_both_bindings_without_mutating_input(self):
        value=packet();before=deepcopy(value);out=annotate(value)
        self.assertEqual(value,before)
        for key in before:self.assertEqual(out[key],before[key])
        row=out['quote_occurrence_index']['entries'][0]
        self.assertEqual({r['step'] for r in row['occurrences']},{3,7})
        for hit in row['occurrences']:
            self.assertEqual(before['source_windows'][hit['source_id']]['text'][hit['start']:hit['end']],row['quote'])
        self.assertNotIn('winner',out['quote_occurrence_index'])
    def test_same_step_aliases_are_not_different_authors(self):
        value=packet();value['source_windows']['r1']['step']=3
        self.assertEqual(quote_occurrences(value),[])
    def test_similar_but_different_source_is_not_exact_equality(self):
        value=packet();value['source_windows']['r1']['text']='results = search(query, count=2)'
        self.assertEqual(quote_occurrences(value),[])
    def test_only_existing_candidate_windows_are_consulted(self):
        value=packet();value['source_windows']['r1']['step']=9
        value['original_events']=[{'step':7,'text':value['source_windows']['r0']['text']}]
        self.assertEqual(quote_occurrences(value),[])


if __name__=='__main__':unittest.main()
