import ast
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import operation_competition as policy, operation_judge as judge, operation_receipts as receipts


def msg(name,text):
    return dict(name=name,content=text)


def terminal(actor, code, output, rc=0):
    return [msg(actor, "```python\n"+code+"\n```"),
            msg("Computer_terminal", f"exitcode: {rc} (observed)\nCode output: "+output)]


def listing(*names):
    return '\n'.join(f'Search Result {i}:\nTitle {n}\nhttps://example.org/{n}\nExtract.' for i,n in enumerate(names,1))


def search(actor,query,names):
    return terminal(actor,'from functions import perform_web_search as lookup\nq='+repr(query)+'\nr=lookup(q)\nprint(r)',listing(*names))


def sample():
    return dict(question="Find the 2021 harbour log for record 9.18.",history=(
        search("Author", "2020 harbour log 9.18", ["port","archive","map"])+
        search("Reviewer", "record 9.18 harbour 2020 archive", ["port","map","new"])))


def loc(who,step):
    return dict(agent=who,step=step)


class ReceiptTests(unittest.TestCase):
    def test_ordered_prints_and_source_offsets(self):
        code='import functions as f\nq="港区 42.16"\nx=f.perform_web_search(q)\nprint(x)\nprint(f.web_search("city 42.16", count=2))'
        h=terminal("Reader", code, listing('a','b')+'\n'+listing('c','d'))
        ops=receipts.collect(h)
        self.assertEqual([o.argument for o in ops],["港区 42.16","city 42.16 [count=2]"])
        self.assertEqual([o.results[0] for o in ops],["https://example.org/a","https://example.org/c"])
        for op in ops:
            for mark in (op.action,op.argument_ref,*op.outcome_refs):
                text=h[mark['step']]['content'][mark['start']:mark['end']]
                self.assertEqual(mark['sha256'], receipts.tr.digest(text))

    def test_refuse_shadowed_or_conditional_calls_and_uncertain_print_order(self):
        begin='from functions import perform_web_search as f\n'
        for body in ('f=other\nprint(f("x"))','if ready:\n print(f("x"))',
                     'a=f("x")\nb=f("y")\nprint(b)\nprint(a)', 'a=f("x")\nprint(a)\nprint(a)',
                     'print(f("x"))\nprint("invented result")','x=f("x"+suffix)\nprint(x)'):
            self.assertEqual(receipts.search_inputs(ast.parse(begin+body)),[])

    def test_no_matching_unprinted_or_malformed_returns(self):
        base='from functions import web_search\nprint(web_search("harbour"))'
        for out in (listing('a')+'\n'+listing('b'),'arbitrary output\n'+listing('a'),listing('a','b').replace('Result 2:', 'Result 3:')):
            self.assertFalse(receipts.collect(terminal('Expert',base,out)))
        self.assertFalse(receipts.collect(terminal('Expert',base,listing('a'),1)))

    def test_error_is_bound_to_a_unique_operand_and_real_failure(self):
        code='print(unbound_item)'
        out="Traceback (most recent call last):\nNameError: name 'unbound_item' is not defined"
        self.assertEqual(receipts.collect(terminal('Expert',code,out,1))[0].argument,'unbound_item')
        for h in (terminal('Expert',code,out,0),terminal('Expert','print(other)',out,1),
                  terminal('Expert','print(unbound_item,unbound_item)',out,1),terminal('Expert',code,out.splitlines()[-1],1)):
            self.assertFalse(receipts.collect(h))


class CompetitionTests(unittest.TestCase):
    def test_origin_when_both_requests_contradict_the_task(self):
        pub=sample();_,paths=policy.paths(pub)
        self.assertEqual(len(paths),1)
        self.assertEqual(paths[0].edges[0]['shared_count'],2)
        op,notes=policy.choose(pub,None,loc('Reviewer',2),paths)
        self.assertEqual(op.step,0)
        self.assertEqual(notes[0]['input_conflict']['slot'],'year')
        self.assertIsNone(policy.choose(pub,None,loc('Reviewer',2),paths,'without_input_conflict')[0])
        self.assertIsNone(policy.choose(pub,None,loc('Reviewer',2),paths,'identical_only')[0])

    def test_changed_documents_new_actors_and_intervening_repairs(self):
        for change in ('different_top','new_results','intervening','fragment'):
            pub=sample();h=pub['history']
            if change=='different_top':h[3]['content']=h[3]['content'].replace('/port','/other')
            if change=='new_results':h[3]['content']=h[3]['content'].replace('/map','/atlas')
            if change=='fragment':h[3]['content']=h[3]['content'].replace('/port','/port#corrected')
            if change=='intervening':h.insert(2,msg('Supervisor','The corrected source was located.'))
            self.assertFalse(policy.paths(pub)[1])
        pub=sample();pub['question']='Report the weather.'
        self.assertFalse(policy.paths(pub)[1])

    def test_identical_operation_is_not_evidence_it_was_initially_wrong(self):
        pub=sample();pub['question']='Locate record 9.18 in the harbour archive.'
        _,paths=policy.paths(pub)
        self.assertIsNone(policy.choose(pub,None,loc('Reviewer',2),paths)[0])
        seed=dict(agent='Author',step=0,reason='The original query chose the wrong search source.')
        self.assertEqual(policy.choose(pub,seed,loc('Reviewer',2),paths)[0].step,0)
        self.assertIsNone(policy.choose(pub,seed,loc('Reviewer',2),paths,'without_origin_diagnosis')[0])

    def test_retry_requires_prior_failure_and_conflicting_warrants_abstain(self):
        code='print(missing_value)';out="Traceback (most recent call last):\nNameError: name 'missing_value' is not defined"
        pub=dict(question='Report the value.',history=terminal('A',code,out,1)+terminal('B',code,out,1))
        _,paths=policy.paths(pub)
        seed=dict(agent='B',step=2,reason='The code repeated the failed use of the undefined name.')
        self.assertEqual(policy.choose(pub,seed,loc('Computer_terminal',3),paths)[0].step,2)
        self.assertIsNone(policy.choose(pub,seed,loc('Computer_terminal',3),paths,'without_feedback')[0])
        seed.update(agent='A',step=0)
        self.assertIsNone(policy.choose(pub,seed,loc('B',2),paths)[0])

    def test_multistep_origin_preserves_the_intermediate_call(self):
        h=search('A','harbour 9.18',['map','port'])+search('B','harbour 9.18',['map','port'])+search('C','harbour 9.18',['map','port'])
        _,paths=policy.paths(dict(question='Look up harbour 9.18.',history=h))
        self.assertEqual([[x.step for x in p.ops] for p in paths],[[0,2,4]])

    def test_paired_request_and_evidence_validation(self):
        pub=sample();_,paths=policy.paths(pub);parent=loc('Reviewer',2)
        payload=judge.packet(pub,parent,judge.select_path(paths,parent))
        req=[judge.request(payload,k)['messages'] for k in ('paired','direct')]
        self.assertEqual(req[0][1],req[1][1]);self.assertNotEqual(req[0][0],req[1][0])
        answer=dict(target='origin',basis='input_at_origin',evidence=['task','origin_input','origin_result','retry_result'],reason='The initial year differs from the request.')
        self.assertEqual(judge.resolve(payload,answer),loc('Author',0))
        self.assertIsNone(judge.resolve(payload,{**answer,'evidence':answer['evidence'][:-1]}))
        self.assertIsNone(judge.resolve(payload,{**answer,'evidence':answer['evidence']+['imagined']}))
        self.assertIsNone(judge.resolve(payload,{**answer,'target':'retry','basis':'ignored_feedback'}))
        wrong=deepcopy(payload);wrong['records']['origin_result']['step']=2
        self.assertIsNone(judge.resolve(wrong,dict(target='retry',basis='unused_result',evidence=['task','origin_result','retry_input','retry_result'],reason='Later choice.')))


if __name__=='__main__':
    unittest.main()
