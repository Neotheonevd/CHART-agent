"""Offline isolation and stronger-control tests; no benchmark claims."""
from datetime import datetime, timedelta, timezone
import json
import unittest

from test_program_runtime import Env, Provider
from v28_rsi.program_agent import ProgramAgent, ResourceLimit
from v28_rsi.role_program_seed import role_program
from v28_rsi.delta_program_seed import delta_program
from v28_rsi.gated_program_seed import gated_program,scoped_program,judger_program
from run_frozen_recovery import GuardedProvider
from run_role_study import DeadlineProvider


class RoleTests(unittest.TestCase):
    def test_ledger_edit_runs_once_per_matched_branch(self):
        from v28_rsi.ledger_program_seed import ledger_program

        class EditProvider(Provider):
            def generate(self,request):
                self.calls+=1
                system=request['messages'][0]['content']
                if system.startswith('Diagnose ONE process defect'):
                    return {'defect':'Fixture observed unnecessary trial allocation',
                            'expected_observation':'One fewer local hypothesis',
                            'edits':[{'old':'api.frontier(3)','new':'api.frontier(2)'}]}
                return {'queries':[],'candidates':[]}

        env=Env()
        agent=ProgramAgent(EditProvider(),phase='repair',env=env,frontier_repair=True,
                           host_paired_revisions=True,revision_on_entry=True,max_calls=20,
                           max_replays=24,max_rounds=1)
        agent.seed=agent.u=ledger_program()
        agent.trials=[agent.incumbent]
        agent.records=[{'stage':'method_checkpoint','best_error_before':1,'best_error_after':1},
                       {'stage':'method_checkpoint','best_error_before':1,'best_error_after':1},
                       {'stage':'public_action_frontier','hypotheses':[{'new_tool':'fixture'}]}]
        result=agent.run()
        invocations=[r['mode'] for r in result['records'] if r.get('stage')=='program_execution']
        self.assertEqual(invocations,['live_self_revision','old_U_probe','new_U_probe'])
        self.assertEqual(result['updates'][0]['edit_cost']['model_calls'],1)
        self.assertFalse(result['best']['outcome']['success'])

    def test_judger_can_test_a_bounded_lens_without_rewriting_original_facts(self):
        from test_v28_attachment import fixture,quote
        from v28_rsi.program_agent import InvocationAPI
        from v28_rsi.program_runtime import ProgramError
        state,cards=fixture();card=cards[0];original_request=state.comparison_request()
        decision={'agent':card['recorded_speaker'] or card['agent'],'step':card['step'],'selected_candidate_id':card['id'],
            'selected_event':{'source_step':card['step'],'quote':quote(card)},'reason':'Engineering fixture.'}
        class Comparison(Provider):
            def generate(self,request):
                self.calls+=1;self.requests.append(request)
                return decision
        p=Comparison();agent=ProgramAgent(p,phase='diagnosis',checkpoint=state,decision=decision)
        api=InvocationAPI(agent,judger_program(),'fixture_lens')
        result=api.evaluate({'patch':None,'judger_lens':'control_dependency'})
        self.assertFalse(result['outcome']['point_changed'])
        self.assertEqual(p.calls,1)
        self.assertEqual(p.requests[0]['messages'][1],original_request['messages'][1])
        self.assertEqual(agent.checkpoint.comparison_request(),original_request)
        with self.assertRaises(ProgramError):api.evaluate({'patch':None,'judger_lens':'rewrite source facts'})
    def test_meta_program_identity_does_not_perturb_identical_task_requests(self):
        from v28_rsi.program_agent import InvocationAPI
        p=Provider();a=ProgramAgent(p,phase='repair',env=Env())
        for tag in ('meta-A','meta-B'):
            api=InvocationAPI(a,a.u,'fixture',context=a.context(),function='improve')
            api.ask('Return JSON from the observed evidence',{'trials':[{'program_hash':tag,'outcome':{'success':False}}],
                'observations':[{'program_hash':tag,'query':{'name':'inspect'},'observation':'actual'}],
                'process_summary':{'method_checkpoints':[{'program_hash':tag,'best_error_after':1}]}})
        self.assertEqual(p.requests[0],p.requests[1])
        self.assertEqual(json.loads(p.requests[0]['messages'][1]['content'])['observations'][0]['observation'],'actual')
    def test_meta_only_patch_is_local_and_rejected_by_strict_fixed_meta_arm(self):
        from v28_rsi.program_agent import InvocationAPI
        seed=scoped_program();source=seed.source.split('\ndef revise(ctx, api):')[0]+'''\ndef revise(ctx, api):
    return {"source":None,"deferred":True}
'''
        a=ProgramAgent(Provider(),phase='repair',env=Env());a.seed=a.u=seed
        api=InvocationAPI(a,seed,'fixture_scope',context=a.context())
        self.assertEqual(api.edit_scope(source),{'task_changed':False,'meta_changed':True})
        self.assertEqual(a.edit_candidate({'source':source},seed).function_hash('improve'),seed.function_hash('improve'))
        a.arm='fixed_meta'
        self.assertIsNone(a.edit_candidate({'source':source},seed))

    def test_meta_deferral_can_improve_allocation_without_claiming_new_descendant(self):
        from test_program_runtime import U1,U2
        from v28_rsi.program_runtime import ImprovementProgram
        common=U1.split('\ndef revise(ctx, api):')[0]
        old=ImprovementProgram(common+'''\ndef revise(ctx, api):
    return api.ask("META_V1 spends budget replacing a viable method", {"source":ctx["source"]})
''')
        new=ImprovementProgram(common+'''\ndef revise(ctx, api):
    return {"source":None,"deferred":True}
''')
        env=Env();a=ProgramAgent(Provider(),phase='repair',env=env,max_calls=12,max_replays=20)
        a.trials=[{'proposal':{'changes':[{'name':n,'requestor':'user','arguments':{}}]},'outcome':{'success':False,'absolute_error':1}} for n in ('a','b')]
        probe=a.probe_meta_continuation(old,new,meta_only=True)
        self.assertTrue(probe['new_meta_policy_gain'])
        self.assertFalse(probe['new_meta_measured_gain'])
        self.assertFalse(probe['branches']['new']['descendant_generated'])
        self.assertTrue(a.incumbent['outcome']['success'])
        self.assertEqual(a.u.hash,new.hash)
    def test_common_oracle_shares_occurrences_across_arms_but_charges_each(self):
        from types import SimpleNamespace
        from v28_rsi.paired_oracle import BankProvider,ResponseBank
        class Source(Provider):
            config=SimpleNamespace(journal_path=None)
            def __init__(self,label):super().__init__();self.label=label
            def prepare(self,request):return request,100
            def generate(self,request):
                self.calls+=1;self.used_tokens+=100
                return {'arm':self.label,'sample':self.calls}
        bank=ResponseBank();a=BankProvider(Source('A'),bank,'A');b=BankProvider(Source('B'),bank,'B')
        req={'messages':[{'role':'system','content':'Return JSON'}]}
        a.generate(req);a.generate(req)
        self.assertEqual(b.generate(req),{'arm':'A','sample':1})
        self.assertEqual(b.generate(req),{'arm':'A','sample':2})
        self.assertEqual(b.generate(req),{'arm':'B','sample':1})
        self.assertEqual(a.generate(req),{'arm':'B','sample':1})
        self.assertEqual((a.calls,b.calls),(3,3))
        self.assertEqual((a.used_tokens,b.used_tokens),(300,300))
        self.assertEqual((a.inner.calls,b.inner.calls),(2,1))
    def test_fixed_meta_executes_seed_meta_path_after_task_program_changes(self):
        from test_program_runtime import U1
        from v28_rsi.program_runtime import ImprovementProgram
        agent=ProgramAgent(Provider(),phase='repair',arm='fixed_meta',env=Env(),
            max_calls=8,max_replays=20,max_rounds=2,revision_on_entry=True)
        agent.u=ImprovementProgram(U1)
        agent.trials=[{'proposal':{'changes':[{'requestor':'user','name':'a','arguments':{}}]},'outcome':{'success':False,'absolute_error':1}}]
        result=agent.run()
        meta_calls=[r for r in result['records'] if r.get('stage')=='program_execution' and r.get('mode')=='live_self_revision']
        self.assertTrue(meta_calls)
        self.assertTrue(all(r['program_hash']==agent.seed.hash for r in meta_calls))

    def test_method_checkpoint_measures_information_before_adding_current_trial_to_history(self):
        class SensorEnv(Env):
            def execute(self,changes=()):
                value=super().execute(changes)
                value['public_diagnostics']={'observed_action_count':len(list(changes))}
                return value
        agent=ProgramAgent(Provider(),phase='repair',arm='fixed_u',env=SensorEnv(),max_rounds=1)
        result=agent.run()
        checkpoint=next(r for r in result['records'] if r.get('stage')=='method_checkpoint')
        self.assertEqual(checkpoint['new_public_observations'],1)
        self.assertFalse(checkpoint['actual_success'])

    def test_editable_meta_gate_defers_without_model_calls_while_preserving_task_control(self):
        p=Provider();agent=ProgramAgent(p,phase='repair',env=Env())
        program=gated_program()
        self.assertEqual(program.function_hash('improve'),role_program().function_hash('improve'))
        ctx=agent.context();ctx['source']=program.source
        result,_,_=agent.invoke(program,'revise',ctx,'fixture_gate')
        self.assertTrue(result['deferred'])
        self.assertEqual(p.calls,0)
        ctx['process_summary']['method_checkpoints']=[{'best_error_before':1,'best_error_after':1}]*2+[{'best_error_before':1,'best_error_after':0}]
        result,_,_=agent.invoke(program,'revise',ctx,'fixture_progress')
        self.assertTrue(result['deferred'])
        self.assertEqual(p.calls,0)

    def test_diagnosis_meta_gate_does_not_rewrite_because_of_unchanged_blame(self):
        p=Provider();agent=ProgramAgent(p,phase='diagnosis',decision={'agent':'A','step':0})
        ctx={'phase':'diagnosis','trajectory':[{'process_failure_established':False,'point_changed':False}],
             'process_summary':{},'source':gated_program().source}
        result,_,_=agent.invoke(gated_program(),'revise',ctx,'fixture_no_fault')
        self.assertTrue(result['deferred'])
        self.assertEqual(p.calls,0)
    def test_paired_oracle_preserves_response_sequences_and_charges_both_branches(self):
        class Counting(Provider):
            def generate(self,req):
                self.calls+=1;self.used_tokens+=100
                return {'sample':self.calls}
        p=Counting();agent=ProgramAgent(p,phase='repair',env=Env(),max_calls=8)
        req={'messages':[{'role':'system','content':'Return JSON'},{'role':'user','content':'same'}]}
        agent.begin_response_pair()
        a=agent.model(req,'old','u');b=agent.model(req,'old','u')
        a['sample']='mutated outside cache'
        agent.next_response_branch()
        self.assertEqual(agent.model(req,'new','v'),{'sample':1})
        self.assertEqual(agent.model(req,'new','v'),{'sample':2})
        self.assertEqual(agent.model(req,'new','v'),{'sample':3})
        agent.end_response_pair()
        self.assertEqual(agent.calls,5)
        self.assertEqual(p.calls,3)
        self.assertEqual(agent.logical_tokens,500)
        self.assertEqual(p.used_tokens,300)

    def test_reused_responses_still_obey_the_total_logical_token_budget(self):
        from types import SimpleNamespace
        class Metered(Provider):
            config=SimpleNamespace(max_total_tokens=300)
            def prepare(self,request):return request,100
        p=Metered();agent=ProgramAgent(p,phase='repair',env=Env(),max_calls=8)
        req={'messages':[{'role':'system','content':'Return JSON'},{'role':'user','content':'same'}]}
        agent.begin_response_pair();agent.model(req,'old','u');agent.model(req,'old','u')
        agent.next_response_branch();agent.model(req,'new','v')
        with self.assertRaises(ResourceLimit):agent.model(req,'new','v')
        self.assertEqual(agent.logical_tokens,300)
        self.assertEqual(agent.calls,3)
        self.assertEqual(p.calls,2)
    def test_snapshot_access_and_replay_observations_do_not_consume_explicit_query_budget(self):
        from v28_rsi.program_agent import InvocationAPI
        class Instrumented(Env):
            def execute(self,changes=()):
                self.stats['diagnostic_tool_calls']+=6
                return super().execute(changes)
            def diagnose(self,name,arguments,requestor):
                self.stats['diagnostic_tool_calls']+=1
                return {'observed':name}
        env=Instrumented();agent=ProgramAgent(Provider(),phase='repair',env=env,max_queries=1)
        initial_calls=env.stats['diagnostic_tool_calls']
        for i in range(50):agent.context()
        self.assertEqual(env.stats['diagnostic_tool_calls'],initial_calls)
        env.stats['diagnostic_tool_calls']=500
        api=InvocationAPI(agent,agent.u,'fixture')
        q={'requestor':'user','name':'inspect','arguments':{}}
        self.assertEqual(api.diagnose(q),{'observed':'inspect'})
        self.assertEqual(api.diagnose(q),{'observed':'inspect'})
        self.assertEqual(agent.diagnostic_queries,1)
        with self.assertRaises(ResourceLimit):api.diagnose(dict(q,name='other'))

    def test_information_feedback_uses_only_novel_observations_not_claims_or_cached_repeats(self):
        agent=ProgramAgent(Provider(),phase='repair',env=Env())
        context=agent.context();start=len(agent.records)
        agent.records.extend([
            {'stage':'actual_evaluation','program_hash':'child','receipt':{'outcome':{'success':False,'absolute_error':1,'public_diagnostics':{'status':'changed'}}}},
            {'stage':'actual_evaluation','program_hash':'child','receipt':{'outcome':{'success':True,'absolute_error':0,'public_diagnostics':{'status':'fixture'}}}},
            {'stage':'model_proposal','program_hash':'child','observation':'unverified claim'},
            {'stage':'actual_evaluation','program_hash':'other','receipt':{'outcome':{'public_diagnostics':{'other':'value'}}}}
        ])
        self.assertEqual(agent.public_information_gain(context,'child',start),1)
        self.assertFalse(agent.incumbent['outcome']['success'])

    def test_delta_meta_interface_keeps_identical_strong_task_control(self):
        self.assertEqual(role_program().function_hash('improve'),delta_program().function_hash('improve'))
        self.assertNotEqual(role_program().function_hash('revise'),delta_program().function_hash('revise'))

    def test_valid_discovery_survives_a_later_program_error_without_early_branch_leak(self):
        from v28_rsi.program_runtime import ImprovementProgram
        source='''def improve(ctx, api):
    good = api.evaluate(ctx["candidate"])
    return ctx["missing_key"]
def revise(ctx, api):
    return {"source":None}
'''
        agent=ProgramAgent(Provider(),phase='repair',env=Env())
        ctx=agent.context();ctx['candidate']={'changes':[{'requestor':'user','name':n,'arguments':{}} for n in ('a','b')]}
        start=len(agent.records)
        receipt,_,_=agent.invoke(ImprovementProgram(source),'improve',ctx,'fixture_branch')
        self.assertTrue(receipt.get('error'))
        self.assertFalse(agent.incumbent['outcome']['success'])
        self.assertEqual(agent.trials,[])
        agent.preserve_tested_results(start)
        self.assertTrue(agent.incumbent['outcome']['success'])
        self.assertEqual(agent.trials[0]['origin'],'validated_search_discovery')
        self.assertEqual(agent.adopted,[])

    def test_ambiguous_delta_is_rejected_without_running_edited_code(self):
        class Ambiguous(Provider):
            def generate(self,req):
                self.calls+=1
                return {'edits':[{'old':'def ','new':'broken '}],'change_summary':'Fixture only'}
        agent=ProgramAgent(Ambiguous(),phase='repair',env=Env())
        context=agent.context();context['source']=delta_program().source
        result,_,_=agent.invoke(delta_program(),'revise',context,'fixture_delta')
        self.assertIsNone(result['source'])
        self.assertFalse(any(r['stage']=='program_self_test_outcome' for r in agent.records))

    def test_fixed_role_control_composes_partial_interventions_without_rsi(self):
        class Candidates(Provider):
            def generate(self, req):
                self.calls += 1
                self.used_tokens += 100
                return {'candidates': [{'changes': [{'requestor':'user','name':'b','arguments':{}}]}]}
        env = Env()
        a = [{'requestor':'user','name':'a','arguments':{}}]
        agent = ProgramAgent(Candidates(), phase='repair', arm='fixed_u', env=env,
             initial_feedback=[{'trial':{'changes':a,'outcome':env.execute(a)}}], max_calls=4)
        agent.seed = agent.u = role_program()
        result = agent.run()
        self.assertTrue(result['best']['outcome']['success'])
        self.assertEqual(result['adopted'], [])
        self.assertEqual(result['calls'], 2)

    def test_process_summary_reports_repetition_without_gold_or_forced_blame(self):
        agent = ProgramAgent(Provider(), phase='repair', env=Env())
        trial = {'proposal':{'changes':[]},'outcome':{'success':False}}
        agent.trials = [trial, trial]
        summary = agent.context()['process_summary']
        self.assertEqual(summary['distinct_proposals'], 1)
        self.assertEqual(summary['repeated_proposals'], 1)
        self.assertFalse(summary['attribution_gold_observed'])

    def test_program_test_feedback_has_numeric_loss_and_explicit_rank(self):
        from v28_rsi.program_agent import InvocationAPI
        from test_program_runtime import U1
        agent=ProgramAgent(Provider(),phase='repair',env=Env())
        result=InvocationAPI(agent,agent.u,'fixture',context=agent.context()).test_program(U1)
        self.assertIsInstance(result['quality'],(int,float))
        self.assertIsInstance(result['rank'],list)
        self.assertFalse(result['verified_success'])

    def test_meta_continuation_reuses_actual_child_selftest_instead_of_paying_twice(self):
        from v28_rsi.program_runtime import ImprovementProgram
        from test_program_runtime import U1
        source='''def improve(ctx, api):
    return ctx["incumbent"]["proposal"]
def revise(ctx, api):
    raw = api.ask("META_SELFTEST", {"source":ctx["source"]})
    raw["self_test"] = api.test_program(raw["source"])
    return raw
'''
        class Selftester(Provider):
            def generate(self,req):
                self.calls+=1;self.used_tokens+=100
                return {'source':U1}
        env=Env();agent=ProgramAgent(Selftester(),phase='repair',env=env,max_calls=12,max_replays=30)
        agent.trials=[{'proposal':{'changes':[{'name':n,'requestor':'user','arguments':{}}]},'outcome':{'success':False,'absolute_error':1}} for n in ('a','b')]
        program=ImprovementProgram(source)
        agent.probe_meta_continuation(program,program)
        probe=agent.meta_probes[0]
        for branch in probe['branches'].values():
            self.assertEqual(branch['descendant_execution_mode'],'meta_internal_self_test')
            self.assertTrue(branch['descendant']['outcome']['success'])
            self.assertEqual(branch['model_calls'],1)
        self.assertEqual(len([r for r in agent.records if r.get('stage')=='program_execution' and r.get('function')=='improve']),2)

    def test_provider_wrappers_preserve_accounting_and_deadline_blocks_dispatch(self):
        inner = Provider()
        inner.blocked_unknown = True
        wrapped = GuardedProvider(inner, set())
        self.assertEqual(wrapped.calls, 0)
        self.assertEqual(wrapped.used_tokens, 0)
        self.assertTrue(wrapped.blocked_unknown)
        deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
        with self.assertRaises(ResourceLimit):
            DeadlineProvider(wrapped, deadline).generate({'messages':[]})
        self.assertEqual(inner.calls, 0)


if __name__ == '__main__':
    unittest.main()
