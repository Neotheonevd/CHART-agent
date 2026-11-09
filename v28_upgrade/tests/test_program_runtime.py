"""Engineering contracts, never empirical task/RSI scores."""
import json
import unittest
from v28_rsi.program_runtime import ImprovementProgram,ProgramError
from v28_rsi.program_agent import ProgramAgent,InvocationAPI
from v28_rsi.program_seed import seed_program
from v28_rsi.core import original


U2='''def improve(ctx, api):
    return {"changes":ctx["incumbent"]["proposal"]["changes"]}
def revise(ctx, api):
    return api.ask("META_V2 future revision with cached process evidence", {"source":ctx["source"]})
'''
U1='''def improve(ctx, api):
    actions = []
    for trial in ctx["trials"]:
        for action in (trial.get("proposal") or {}).get("changes", []):
            if action not in actions:
                actions.append(action)
    return {"changes":actions}
def revise(ctx, api):
    return api.ask("META_V1 future revision without redundant diagnosis", {"source":ctx["source"],"trials":ctx["trials"]})
'''


class Env:
    public_instructions={'task':'Resolve two synthetic independent faults; fixture only.'}
    def __init__(self):self.stats={'diagnostic_tool_calls':0,'replays':0,'mutating_tool_calls':0}
    def replay_specification(self):return {'max_changes':4,'tools':[],'read_only_tools':[]}
    def execute(self,changes=()):
        self.stats['replays']+=changes!=()
        changes=list(changes);names={c['name'] for c in changes};success={'a','b'}<=names
        return {'success':success,'absolute_error':0 if success else 1,'interventions_executed':changes,
                'public_diagnostics':{'status':'fixture'}}


class Provider:
    def __init__(self):self.calls=0;self.used_tokens=0;self.requests=[]
    def generate(self,req):
        self.calls+=1;self.used_tokens+=100;self.requests.append(req)
        system=req['messages'][0]['content']
        if system==original.SYSTEM:
            data=json.loads(req['messages'][1]['content']);card=data['event_cards'][0]
            return {'agent':'Improver','step':0,'selected_candidate_id':card['id'],
                'selected_event':{'source_step':0,'quote':'stage'},'reason':'Fixture process diagnosis; no benchmark evidence.'}
        if system.startswith('Modify this agent'):return {'source':U1,'change_summary':'Fixture composes observed actions and edits future meta routine.'}
        if system.startswith('META_V1'):return {'source':U2,'change_summary':'Fixture next-generation program.'}
        if system.startswith('META_V2'):return {'source':None}
        return {'changes':[{'requestor':'user','name':'a','arguments':{}}]}


class ProgramRuntimeTests(unittest.TestCase):
    def test_imports_introspection_and_unbounded_syntax_unavailable(self):
        for source in ['import os\n'+U1,U1.replace('actions = []','actions = api.__dict__'),U1.replace('actions = []','while True:\n        pass')]:
            with self.subTest(source=source[:60]),self.assertRaises(ProgramError):ImprovementProgram(source)

    def test_generated_prompts_cannot_drop_immutable_json_transport_protocol(self):
        provider=Provider();agent=ProgramAgent(provider,phase='repair',env=Env())
        InvocationAPI(agent,agent.u,'fixture').ask('Inspect evidence and return a patch',{})
        self.assertIn('valid JSON object',provider.requests[0]['messages'][0]['content'])

    def test_meta_program_can_test_a_successor_without_promoting_or_forging_task_state(self):
        env=Env();agent=ProgramAgent(Provider(),phase='repair',env=env)
        a=[{'requestor':'user','name':'a','arguments':{}}];b=[{'requestor':'user','name':'b','arguments':{}}]
        agent.trials=[{'proposal':{'changes':a},'outcome':env.execute(a)},
                      {'proposal':{'changes':b},'outcome':env.execute(b)}]
        api=InvocationAPI(agent,agent.u,'fixture_meta',context=agent.context())
        tested=api.test_program(U1)
        self.assertTrue(tested['receipt']['outcome']['success'])
        self.assertEqual(tested['cost']['model_calls'],0)
        self.assertFalse(agent.incumbent['outcome']['success'])
        self.assertEqual(len(agent.adopted),0)

    def test_program_cannot_forge_success_in_an_evaluated_receipt(self):
        source='''def improve(ctx, api):
    receipt = api.evaluate(ctx["proposal"])
    receipt["outcome"]["success"] = True
    return receipt
def revise(ctx, api):
    return {"source":None}
'''
        env=Env();agent=ProgramAgent(Provider(),phase='repair',env=env)
        context=agent.context();context['proposal']={'changes':[{'requestor':'user','name':'a','arguments':{}}]}
        receipt,_,_=agent.invoke(ImprovementProgram(source),'improve',context,'fixture')
        self.assertFalse(receipt['outcome']['success'])

    def test_instruction_budget_stops_mutating_loop(self):
        source='''def improve(ctx, api):
    items = [1]
    for x in items:
        items.append(x)
    return {}
def revise(ctx, api):
    return {"source":None}
'''
        with self.assertRaises(ProgramError):ImprovementProgram(source).run('improve',{},object(),steps=100)

    def test_pure_helpers_generators_and_set_operations_execute_without_imports(self):
        source='''def improve(ctx, api):
    def signature(x):
        return tuple(sorted(x.items()))
    seen = set()
    out = []
    for value in ctx["values"]:
        key = signature(value)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return {"unique":len(out),"positive":any(v["n"] > 0 for v in out),"ordered":sorted([v["n"] for v in out],key=lambda x: -x)}
def revise(ctx, api):
    return {"source":None}
'''
        result=ImprovementProgram(source).run('improve',{'values':[{'n':1},{'n':1},{'n':2}]},object())
        self.assertEqual(result,{'unique':2,'positive':True,'ordered':[2,1]})

    def test_new_programs_meta_function_generates_and_executes_next_descendant(self):
        env=Env();b=[{'requestor':'user','name':'b','arguments':{}}]
        initial={'changes':[],'outcome':env.execute()}
        feedback=[{'trial':{'changes':b,'outcome':env.execute(b)}}]
        provider=Provider();agent=ProgramAgent(provider,phase='repair',env=env,arm='recursive',
            initial=initial,initial_feedback=feedback,max_calls=16,max_replays=20)
        result=agent.run()
        self.assertTrue(result['best']['outcome']['success'])
        self.assertGreaterEqual(len(result['adopted']),1)
        self.assertTrue(result['adopted_meta_used_for_later_self_revision'])
        self.assertTrue(result['meta_continuation_probes'][0]['new_meta_measured_gain'])
        self.assertTrue(any(req['messages'][0]['content'].startswith('META_V1') for req in provider.requests))
        self.assertLessEqual(result['calls'],16)

    def test_fixed_meta_ablation_retains_seed_revision_code(self):
        agent=ProgramAgent(Provider(),phase='repair',env=Env(),arm='fixed_meta')
        child=agent.edit_candidate({'source':U1},agent.u)
        self.assertEqual(child.function_hash('revise'),seed_program().function_hash('revise'))
        self.assertNotEqual(child.function_hash('improve'),seed_program().function_hash('improve'))

    def test_unchanged_attribution_without_observed_failure_does_not_trigger_false_self_blame(self):
        provider=Provider();agent=ProgramAgent(provider,phase='diagnosis',decision={'agent':'a','step':0})
        api=InvocationAPI(agent,agent.u,'fixture')
        result=api.self_diagnose([{'stage':'diagnostic_improvement_attempt','submitted_patch':False,
            'point_changed':False,'gold_correctness':'unobserved','process_failure_established':False}])
        self.assertEqual(result['cause_status'],'unresolved')
        self.assertEqual(provider.calls,0)

    def test_static_diagnosis_runs_without_an_environment_replay_budget(self):
        from test_v28_attachment import fixture
        class NullProvider(Provider):
            def generate(self,req):self.calls+=1;return {'patch':None}
        state,cards=fixture();provider=NullProvider()
        result=ProgramAgent(provider,phase='diagnosis',arm='fixed_u',checkpoint=state,
            decision={'agent':cards[0]['agent'],'step':cards[0]['step']},max_replays=0,max_rounds=1).run()
        self.assertEqual(result['calls'],1)
        self.assertEqual(len(result['trials']),1)

    def test_diagnostic_hypothesis_is_not_relabelled_as_an_improver_action(self):
        from test_v28_attachment import fixture
        state,cards=fixture();agent=ProgramAgent(Provider(),phase='diagnosis',checkpoint=state,decision={'agent':'a','step':0})
        agent.trials=[{'proposal':{'patch':{'action':'TASK_ERROR_HYPOTHESIS_NEEDLE'}},'outcome':{'point_changed':False}}]
        self.assertNotIn('TASK_ERROR_HYPOTHESIS_NEEDLE',json.dumps(agent.context()['trajectory']))

    def test_neutral_search_parent_is_not_a_claimed_gain_and_its_meta_must_produce_a_tested_descendant(self):
        neutral='''def improve(ctx, api):
    return ctx["trials"][-1]["proposal"]
def revise(ctx, api):
    return api.ask("META_NEUTRAL learned future self-edit procedure", {"source":ctx["source"],"trials":ctx["trials"]})
'''
        class NeutralProvider(Provider):
            def generate(self,req):
                system=req['messages'][0]['content']
                if system.startswith('Modify this agent') or system.startswith('META_NEUTRAL'):
                    self.calls+=1;self.used_tokens+=100;self.requests.append(req)
                    return {'source':U1 if system.startswith('META_NEUTRAL') else neutral,'change_summary':'Fixture only'}
                return super().generate(req)
        env=Env();b=[{'requestor':'user','name':'b','arguments':{}}]
        agent=ProgramAgent(NeutralProvider(),phase='repair',env=env,arm='recursive',
            initial_feedback=[{'trial':{'changes':b,'outcome':env.execute(b)}}],max_calls=16,max_replays=20)
        result=agent.run()
        self.assertEqual(len(result['neutral_explorations']),1)
        self.assertFalse(result['neutral_explorations'][0]['verified_task_gain'])
        self.assertTrue(result['activated_meta_used_for_later_self_revision'])
        self.assertTrue(result['meta_continuation_probes'][0]['new_meta_measured_gain'])
        self.assertTrue(result['best']['outcome']['success'])
        pair=[r['task_context_hash'] for r in result['records'] if r.get('stage')=='program_execution' and r.get('mode') in {'old_U_probe','new_U_probe'}]
        self.assertEqual(pair[0],pair[1])


if __name__=='__main__':unittest.main()
