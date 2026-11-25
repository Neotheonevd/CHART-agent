"""Engineering-only fixtures. No model API or benchmark gain claims."""
import copy
import json
import pytest

from test_v28_attachment import fixture,ScriptedProvider
from test_executable_repair_skills import SPEC,World,library,tool
from v28_rsi.core import digest,original
from v28_rsi.evolution import V28EvolutionSession
from v28_rsi.repair import RepairSession,OPERATOR,PLANNER
from v28_rsi.additive_memory import ExperienceLedger,SkillLedger,MemoryV28Session,preserve_verification,predicate_successor,evidence_successor
from v28_rsi.additive_repair import DiagnosisAttachment,AdditiveRepairSession,NativeBudget
from v28_rsi.additive_learning import learn_shared_experience,diagnose_and_patch,test_successor as native_test_successor
from run_v28_additive_upgrade import run_arm,shared_prefix,_MirroredNotes,cohort_subset


def proof():
    state,cards=fixture();result=V28EvolutionSession(state,ScriptedProvider(cards),mode='legacy',max_calls=1).run()
    return DiagnosisAttachment.from_result(state,result)


def test_rejected_skill_gets_one_charged_corrective_request_not_a_transport_retry():
    from v28_rsi.additive_learning import propose_new_evidence_skill
    spec,skill=verified();prefix=skill['steps'][:2]
    raw={'skills':[{'name':'fixture_repair','goal_terms':['fixture'],'evidence_refs':['episode'],
        'probes':[],'rules':[{k:v for k,v in skill['steps'][2].items() if k!='op'}],
        'verification':[{'actor':'assistant','tool':'fixture_verify','args':{}}]}]}
    bad=copy.deepcopy(raw);bad['skills'][0]['rules'][0]['when']={'eq':{'ref':'input.abroad','value':True}}
    class Compiler:
        def __init__(self):self.requests=[]
        def generate(self,req):
            self.requests.append(req)
            return copy.deepcopy(bad if len(self.requests)==1 else raw)
    provider=Compiler()
    child,receipt=propose_new_evidence_skill(provider,[{'evidence_ref':'episode','facts':{}}],spec,prefix)
    assert len(provider.requests)==2 and provider.requests[0]!=provider.requests[1]
    feedback=json.loads(provider.requests[1]['messages'][1]['content'])
    assert feedback['actual_validation_error']=='Predicate takes two operands'
    assert feedback['rejected_candidate']==bad and receipt['validation_corrections'][0]['raw']==bad
    assert child['steps'][-1]['op']=='evaluate'
    class Broken:
        calls=0
        def generate(self,req):self.calls+=1;raise ConnectionError('transport failure')
    broken=Broken()
    with pytest.raises(ConnectionError):propose_new_evidence_skill(broken,[{'evidence_ref':'episode','facts':{}}],spec,prefix)
    assert broken.calls==1


def test_empty_args_adapter_only_expands_declared_parameterless_calls():
    from v28_rsi.additive_learning import explicit_empty_arguments
    spec,_=verified()
    raw={'skills':[{'rules':[{'actor':'assistant','tool':'fixture_verify'},
                             {'actor':'assistant','tool':'fixture_fix'}]}]}
    adapted,edits=explicit_empty_arguments(raw,spec)
    assert adapted['skills'][0]['rules'][0]['args']=={} and len(edits)==1
    assert 'args' not in adapted['skills'][0]['rules'][1]
    assert 'args' not in raw['skills'][0]['rules'][0]


def test_learning_focus_uses_witnessed_procedures_not_task_ids_or_gold():
    from types import SimpleNamespace
    from run_v28_additive_upgrade import learning_family
    def session(goal,success,n):
        return SimpleNamespace(env=SimpleNamespace(public_instructions={'reason_for_call':goal}),
            best={'outcome':{'success':success},'changes':[{}]*n})
    items=[session('MMS not working',False,0),session('MMS not working',True,6),
           session('No Service on my phone',False,0),session('No Service on my phone',True,4)]
    assert learning_family([items[0],items[2]],items)=='service'


def test_cross_run_cache_requires_sealed_identical_complete_requests_and_preserves_cost(tmp_path,monkeypatch):
    import run_v28_additive_upgrade as runner
    from types import SimpleNamespace
    prior=tmp_path/'prior';out=tmp_path/'next';prior.mkdir();out.mkdir()
    leaf=prior/'calls'/'one';leaf.mkdir(parents=True)
    request={'messages':[{'role':'user','content':'json fixture'}]};raw={'answer':'fixture'}
    save=lambda p,v:p.write_text(json.dumps(v),encoding='utf-8')
    save(prior/'PREDICTIONS_FROZEN.json',{'sha256':'fixture'})
    save(leaf/'REQUEST.json',request);save(leaf/'RESULT.json',raw)
    save(leaf/'api.json',{'receipts':[{'status':'COMPLETE','request_hash':digest(request),
        'parsed_response_hash':digest(raw),'usage':{'total_tokens':12}}]})
    cfg={'source':'prior','prediction_seal':runner.sha(prior/'PREDICTIONS_FROZEN.json'),
         'files':{p.relative_to(prior).as_posix():runner.sha(p) for p in leaf.glob('*.json')},
         'ledger':{'physical_calls':3,'known_tokens':12,'reserved_or_inflight_tokens':7,
                   'recovery_prefix_cost':{'physical_calls':1,'known_tokens':5,'reserved_tokens':2}}}
    save(out/'REUSE_COMPLETE.json',cfg)
    monkeypatch.setattr(runner,'study',lambda name:tmp_path/name)
    class Dry:
        def __init__(self,*a,**kw):pass
        def prepare(self,request):return request,100
    base=SimpleNamespace(HTTPDiagnosisProvider=Dry,HTTPConfig=Dry,register_cached_completions=lambda *args:None)
    gate=SimpleNamespace(bank={},invalid_bank={})
    runner.register_prior(out,gate,base)
    assert gate.bank[digest(request)][:2]==(raw,12)
    assert gate.prefix=={'physical_calls':4,'known_tokens':17,'reserved_tokens':9,'source':'prior'}
    save(leaf/'REQUEST.json',{'changed':True})
    with pytest.raises(AssertionError):runner.register_prior(out,gate,base)


def memory():
    return ExperienceLedger([{'phase':'repair','family':'*','text':'Keep separate objects distinct and verify actual outcomes.',
        'evidence_refs':['observed-training']}])


def verified():
    spec=copy.deepcopy(SPEC);spec['read_only_tools'].append(tool('fixture_verify',[],actor='assistant'))
    value=library()['skills'][0]
    value['steps'].insert(-1,{'op':'emit','actor':'assistant','tool':'fixture_verify','args':{}})
    return spec,value


def world(spec=None):
    value=World();value.stats={}
    if spec:value.replay_specification=lambda:spec
    return value


class RepairProvider:
    max_calls=20
    def __init__(self):self.requests=[];self.calls=self.used_tokens=0;self.unknown_reserved_tokens=0
    def generate(self,request):
        self.requests.append(copy.deepcopy(request));self.calls+=1;self.used_tokens+=10
        data=json.loads(request['messages'][1]['content']);prompt=request['messages'][0]['content']
        if prompt.startswith(OPERATOR):return {'procedure':'Discover current identities, repair and verify','reason':'fixture'}
        assert prompt.startswith(PLANNER)
        observations=data.get('read_only_observations',[])
        if not observations:return {'queries':[{'requestor':'assistant','name':'discover_customer','arguments':{'phone_number':'555-123-9999'}}],'changes':None}
        if len(observations)==1:return {'queries':[{'requestor':'assistant','name':'lookup_line','arguments':{'id':'right-line'}}],'changes':None}
        return {'queries':[],'changes':[{'requestor':'assistant','name':'fixture_fix','arguments':{'customer_id':'ACTUAL-C','line_id':'right-line'}}]}


def test_actual_v28_receipt_required_not_a_renamed_independent_planner():
    p=proof();assert p.core_sha256
    with pytest.raises(ValueError):AdditiveRepairSession(RepairProvider(),NativeBudget(world()),attachment={'v28':True},experience=memory())
    state,_=fixture()
    with pytest.raises(ValueError):DiagnosisAttachment.from_result(state,{'mode':'legacy','original_v28_core_unmodified':True,'decision':{},'records':[]})


def test_disabled_extension_exactly_collapses_to_original_fixed_repair_requests():
    left=RepairProvider();right=RepairProvider();attachment=proof()
    base=RepairSession(left,NativeBudget(world()),mode='fixed_u',max_calls=4,rounds=1,diagnosis=attachment.decision).run()
    enhanced=AdditiveRepairSession(right,NativeBudget(world()),attachment=attachment,experience=ExperienceLedger(),max_calls=4,rounds=1).run()
    assert base['best']['outcome']==enhanced['best']['outcome']
    assert left.requests==right.requests and enhanced['calls']==base['calls']==4


def test_experience_is_the_same_bottom_layer_in_both_enhanced_branches():
    m=memory();providers=[RepairProvider(),RepairProvider()];results=[]
    for provider,skills in zip(providers,(None,SkillLedger())):
        session=AdditiveRepairSession(provider,NativeBudget(world()),attachment=proof(),experience=m,skills=skills,max_calls=4,rounds=1)
        results.append(session.run())
    assert providers[0].requests==providers[1].requests
    assert results[0]['experience_hash']==results[1]['experience_hash']==m.snapshot()['hash']
    assert all('persistent_procedural_experience' in json.loads(r['messages'][1]['content']) for r in providers[1].requests)


def test_original_v28_comparator_system_and_evidence_remain_unchanged_with_memory():
    state,cards=fixture();before=state.legacy_request();provider=ScriptedProvider(cards)
    result=MemoryV28Session(state,provider,memory=[{'procedure':'Check decisive premises against actual source'}],
        mode='fixed_u',max_calls=5,max_rounds=1).run()
    comparisons=[r for r in result['records'] if r['stage']=='original_v28_comparison']
    assert comparisons and all(r['request']['messages'][0]['content']==original.SYSTEM for r in comparisons)
    assert state.legacy_request()==before and result['source_and_initial_explanations_preserved']
    assert all('persistent_procedural_experience' in json.loads(r['request']['messages'][1]['content'])
        for r in result['records'] if r['stage']!='original_v28_comparison')


@pytest.mark.parametrize('mutation',['delete','weaken','move_after_evaluation','move_before_repair'])
def test_skill_cannot_drop_weaken_or_delay_original_verification(mutation):
    spec,parent=verified();child=copy.deepcopy(parent)
    if mutation=='delete':child['steps'].pop(-2)
    elif mutation=='weaken':child['steps'][-2]['when']={'eq':[{'ref':'input.abroad'},True]}
    elif mutation=='move_after_evaluation':child['steps'][-2],child['steps'][-1]=child['steps'][-1],child['steps'][-2]
    else:child['steps'][2],child['steps'][3]=child['steps'][3],child['steps'][2]
    with pytest.raises(ValueError):preserve_verification(parent,child,spec)


def test_predicate_editor_cannot_touch_verification_gate():
    spec,parent=verified();index=len(parent['steps'])-2
    delta={'parent_hash':digest(parent),'edits':[{'step_index':index,'when':{'eq':[{'ref':'input.abroad'},True]}}],
        'evidence_refs':['real-training-ref']}
    with pytest.raises(ValueError):predicate_successor(parent,delta,spec,['real-training-ref'])


def test_runtime_restores_observed_verification_in_later_model_plan_without_extra_call():
    spec,parent=verified();parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    p=RepairProvider();session=AdditiveRepairSession(p,NativeBudget(world(spec)),attachment=proof(),experience=memory(),
        skills=SkillLedger([parent]),max_calls=4,rounds=1)
    result=session.run()
    assert result['best']['outcome']['success'] and p.calls==4
    assert result['best']['changes'][-1]['name']=='fixture_verify'
    restored=[e for e in result['additive_attachment_events'] if e['stage']=='verification_restored']
    assert restored and restored[-1]['extra_model_calls']==0
    raw=[r['response'] for r in result['records'] if r['stage']=='repair_proposal'][-1]
    assert all(a['name']!='fixture_verify' for a in raw['changes'])


def test_verification_before_a_mutation_is_not_miscounted_as_final_verification():
    spec,parent=verified();parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    class Provider(RepairProvider):
        def generate(self,request):
            self.calls+=1
            return {'queries':[],'changes':[{'requestor':'assistant','name':'fixture_verify','arguments':{}},
                {'requestor':'assistant','name':'fixture_fix','arguments':{'customer_id':'ACTUAL-C','line_id':'right-line'}}]}
    provider=Provider();s=AdditiveRepairSession(provider,NativeBudget(world(spec)),attachment=proof(),experience=memory(),
        skills=SkillLedger([parent]),max_calls=4,rounds=1)
    s.run_skills();raw=s.ask('repair_proposal',PLANNER,{})
    assert [a['name'] for a in raw['changes']]==['fixture_verify','fixture_fix','fixture_verify'] and provider.calls==1


def test_source_history_preserves_readonly_tool_response_before_dependent_plan():
    from run_v28_additive_upgrade import witnessed_history
    env=NativeBudget(world());query={'name':'discover_customer','arguments':{'phone_number':'555-123-9999'},'requestor':'assistant'}
    env.diagnose(query['name'],query['arguments'],query['requestor'])
    first={'records':[{'stage':'repair_proposal','response':{'queries':[query],'changes':None}},
        {'stage':'repair_proposal','response':{'queries':[],'changes':[]}}],
        'feedback':[{'trial':{'changes':[],'outcome':env.execute([])}}]}
    h=witnessed_history(first,env)
    q_index=next(i for i,e in enumerate(h) if e['name']=='RepairAgent' and json.loads(e['content'])['actual_response'].get('queries'))
    assert h[q_index+1]['name']=='Tool' and 'customer_id' in h[q_index+1]['content']
    assert h[q_index+2]['name']=='RepairAgent'


def test_zero_new_recoveries_are_archived_without_active_execution_and_anchor_is_kept():
    spec,parent=verified();ledger=SkillLedger([parent]);child=copy.deepcopy(parent);child['name']='new_method'
    child['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},False]}
    same=[{'parent_success':True,'candidate_success':True,'execution_complete':True}]*2
    decision=ledger.record(child,same,split='train',spec=spec,refs=['real-training-ref'],parent=parent)
    assert not decision['active'] and len(ledger.archive)==1 and not ledger.active
    better=copy.deepcopy(same);better[0]['parent_success']=False
    decision=ledger.record(child,better,split='train',spec=spec,refs=['real-training-ref'],parent=parent)
    assert decision['active'] and ledger.selected('Fix fixture')==[child,parent]


def test_memory_and_skill_test_freeze_cannot_be_bypassed_by_training_flag():
    m=memory();m.freeze()
    with pytest.raises(ValueError):m.append({'phase':'repair','family':'*','text':'new','evidence_refs':['r']},split='train')
    spec,parent=verified();ledger=SkillLedger([parent]);ledger.freeze()
    with pytest.raises(ValueError):ledger.record(parent,[],split='train',spec=spec,refs=['real-training-ref'],parent=parent)


def test_note_updates_are_atomic_and_only_known_corrections_supersede_old_notes():
    m=memory();old=m.notes[0]['id'];before=m.snapshot()
    class Provider:
        def generate(self,request):return {'notes':[
            {'phase':'repair','family':'*','text':'valid correction','evidence_refs':['actual'], 'supersedes':[old]},
            {'phase':'repair','family':'*','text':'unwitnessed','evidence_refs':['invented']}]}
    with pytest.raises(ValueError):learn_shared_experience(Provider(),[{'evidence_ref':'actual'}],m)
    assert m.snapshot()==before
    m.append({'phase':'repair','family':'*','text':'valid correction','evidence_refs':['actual'],'supersedes':[old]},split='train',evidence_refs=['actual'])
    assert len(m.notes)==2 and m.selected(phase='repair',family='data')[0]['text']=='valid correction'


def test_native_budget_does_not_convert_invalid_none_plan_into_initial_snapshot():
    class StrictWorld(World):
        def execute(self,changes=()):
            if changes is None:raise ValueError('Invalid plan')
            return super().execute(changes)
    env=NativeBudget(StrictWorld(),queries=1,replays=1);assert not env.execute()['success']
    with pytest.raises(ValueError):env.execute(None)
    assert env.replays==1


def test_shared_prefix_really_calls_original_comparator_after_witnessed_failure(monkeypatch):
    import run_v28_additive_upgrade as runner
    state,cards=fixture();comparison=ScriptedProvider(cards);seen=[]
    class Front:
        def __init__(self,provider,case_id,public):seen.append(public)
        def run(self):return state,{'fixture_frontend':True}
    monkeypatch.setattr(runner,'Frontend',Front)
    class Prefix:
        def generate(self,r):
            if r['messages'][0]['content']==original.SYSTEM:return comparison.generate(r)
            if r['messages'][0]['content'].startswith(OPERATOR):return {'procedure':'try a harmless fixture plan'}
            return {'queries':[],'changes':[]}
    context=shared_prefix({'case_id':'fixture'},Prefix(),NativeBudget(world()))
    assert context['v28_executed'] and isinstance(context['diagnosis'],DiagnosisAttachment)
    assert comparison.requests[0]['messages'][0]['content']==original.SYSTEM
    assert any(e['name']=='RepairAgent' for e in seen[0]['history'])
    assert any(e['name']=='Tool' for e in seen[0]['history'])


def test_native_candidate_tests_use_same_remaining_allowance_and_no_extra_models():
    spec,parent=verified();parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    child=copy.deepcopy(parent);child['name']='corrected_condition';child['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},False]}
    provider=RepairProvider();session=AdditiveRepairSession(provider,NativeBudget(world(spec)),attachment=proof(),experience=memory(),
        skills=SkillLedger([parent]),max_calls=4,rounds=1)
    pairs=native_test_successor([session],parent,child)
    assert provider.calls==0 and pairs[0]['parent_success'] is False and pairs[0]['candidate_success'] is True
    assert session.env.queries<=session.env.query_cap and session.env.replays<=session.env.replay_cap
    assert pairs[0]['branches']['parent']['queries']<=pairs[0]['same_query_allowance']
    assert pairs[0]['branches']['candidate']['queries']<=pairs[0]['same_query_allowance']
    assert session.best['outcome']['success']


def test_local_io_retry_does_not_retry_model_request(tmp_path,monkeypatch):
    from v28_rsi import additive_io
    replace=additive_io.os.replace;calls=[]
    def temporary_lock(src,dst):
        calls.append((src,dst))
        if len(calls)<3:raise PermissionError('fixture Windows read lock')
        return replace(src,dst)
    monkeypatch.setattr(additive_io.os,'replace',temporary_lock);monkeypatch.setattr(additive_io.time,'sleep',lambda _:None)
    p=tmp_path/'ledger.json';additive_io.durable_save(p,{'actual':1})
    assert json.loads(p.read_text())=={'actual':1} and len(calls)==3


def test_cohort_pilot_contains_all_three_public_families_without_outcome_selection():
    from run_capability_pilot import read,study
    rows=cohort_subset(read(study('skill_stream_81')/'COHORT.json'),12)
    assert len(rows)==12
    for split in ('train','test'):
        assert {r['family'] for r in rows if r['stream_split']==split}=={'mms','data','service'}
    assert len({r['public_signature'] for r in rows})==12


def test_future_note_updates_do_not_rewrite_the_memory_used_by_an_old_task():
    m=memory();session=AdditiveRepairSession(RepairProvider(),NativeBudget(world()),attachment=proof(),experience=m,max_calls=4,rounds=1)
    before=session.experience_view.snapshot()['hash']
    m.append({'phase':'repair','family':'*','text':'New later experience','evidence_refs':['new']},split='train')
    result=session.run()
    assert result['experience_hash']==before and before!=m.snapshot()['hash']


def test_actual_evidence_probe_can_repair_a_condition_without_rewriting_old_actions():
    spec,parent=verified();spec['read_only_tools'].append(tool('fixture_status',[]))
    parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    delta={'parent_hash':digest(parent),'add_probes':[{'actor':'assistant','tool':'fixture_status','args':{},'as':'observed_status'}],
        'edits':[{'step_index':2,'when':{'contains':[{'ref':'observed_status.text'},'ready']}}],'evidence_refs':['real-training-ref']}
    child=evidence_successor(parent,delta,spec,['real-training-ref'])
    w=world(spec);original_query=w.diagnose
    w.diagnose=lambda name,args,requestor:{'text':'ready'} if name=='fixture_status' else original_query(name,args,requestor)
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.additive_repair import NoSkillModel
    from v28_rsi.executable_repair_skills import SkillRuntime
    e=ProgramAgent(NoSkillModel(),phase='repair',env=NativeBudget(w),max_calls=0,max_queries=8,max_replays=4)
    result=SkillRuntime(e).run(child)
    assert result['status']=='complete' and e.incumbent['outcome']['success']
    assert [n['args'] for n in child['steps'] if n['op']=='emit']==[n['args'] for n in parent['steps'] if n['op']=='emit']


def test_complete_deferred_runner_has_real_v28_receipts_shared_memory_and_charged_learning(tmp_path,monkeypatch):
    import run_v28_additive_upgrade as runner
    import run_three_capability_trial as base
    import run_attribution
    from v28_rsi.additive_io import durable_save
    spec,parent=verified();parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    out=tmp_path/'run';out.mkdir()
    rows=[{'ordinal':i,'case_id':'fixture_'+str(i),'task_id':'host_only_'+str(i),'family':'data',
        'stream_split':'train' if i<3 else 'test'} for i in range(6)]
    durable_save(out/'COHORT.json',rows);durable_save(out/'ANCHORS.json',[parent])
    durable_save(out/'INITIAL_EXPERIENCE.json',memory().snapshot())
    durable_save(out/'PROTOCOL.json',{'global_new_calls':500,'global_known_plus_reserved_tokens':1000000,'scope':'OFFLINE ENGINEERING FIXTURE, no empirical result'})
    state,cards=fixture();comparison=ScriptedProvider(cards)
    class Front:
        def __init__(self,*args):pass
        def run(self):return state,{'engineering_fixture':True}
    class Gate:
        stop=False
        def __init__(self,path):
            self.out=path;self.bank={};self.requests=[]
            durable_save(path/'GLOBAL_LEDGER.json',{'physical_calls':0,'known_tokens':0,'reserved_or_inflight_tokens':0,'engineering_only':True})
        def accounting(self,folder):return {'logical_tokens':10}
        def generate(self,folder,request):
            self.requests.append(copy.deepcopy(request));key=digest(request)
            if key not in self.bank:
                prompt=request['messages'][0]['content'];data=json.loads(request['messages'][1]['content'])
                if prompt==original.SYSTEM:raw=comparison.generate(request)
                elif prompt.startswith(OPERATOR):raw={'procedure':'Discover facts and apply fixture action'}
                elif prompt.startswith(PLANNER):
                    if 'shared_v28' in folder.parts:raw={'queries':[],'changes':[]}
                    else:
                        obs=data.get('read_only_observations',[])
                        if not obs:raw={'queries':[{'requestor':'assistant','name':'discover_customer','arguments':{'phone_number':'555-123-9999'}}],'changes':None}
                        elif len(obs)==1:raw={'queries':[{'requestor':'assistant','name':'lookup_line','arguments':{'id':'right-line'}}],'changes':None}
                        else:raw={'queries':[],'changes':[{'requestor':'assistant','name':'fixture_fix','arguments':{'customer_id':'ACTUAL-C','line_id':'right-line'}}]}
                elif prompt.startswith('Extract at most3'):
                    raw={'notes':[{'phase':'repair','family':'*','text':'Retain observed verification and separate independent states.',
                        'evidence_refs':[data['allowed_evidence_refs'][0]]}]}
                elif prompt.startswith('Diagnose ONE'):
                    raw={'defect':'Fixture gating wrongly skips witnessed action','evidence_refs':[data['allowed_evidence_refs'][0]],
                        'target_step':2,'verification_obligation':'Keep actual readonly verification'}
                elif prompt.startswith('Correct the diagnosed'):
                    raw={'parent_hash':data['parent_hash'],'edits':[{'step_index':2,'when':{'eq':[{'ref':'line.roaming_enabled'},False]}}],
                        'evidence_refs':[data['allowed_evidence_refs'][0]]}
                else:raise AssertionError(prompt[:80])
                self.bank[key]=raw
            durable_save(folder/'CACHE.json',{'logical_tokens':10,'reused_from':'OFFLINE FIXTURE'})
            return copy.deepcopy(self.bank[key])
    monkeypatch.setattr(runner,'study',lambda _:out);monkeypatch.setattr(runner,'verify',lambda _:None)
    monkeypatch.setattr(runner,'load_config',lambda:None);monkeypatch.setattr(runner,'install_io_safety',lambda:Gate)
    monkeypatch.setattr(runner,'environment',lambda _:world(spec));monkeypatch.setattr(runner,'Frontend',Front)
    monkeypatch.setenv('DEEPSEEK_API_BASE','https://api.deepseek.com')
    monkeypatch.setattr(base.transport.transport,'MAX_CALLS',base.transport.transport.MAX_CALLS)
    monkeypatch.setattr(base.transport.transport,'MAX_TOKENS',base.transport.transport.MAX_TOKENS)
    monkeypatch.setattr(run_attribution.HTTPDiagnosisProvider,'generate',lambda *a:(_ for _ in ()).throw(AssertionError('No real API permitted')))
    runner.execute('fixture')
    predictions=json.loads((out/'PREDICTIONS.json').read_text(encoding='utf-8'))
    result=json.loads((out/'RESULTS.json').read_text(encoding='utf-8'))
    assert len(predictions)==6 and result['ledger']['physical_calls']==0
    assert any(u.get('stage')=='skill_successor' and u.get('decision',{}).get('active') for u in result['updates'])
    for row in predictions:
        assert all(row[a]['v28_executed'] for a in runner.ARMS)
        assert row['v28_experience']['experience_hash']==row['v28_rsi']['experience_hash']
        assert all(row[a]['total_logical_calls']<=runner.CASE_CALLS for a in runner.ARMS)
        if row['split']=='test':assert row['v28_rsi']['logical_suffix_calls']==0
