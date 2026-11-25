"""Engineering fixtures only: no API, benchmark labels or empirical gain claims."""
import copy
import json
from types import SimpleNamespace
import pytest

from test_v28_additive_upgrade import verified,proof,RepairProvider
from test_executable_repair_skills import World
from v28_rsi.core import digest
from v28_rsi.additive_repair import NativeBudget
from v28_rsi.additive_memory import SkillLedger
from v28_rsi.executable_repair_skills import SkillError
from draft_rsi.evidence import validate_evidence,apply_delta
from draft_rsi.lineage import DraftLedger
from draft_rsi.learning import DiverseMemory,learn_draft,update_memory
from draft_rsi.validation import ValidationBank


def native(spec,variant=0):
    world=World();world.stats={};world.public_instructions={**world.public_instructions,'engineering_variant':variant}
    world.replay_specification=lambda:spec
    original=world.diagnose
    world.diagnose=lambda name,args,actor:{'text':'ready'} if name=='fixture_verify' else original(name,args,actor)
    return NativeBudget(world,queries=32,replays=32)


def session(spec,variant=0,success=False):
    env=native(spec,variant)
    return SimpleNamespace(env=env,best={'outcome':{**env.execute(),'success':success}},
        feedback=[],diagnosis=None,skill_feedback=[])


def bank(spec):
    value=ValidationBank()
    for i in range(2):value.add('e'+str(i),session(spec,i),session(spec,i),split='train',round_index=i)
    return value


def graph():
    spec,value=verified();value['steps'][2]['when']={'eq':[{'ref':'input.abroad'},True]}
    return spec,value


class Compiler:
    def __init__(self):self.requests=[]
    def generate(self,request):
        self.requests.append(copy.deepcopy(request));p=json.loads(request['messages'][-1]['content'])
        if p['edit_base'] is None:
            _,skill=graph();skill['evidence_refs']=p['allowed_evidence_refs']
            return {'skills':[skill]}
        return {'parent_hash':p['parent_hash'],'edits':[{'step_index':2,'when':None}],
            'add_probes':[],'add_actions':[],'evidence_refs':p['allowed_evidence_refs']}


def test_failed_draft_is_really_the_next_parent_and_child_is_used_on_later_native_task():
    from run_v28_lineage_upgrade import solve
    spec,parent=graph();ledger=DraftLedger();b=bank(spec);compiler=Compiler()
    one=learn_draft(compiler,ledger,b,family='*',spec=spec,prefix=parent['steps'][:2],experience=[],round_index=0)
    assert not one['native_qualification']['active'] and not ledger.active
    assert not ledger.selected('Fix the fixture')
    saved=ledger.snapshot();ledger=DraftLedger.restore(saved)
    two=learn_draft(compiler,ledger,b,family='*',spec=spec,prefix=parent['steps'][:2],experience=[],round_index=1)
    assert two['parent_id']==one['node_id'] and two['generation']==1 and two['mode']=='revise_inherited_draft'
    assert json.loads(compiler.requests[1]['messages'][-1]['content'])['inherited_parent']['id']==one['node_id']
    assert two['native_qualification']['active'] and two['native_qualification']['new_recoveries']==2
    memory=DiverseMemory();model=RepairProvider();env=native(spec,99)
    context={'solved_in_shared_prefix':False,'diagnosis':proof(),
        'initial':{'changes':[],'outcome':env.execute()},'initial_feedback':[]}
    _,result=solve('evolving_skills',model,env,context,memory,SkillLedger(),ledger,'test')
    assert result['success'] and model.calls==0
    assert result['actual_skill_feedback'][0]['skill_hash']==digest(ledger.active[0]['skill'])
    assert result['actual_skill_feedback'][0]['actual_evaluations'][0]['success'] is True
    # Development validation did not rewrite the online failure.
    assert all(not e['session'].best['outcome']['success'] for e in b.entries.values())
    assert all(e['session'].validation_success['outcome']['success'] for e in b.entries.values())


def test_missing_initial_field_rejected_and_fixed_by_actual_probe_and_delta():
    spec,skill=graph();skill['steps'][2]['when']={'contains':[{'ref':'initial.check_app_permissions'},'ready']}
    with pytest.raises(SkillError,match='unbound initial diagnostic'):
        validate_evidence(skill,spec,skill['evidence_refs'],{'status'})
    malformed=copy.deepcopy(skill);malformed['steps'][2]['when']={'contains':[{'ref':'initial.status.text'},'ready']}
    with pytest.raises(SkillError,match='unbound initial diagnostic'):validate_evidence(malformed,spec,skill['evidence_refs'],{'status'})
    delta={'parent_hash':digest(skill),'edits':[{'step_index':2,'when':{'contains':[{'ref':'permission_probe.text'},'ready']}}],
        'add_probes':[{'op':'query','actor':'assistant','tool':'fixture_verify','args':{},'as':'permission_probe','scope':'initial'}],
        'add_actions':[],'evidence_refs':['observed']}
    child=apply_delta(skill,delta,spec,['observed','real-training-ref'],{'status'})
    assert child['steps'][2]['op']=='query' and child['steps'][3]['when']==delta['edits'][0]['when']
    bad=copy.deepcopy(delta);bad['edits']=[{'step_index':3,'when':{'eq':[1,0]}}]
    with pytest.raises(SkillError,match='verification'):apply_delta(skill,bad,spec,['observed'],{'status'})


def test_invalid_successor_stays_in_lineage_and_cannot_weaken_old_verification():
    spec,parent=graph();ledger=DraftLedger();b=bank(spec);compiler=Compiler()
    first=learn_draft(compiler,ledger,b,family='*',spec=spec,prefix=parent['steps'][:2],experience=[],round_index=0)
    class Bad:
        def generate(self,request):
            p=json.loads(request['messages'][-1]['content'])
            return {'parent_hash':p['parent_hash'],'edits':[{'step_index':3,'when':{'eq':[1,0]}}],
                'add_probes':[],'add_actions':[],'evidence_refs':p['allowed_evidence_refs']}
    rejected=learn_draft(Bad(),ledger,b,family='*',spec=spec,prefix=parent['steps'][:2],experience=[],round_index=1)
    assert rejected['validation_error'] and ledger.parent('*')['skill'] is None
    child=learn_draft(compiler,ledger,b,family='*',spec=spec,prefix=parent['steps'][:2],experience=[],round_index=2)
    payload=json.loads(compiler.requests[-1]['messages'][-1]['content'])
    assert child['parent_id']==rejected['node_id'] and child['generation']==2
    assert payload['inherited_parent']['id']==rejected['node_id'] and payload['edit_base']['id']==first['node_id']
    assert child['native_qualification']['active']


def test_accumulating_bank_retains_old_cases_protects_episode_identity_and_charges_original_pools():
    spec,skill=graph();b=bank(spec)
    for i in range(2,12):b.add('e'+str(i),session(spec,i,success=i%2==0),None,split='train',round_index=i)
    chosen=b.select(skill,limit=6,protected=['e0'])
    assert chosen[0]['id']=='e0' and any(e['round']>=10 for e in chosen)
    assert len(b.examples())==8 and len(b.entries)==12
    with pytest.raises(SkillError,match='collision'):b.add('e0',session(spec,99),None,split='train',round_index=2)
    for e in b.entries.values():e['session'].env.replays=e['session'].env.replay_cap
    pairs=b.compare(skill,SkillLedger())
    assert pairs and all(not p['execution_complete'] for p in pairs)
    b.freeze()
    with pytest.raises(SkillError):b.compare(skill,SkillLedger())
    with pytest.raises(SkillError):b.add('test',session(spec),None,split='test',round_index=30)


def test_same_memory_and_old_skills_produce_identical_frozen_control_without_new_active_skill():
    from run_v28_lineage_upgrade import solve
    spec,anchor=graph();fixed=SkillLedger([anchor]);evolving=DraftLedger([anchor])
    evolving.record(family='*',proposal={'failed_draft':'fixture'},skill=None,feedback={'error':'fixture'},
        parent_id=None,split='train',round_index=0,error='Invalid graph')
    memory=DiverseMemory([{'phase':'repair','family':'*','text':'Bind observed identities and verify native results.','evidence_refs':['observed']}])
    providers=[];results=[]
    for arm in ('fixed_skills','evolving_skills'):
        env=native(spec);provider=RepairProvider()
        context={'solved_in_shared_prefix':False,'diagnosis':proof(),
            'initial':{'changes':[],'outcome':env.execute()},'initial_feedback':[]}
        _,result=solve(arm,provider,env,context,memory,fixed,evolving,'test')
        providers.append(provider);results.append(result)
    assert providers[0].requests==providers[1].requests and results[0]['success']==results[1]['success']
    assert results[0]['experience_hash']==results[1]['experience_hash']


def test_imported_rejected_candidates_are_independent_roots_and_remain_undeployed():
    spec,skill=graph();one={'skill':skill,'pairs':[],'decision':{'new_recoveries':1,'native_successes':1,'regressions':0}}
    other=copy.deepcopy(one);other['decision']['new_recoveries']=0;other['skill']['name']='other_root'
    ledger=DraftLedger();ledger.import_rejected([one,other],source='training-only',initial_keys={'status'},spec=spec)
    assert len(ledger.nodes)==2 and all(n['parent_id'] is None for n in ledger.nodes)
    assert ledger.parent('*')['origin']['archive_index']==0 and not ledger.active and not ledger.selected('fixture')


def test_alias_corrections_preserve_archive_and_near_duplicate_retrieval_is_diverse():
    original={'phase':'repair','family':'*','text':'Check the actual device state before acting.','evidence_refs':['old']}
    memory=DiverseMemory([original]);seen=[]
    def generate(request):
        p=json.loads(request['messages'][-1]['content']);seen.append(p)
        return {'notes':[{'phase':'repair','family':'*','text':'Check the device and account states separately.',
            'evidence_refs':['episode'],'supersedes_aliases':['n999' if len(seen)==1 else 'n0']} ]}
    update_memory(SimpleNamespace(generate=generate),[{'evidence_ref':'episode','facts':{}}],memory)
    assert len(memory.notes)==2 and memory.notes[1]['supersedes']==[memory.notes[0]['id']]
    assert seen[0]['existing_notes'][0]['alias']=='n0' and memory.selected(phase='repair',family='*')[0]['text']!=original['text']
    assert len(seen)==2 and 'Correction alias' in seen[1]['actual_validation_error']
    for i in range(3):memory.append({'phase':'repair','family':'*','text':'A long common device diagnostic instruction variant '+str(i),
        'evidence_refs':['episode']},split='train')
    assert len(memory.selected(phase='repair',family='*'))==2 and len(memory.notes)==5
    memory.freeze()
    with pytest.raises(SkillError):update_memory(SimpleNamespace(generate=lambda _:pytest.fail('No frozen dispatch')),[],memory)


def test_decline_preserves_failed_parent_without_claiming_an_update():
    spec,skill=graph();ledger=DraftLedger();b=bank(spec);compiler=Compiler()
    first=learn_draft(compiler,ledger,b,family='*',spec=spec,prefix=skill['steps'][:2],experience=[],round_index=0)
    result=learn_draft(SimpleNamespace(generate=lambda _:{'decline':'No new discriminating observation yet.'}),
        ledger,b,family='*',spec=spec,prefix=skill['steps'][:2],experience=[],round_index=1)
    assert result['mode']=='declined' and ledger.parent('*')['id']==first['node_id']
    assert len(ledger.nodes)==1 and len(ledger.attempts)==1 and not ledger.active


def test_frozen_drafts_cannot_dispatch_learning_and_existing_paid_queue_blocks_new_execute(tmp_path,monkeypatch):
    spec,skill=graph();ledger=DraftLedger();ledger.freeze();b=bank(spec)
    with pytest.raises(SkillError):learn_draft(SimpleNamespace(generate=lambda _:pytest.fail('No test dispatch')),
        ledger,b,family='*',spec=spec,prefix=skill['steps'][:2],experience=[],round_index=3)
    import run_v28_lineage_upgrade as runner
    (tmp_path/'RESEARCH_SESSION_2026-11-05.json').write_text('{"active_paid_run":"existing180"}')
    out=tmp_path/'run';out.mkdir();(out/'PROTOCOL.json').write_text('{}')
    monkeypatch.setattr(runner,'HERE',tmp_path);monkeypatch.setattr(runner,'study',lambda _:out)
    monkeypatch.setattr(runner,'verify',lambda _:None)
    monkeypatch.setattr(runner,'load_config',lambda:pytest.fail('No new config or dispatch'))
    with pytest.raises(RuntimeError,match='Existing paid queue'):runner.execute('blocked')
    assert not (out/'STARTED.json').exists()


def test_complete_four_arm_runner_inherits_failed_parent_and_seals_online_scores_without_http(tmp_path,monkeypatch):
    import run_v28_lineage_upgrade as runner
    import run_three_capability_trial as base
    import run_attribution
    from v28_rsi.repair import OPERATOR,PLANNER
    from v28_rsi.additive_io import durable_save
    spec,anchor=graph();out=tmp_path/'fixture';out.mkdir()
    save=lambda name,value:durable_save(out/name,value)
    save('PROTOCOL.json',{'global_calls':10000,'global_tokens':10000000,'learning_block':2,
                         'initial_knowledge_source':'offline rejected parent','scope':'OFFLINE FIXTURE ONLY'})
    save('INITIAL_STATE.json',{'experience':{'notes':[]},'skills':{'anchors':[anchor],
        'archive':[{'skill':anchor,'pairs':[{'parent_success':False,'candidate_success':False}],
                    'decision':{'new_recoveries':0,'native_successes':0,'regressions':0}}]}})
    save('COHORT.json',[{'ordinal':i,'stream_split':'train' if i<4 else 'test',
        'case_id':'engineering_'+str(i),'task_id':'fixture-world','public_signature':'fixture_'+str(i),
        'family':'*','initial_diagnostics':{'status':'blocked'}} for i in range(6)])
    class Gate:
        def __init__(self,folder):
            self.out=folder;self.stop=False;self.bank={};self.invalid_bank={}
            durable_save(folder/'GLOBAL_LEDGER.json',{'physical_calls':0,'known_tokens':0,
                'reserved_or_inflight_tokens':0,'new_unknowns':0,'recovery_prefix_cost':{}})
        def accounting(self,folder):return json.loads((folder/'CACHE.json').read_text(encoding='utf-8'))
        def generate(self,folder,request,output=4096):
            system=request['messages'][0]['content'];payload=json.loads(request['messages'][-1]['content'])
            if system.startswith('offline shared'):raw={}
            elif system.startswith(OPERATOR):raw={'procedure':'fixture fixed method','reason':'fixture'}
            elif system.startswith(PLANNER):raw={'queries':[],'changes':[]}
            elif system.startswith('Summarize at most3'):raw={'notes':[]}
            elif system.startswith('Repair the inherited draft'):
                if payload['inherited_parent']['proposal']['mode']=='imported_rejected_root':
                    raw={'parent_hash':payload['parent_hash'],'edits':[{'step_index':2,'when':None}],
                         'add_probes':[],'add_actions':[],'evidence_refs':payload['allowed_evidence_refs']}
                else:raw={'decline':'No additional witnessed defect.'}
            else:raise AssertionError(system[:120])
            durable_save(folder/'CACHE.json',{'logical_tokens':10,'unknown_reserved_tokens':0})
            return copy.deepcopy(raw)
    attachment=proof()
    def shared(row,provider,env):
        provider.generate({'messages':[{'role':'system','content':'offline shared json'},
                                       {'role':'user','content':'{}'}]})
        return {'solved_in_shared_prefix':False,'diagnosis':attachment,
            'initial':{'changes':[],'outcome':env.execute()},'initial_feedback':[],
            'native_queries':0,'native_replays':0,'native_observations':[]}
    monkeypatch.setattr(runner,'HERE',tmp_path);monkeypatch.setattr(runner,'study',lambda _:out)
    monkeypatch.setattr(runner,'verify',lambda _:None);monkeypatch.setattr(runner,'load_config',lambda:None)
    monkeypatch.setattr(runner,'install_io_safety',lambda:Gate)
    monkeypatch.setattr(runner.old,'environment',lambda _:native(spec).inner)
    monkeypatch.setattr(runner.old,'shared_prefix',shared)
    monkeypatch.setattr(base.transport.transport,'MAX_CALLS',base.transport.transport.MAX_CALLS)
    monkeypatch.setattr(base.transport.transport,'MAX_TOKENS',base.transport.transport.MAX_TOKENS)
    monkeypatch.setenv('DEEPSEEK_API_BASE','https://api.deepseek.com')
    monkeypatch.setenv('PYTHONHASHSEED','0')
    monkeypatch.setattr(run_attribution.HTTPDiagnosisProvider,'generate',lambda *a:pytest.fail('No real HTTP allowed'))
    runner.execute('fixture')
    rows=json.loads((out/'PREDICTIONS.json').read_text(encoding='utf-8'))
    result=json.loads((out/'RESULTS.json').read_text(encoding='utf-8'))
    frozen=json.loads((out/'FROZEN_STATE.json').read_text(encoding='utf-8'))
    assert len(frozen['evolving_skills']['active'])==1 and frozen['validation_bank']['frozen']
    assert result['paired_frozen']=={'gains':[4,5],'losses':[]}
    assert len(result['frozen_successor_executions'])==2 and result['ledger']['physical_calls']==0
    for row in rows:
        for arm in runner.ARMS:
            assert row[arm]['cost']['calls']<=49 and row[arm]['cost']['queries']<=32
        if row['split']=='train':
            assert row['evolving_skills']['success']==(row['ordinal']>=2)
            assert row['evolving_skills']['development_search_success']
            original=json.loads((out/'cases'/str(row['ordinal'])/'evolving_skills/ONLINE_PREDICTION.json').read_text(encoding='utf-8'))
            assert original['success']==(row['ordinal']>=2)
        else:
            assert row['fixed_skills']['experience_hash']==row['evolving_skills']['experience_hash']


def test_pilot_waiter_never_dispatches_if_predecessor_needs_review(tmp_path,monkeypatch):
    import after_180_lineage_pilot as waiter
    out=tmp_path/'pilot';out.mkdir()
    (out/'PROTOCOL.json').write_text('{"n":12,"learning_block":3}')
    (tmp_path/'V28_ADDITIVE_BUDGET_CONTINUATION.json').write_text('{"stage":"requires_failure_review"}')
    monkeypatch.setattr(waiter,'HERE',tmp_path);monkeypatch.setattr(waiter,'study',lambda _:out)
    monkeypatch.setattr(waiter.lineage,'verify',lambda _:None)
    monkeypatch.setattr(waiter.lineage,'execute',lambda _:pytest.fail('No dispatch before complete180'))
    waiter.execute('fixture')
    state=json.loads((out/'AFTER_180_STATUS.json').read_text(encoding='utf-8'))
    assert state['stage']=='predecessor_needs_review' and state['new_api_calls']==0
