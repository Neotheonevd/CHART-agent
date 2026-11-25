import copy
import pytest
from run_skill_stream import admission,retrieve,aggregate,closed,compact_schema,ARMS
from test_executable_repair_skills import SPEC,library


def pair(parent,child,complete=True):return {'parent_success':parent,'candidate_success':child,'execution_complete':complete}


def test_failed_to_failed_cannot_enter_active_memory():
    assert not admission([pair(False,False)]*8,1)['accepted']


def test_proven_capture_is_distinct_from_accuracy_gain():
    capture=admission([pair(True,True),pair(True,True)],1)
    assert capture['accepted'] and capture['kind']=='successful_compilation' and capture['repair_gains']==0
    gain=admission([pair(False,True),pair(True,True)],1)
    assert gain['accepted'] and gain['kind']=='repair_gain' and gain['repair_gains']==1


@pytest.mark.parametrize('pairs',[[pair(False,True)],[pair(False,True),pair(True,False)],
    [pair(False,True),pair(False,True,False)]])
def test_single_case_regression_or_broken_execution_blocks_admission(pairs):
    assert not admission(pairs,1)['accepted']


def test_retrieval_is_goal_matched_and_does_not_modify_archive():
    old=library()['skills'][0];new=copy.deepcopy(old);new.update(name='mms_skill',goal_terms=['mms'])
    book={'skills':[old,new]};before=copy.deepcopy(book)
    assert retrieve(book,{'reason_for_call':'send MMS'})['skills']==[new]
    assert book==before


def test_closed_candidate_cannot_hide_additional_model_calls():
    value=library();value['skills'][0]['steps']=[{'op':'plan','instruction':'make a plan'}]
    with pytest.raises(ValueError):closed(value,SPEC,['real-training-ref'])


def test_schema_compaction_preserves_constraints_and_defaults():
    schema={'title':'UI label','properties':{'mode':{'enum':['a','b'],'default':'a','title':'Mode'}},'required':['mode']}
    compact=compact_schema(schema)
    assert compact['properties']['mode']=={'enum':['a','b'],'default':'a'} and compact['required']==['mode']


def test_initially_satisfied_is_separate_from_repaired_and_failures_stay_denominator():
    row={'split':'test','family':'mms'}
    for arm in ARMS:row[arm]={'success':True,'initial_satisfied':True,'calls':0,'tokens':0}
    failed={'split':'test','family':'mms',**{a:{'success':False} for a in ARMS}}
    result=aggregate([row,failed])['test']['evolving_skills']
    assert result['n']==2 and result['success']==1 and result['initial_satisfied']==1
    assert result['recovered_initial_failures']==0


def test_concurrent_identical_requests_share_one_complete_result(monkeypatch,tmp_path):
    import threading,time
    from concurrent.futures import ThreadPoolExecutor
    import run_skill_stream as stream
    gate=object.__new__(stream.StreamGate)
    gate.registry_lock=threading.Lock();gate.body_locks={};gate.bank={};dispatched=[]
    def parent(self,folder,request,output):
        if 'result' in self.bank:return self.bank['result']
        dispatched.append(folder);time.sleep(0.03);self.bank['result']={'observed':'complete'}
        return self.bank['result']
    monkeypatch.setattr(stream.previous.PersistentGate,'generate',parent)
    request=stream.previous.request('JSON fixture',{'same':'body'})
    with ThreadPoolExecutor(2) as pool:
        values=list(pool.map(lambda i:gate.generate(tmp_path/str(i),request),range(2)))
    assert values==[{'observed':'complete'}]*2 and len(dispatched)==1


def test_partial_final_block_cannot_mix_learning_and_frozen_tasks():
    from run_skill_stream import stream_blocks
    rows=[{'ordinal':i,'stream_split':'train' if i<90 else 'test'} for i in range(180)]
    blocks=list(stream_blocks(rows))
    assert len(blocks)==24 and len(blocks[11])==2 and blocks[12][0]['ordinal']==90
    assert all(len({r['stream_split'] for r in b})==1 for b in blocks)


def test_learned_rules_compile_to_real_bound_execution_without_model_calls():
    from run_skill_stream import compile_rules
    from test_executable_repair_skills import World,NoModel
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.executable_repair_skills import SkillRuntime
    prefix=library()['skills'][0]['steps'][:2]
    action=library()['skills'][0]['steps'][2]
    raw={'skills':[{'name':'compiled_fixture','goal_terms':['fixture'],'evidence_refs':['real-training-ref'],
        'rules':[{k:v for k,v in action.items() if k!='op'}]}]}
    compiled=compile_rules(raw,SPEC,['real-training-ref'],prefix)
    world=World();e=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=0,max_queries=8,max_replays=4)
    report=SkillRuntime(e).run(compiled['skills'][0])
    assert report['status']=='complete' and e.incumbent['outcome']['success'] and e.calls==0
    assert compiled['skills'][0]['steps'][:2]==prefix


def test_rule_format_cannot_smuggle_a_model_operation():
    from run_skill_stream import compile_rules
    raw={'skills':[{'name':'bad','goal_terms':[],'evidence_refs':['real-training-ref'],
        'rules':[{'op':'plan','actor':'assistant','tool':'fixture_fix','args':{}}]}]}
    with pytest.raises(ValueError):compile_rules(raw,SPEC,['real-training-ref'],[])
