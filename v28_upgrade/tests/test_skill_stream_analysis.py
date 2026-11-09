import json
import os
import threading
from analyze_skill_stream import shared_read,before_learning_success,discordances


def test_live_monitor_never_opens_writer_owned_journals(tmp_path,monkeypatch):
    import analyze_skill_stream as module
    def put(rel,value):
        p=tmp_path/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value),encoding='utf-8')
    put('COHORT.json',[{'ordinal':0,'stream_split':'train','family':'mms'}])
    put('BLOCKS/0/CHECKPOINT.json',{'completed':1,'updates':[]})
    put('PROTOCOL.json',{'scope':'fixture'})
    for a in module.ARMS:put('tasks/0/'+a+'/RESULT.json',{'success':False,'initial_satisfied':False,'records':[]})
    original=module.shared_read
    def checked(path):
        assert path.name not in {'STATUS.json','GLOBAL_LEDGER.json','PREDICTIONS_PARTIAL.json'}
        return original(path)
    monkeypatch.setattr(module,'shared_read',checked)
    monkeypatch.setattr(module,'study',lambda _:tmp_path)
    monkeypatch.setattr(module,'HERE',tmp_path)
    module.analyze('fixture')
    assert json.loads((tmp_path/'STREAM_ANALYSIS.json').read_text(encoding='utf-8'))['scored_completed_blocks_tasks']==1


def test_same_block_training_success_is_not_inherited_task_success():
    result={'initial_satisfied':False,'retrieved_skill_hashes':['old'], 'records':[
        {'stage':'skill_execution','skill_hash':'old'},
        {'stage':'actual_evaluation','receipt':{'outcome':{'success':False}}},
        {'stage':'skill_execution','skill_hash':'new_candidate'},
        {'stage':'actual_evaluation','receipt':{'outcome':{'success':True}}}]}
    assert not before_learning_success(result)
    result['records'][1]['receipt']['outcome']['success']=True
    assert before_learning_success(result)


def test_no_interim_significance_claim():
    rows=[{'fixed':{'success':False},'evolving':{'success':True}}]*5
    interim=discordances(rows,'fixed','evolving')
    assert interim['right_wins']==5 and interim['paired_exact_p'] is None
    assert discordances(rows,'fixed','evolving',True)['paired_exact_p']==0.0625
