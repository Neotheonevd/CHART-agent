import copy
import pytest
from test_executable_repair_skills import SPEC,World,NoModel,library,tool
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.executable_repair_skills import SkillRuntime,SkillError
from v28_rsi.skill_delta import compile_evidence_rules,apply_predicate_delta,strict_utility_admission


def test_predicate_repair_preserves_old_method_and_all_actions():
    parent=library()['skills'][0];parent['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]}
    before=copy.deepcopy(parent)
    delta={'parent_hash':digest(parent),'edits':[{'step_index':2,'when':{'eq':[{'ref':'line.roaming_enabled'},False]}}],
        'evidence_refs':['real-training-ref']}
    child=apply_predicate_delta(parent,delta,SPEC,['real-training-ref'])
    assert parent==before and child['steps'][2]['args']==parent['steps'][2]['args']
    outcomes=[]
    for skill in (parent,child):
        e=ProgramAgent(NoModel(),phase='repair',env=World(),max_calls=0,max_queries=8,max_replays=4)
        SkillRuntime(e).run(skill);outcomes.append(e.incumbent['outcome']['success'])
    assert outcomes==[False,True]


def test_predicate_delta_cannot_hide_parameter_rewrite_or_wrong_parent():
    parent=library()['skills'][0]
    with pytest.raises(SkillError):apply_predicate_delta(parent,{'parent_hash':digest(parent),'edits':[{'step_index':2,'args':{}}],'evidence_refs':['real-training-ref']},SPEC,['real-training-ref'])
    with pytest.raises(SkillError):apply_predicate_delta(parent,{'parent_hash':'wrong','edits':[],'evidence_refs':['real-training-ref']},SPEC,['real-training-ref'])


def test_guarded_options_can_exceed_ten_but_native_execution_cannot():
    spec=copy.deepcopy(SPEC);spec['tools']=[tool('set_option',['value'])]
    spec['tools'][0]['parameters']['properties']['value']['enum']=['v'+str(i) for i in range(11)]
    raw={'skills':[{'name':'guard_options','goal_terms':['fixture'],'evidence_refs':['real-training-ref'],
        'rules':[{'actor':'assistant','tool':'set_option','args':{'value':'v'+str(i)}} for i in range(11)]}]}
    skill=compile_evidence_rules(raw,spec,['real-training-ref'],[])['skills'][0]
    world=World();world.replay_specification=lambda:dict(spec,max_changes=10)
    e=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=0,max_queries=8,max_replays=4)
    result=SkillRuntime(e).run(skill)
    assert result['status']=='failed' and 'plan ceiling' in result['error'] and e.replays==0


def test_success_repetition_stays_archive_only_until_a_failure_is_fixed():
    same=[{'parent_success':True,'candidate_success':True,'execution_complete':True}]*2
    assert strict_utility_admission(same)['archive_only'] and not strict_utility_admission(same)['active']
    better=copy.deepcopy(same);better[0]['parent_success']=False
    assert strict_utility_admission(better)['active']


def test_learned_readonly_probe_controls_repair_using_actual_return():
    spec=copy.deepcopy(SPEC);spec['read_only_tools'].append(tool('fixture_status',[]))
    action={k:v for k,v in library()['skills'][0]['steps'][2].items() if k!='op'}
    action['when']={'contains':[{'ref':'observed_status.text'},'ready']}
    raw={'skills':[{'name':'probe_then_fix','goal_terms':['fixture'],'evidence_refs':['real-training-ref'],
        'probes':[{'actor':'assistant','tool':'fixture_status','args':{},'as':'observed_status'}],'rules':[action]}]}
    compiled=compile_evidence_rules(raw,spec,['real-training-ref'],library()['skills'][0]['steps'][:2])
    world=World();world.replay_specification=lambda:spec;original=world.diagnose
    world.diagnose=lambda name,args,requestor: {'text':'ready'} if name=='fixture_status' else original(name,args,requestor)
    e=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=0,max_queries=8,max_replays=4)
    report=SkillRuntime(e).run(compiled['skills'][0])
    assert report['status']=='complete' and e.incumbent['outcome']['success'] and e.calls==0
    assert any(r.get('query',{}).get('name')=='fixture_status' for r in e.records)
