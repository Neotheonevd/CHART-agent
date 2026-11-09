import copy
from types import SimpleNamespace
import pytest

from v28_rsi.executable_repair_skills import (
    SkillRuntime,SkillError,validate_library,parse_tool_text,public_inputs,condition)
from v28_rsi.program_agent import ProgramAgent


def tool(name,fields,actor='assistant'):
    return {'name':name,'requestor':actor,'parameters':{'type':'object',
        'properties':{f:{'type':'string'} for f in fields},'required':fields}}


SPEC={'max_changes':10,'tools':[tool('fixture_fix',['customer_id','line_id'])],
      'read_only_tools':[tool('discover_customer',['phone_number']),tool('lookup_line',['id'])]}


def library():
    return {'skills':[{'name':'bound_identity_repair','goal_terms':['fixture'], 'evidence_refs':['real-training-ref'],
        'steps':[
        {'op':'query','actor':'assistant','tool':'discover_customer','args':{'phone_number':{'ref':'input.phone'}},'as':'customer'},
        {'op':'resolve','items':{'ref':'customer.line_ids'},'actor':'assistant','tool':'lookup_line','argument':'id',
         'match_field':'phone_number','match_ref':{'ref':'input.phone'},'normalize':'digits','as':'line'},
        {'op':'emit','actor':'assistant','tool':'fixture_fix','args':{'customer_id':{'ref':'customer.customer_id'},'line_id':{'ref':'line.line_id'}}},
        {'op':'evaluate'}]}]}


class World:
    public_instructions={'reason_for_call':'Fix the fixture','known_info':'Phone 555-123-9999',
                         'task_instructions':'You are willing to refuel 2.0 GB of data if necessary.'}
    def __init__(self):self.queries=[];self.plans=[]
    def replay_specification(self):return SPEC
    def execute(self,changes=()):
        self.plans.append(changes)
        ok=bool(changes and changes[0]['arguments']=={'customer_id':'ACTUAL-C','line_id':'right-line'})
        return {'success':ok,'absolute_error':int(not ok),'errors':[],
            'public_diagnostics':{'status':'ready' if ok else 'blocked'},'interventions_executed':list(changes),'tool_results':[]}
    def diagnose(self,name,args,requestor):
        self.queries.append((name,args))
        if name=='discover_customer':
            assert args['phone_number']=='555-123-9999'
            return {'text':"customer_id='ACTUAL-C' line_ids=['wrong-line', 'right-line']"}
        return {'text':"line_id='"+args['id']+"' phone_number='"+('000-000-0000' if args['id']=='wrong-line' else '555-123-9999')+"' roaming_enabled=False"}


class NoModel:
    config=SimpleNamespace(max_total_tokens=100000)
    blocked_unknown=False
    def generate(self,*_):raise AssertionError('Executable skill requires no model call here')


def test_pydantic_and_python_repr_parse_without_evaluating_code():
    value=parse_tool_text("line_id='actual' roaming_enabled=False data_used_gb=8.7 cycle=datetime.date(2025, 2, 28) status=<LineStatus.ACTIVE: 'Active'>")
    assert value['line_id']=='actual' and value['roaming_enabled'] is False and value['data_used_gb']==8.7
    assert value['status']=='Active' and 'cycle' not in value
    assert 'line_ids' in parse_tool_text("customer_id='x' line_ids=['a','b']")


def test_skill_really_discovers_matches_binds_and_repairs_with_zero_model_calls():
    l=validate_library(library(),SPEC,['real-training-ref'])
    world=World();engine=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=4,max_queries=6,max_replays=4)
    result=SkillRuntime(engine).run(l['skills'][0])
    assert result['status']=='complete' and engine.incumbent['outcome']['success']
    assert engine.calls==0 and engine.replays==1 and engine.diagnostic_queries==3
    assert world.plans[-1][0]['arguments']['line_id']=='right-line'


@pytest.mark.parametrize('mutation', ['literal_id','forward_ref','unsafe_op','bad_predicate'])
def test_invalid_or_case_specific_graph_is_rejected(mutation):
    value=library();steps=value['skills'][0]['steps']
    if mutation=='literal_id':steps[2]['args']['customer_id']='C1001'
    if mutation=='forward_ref':steps[0]['args']['phone_number']={'ref':'line.phone_number'}
    if mutation=='unsafe_op':steps[0]['op']='exec'
    if mutation=='bad_predicate':steps[0]['when']={'eval':'arbitrary'}
    with pytest.raises(SkillError):validate_library(value,SPEC,['real-training-ref'])


def test_unknown_condition_is_not_turned_into_permission_by_negation():
    assert condition({'not':{'eq':[{'ref':'missing.field'},False]}},{}) is None
    assert public_inputs({'task_instructions':'You are not willing to refuel 2.0 GB.'})['allowed_gb'] is None


def test_external_budget_still_bounds_skill_queries():
    engine=ProgramAgent(NoModel(),phase='repair',env=World(),max_calls=2,max_queries=1,max_replays=1)
    result=SkillRuntime(engine).run(library()['skills'][0])
    assert result['status']=='failed' and engine.diagnostic_queries==1 and engine.replays==0


def test_public_nested_enums_and_parameterless_calls_compile():
    spec=copy.deepcopy(SPEC)
    spec['tools']=[tool('mode',['value']),tool('reboot',[])]
    spec['tools'][0]['parameters'].update({'$defs':{'Modes':{'enum':['preferred']}}})
    spec['tools'][0]['parameters']['properties']['value']={'anyOf':[{'$ref':'#/$defs/Modes'},{'type':'string'}]}
    value=library();value['skills'][0]['steps']=[
        {'op':'emit','actor':'assistant','tool':'mode','args':{'value':'preferred'}},
        {'op':'emit','actor':'assistant','tool':'reboot'}, {'op':'evaluate'}]
    assert validate_library(value,spec,['real-training-ref'])==value
    value['skills'][0]['steps'][0]['args']['value']='C9999'
    with pytest.raises(SkillError):validate_library(value,spec,['real-training-ref'])


def test_fact_interning_preserves_every_distinct_observation():
    from v28_rsi.skill_training_data import intern_text
    repeated={'tool_return':'actual observed text '*100,'nested':{'state':'observed '*50}}
    original=[repeated,copy.deepcopy(repeated),{'unique':'not repeated','records':[repeated]}]
    packed=intern_text(original)
    def unpack(v):
        if isinstance(v,dict):
            if set(v)=={'witness_ref'}:return unpack(packed['witnesses'][v['witness_ref']])
            return {k:unpack(x) for k,x in v.items()}
        if isinstance(v,list):return [unpack(x) for x in v]
        return v
    assert unpack(packed['facts'])==original


def test_fallback_spending_uses_explicit_public_consent():
    from run_executable_skill_trial import check_consent
    plan=[{'name':'refuel_data','arguments':{'gb_amount':2}}]
    check_consent(plan,World.public_instructions)
    with pytest.raises(SkillError):check_consent(plan,{'task_instructions':'You are not willing to refuel 2 GB.'})


def test_symbolic_app_option_still_requires_current_execution_grounding():
    spec=copy.deepcopy(SPEC)
    spec['read_only_tools'].append(tool('check_app_permissions',['app_name']))
    value=library()
    value['skills'][0]['steps'].insert(0,{'op':'query','actor':'assistant','tool':'check_app_permissions',
        'args':{'app_name':'messaging'},'as':'permissions'})
    validate_library(value,spec,['real-training-ref'])
    world=World();world.replay_specification=lambda:spec
    engine=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=2,max_queries=8,max_replays=4)
    result=SkillRuntime(engine).run(value['skills'][0])
    assert result['status']=='failed' and not world.queries
    assert any(r.get('stage')=='query_argument_rejection' for r in engine.records)


def test_label_canonicalization_does_not_claim_a_new_method():
    from v28_rsi.executable_repair_skills import merge_skill_delta
    parent=library();same=copy.deepcopy(parent['skills'][0]);same['name']='same_behavior_new_label'
    combined,added=merge_skill_delta(parent,[same])
    assert not added and combined==parent
    new=copy.deepcopy(same);new['name']='an_excessively_long_but_otherwise_valid_label_'*3
    new['goal_terms']=['another fixture']
    combined,added=merge_skill_delta(parent,[new])
    assert len(added[0]['name'])<=48 and added[0]['steps']==new['steps']
    assert combined['skills'][1:]==parent['skills']


def test_successful_task_can_validate_a_new_skill_without_losing_old_success(tmp_path):
    from run_executable_skill_trial import run_library
    world=World();engine=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=0,max_queries=8,max_replays=4)
    first=SkillRuntime(engine).run(library()['skills'][0]);assert first['status']=='complete'
    before=len([r for r in engine.records if r.get('stage')=='skill_execution'])
    run_library(engine,library(),{'experience_refs':[]},tmp_path,force=True)
    assert len([r for r in engine.records if r.get('stage')=='skill_execution'])==before+1
    assert engine.incumbent['outcome']['success']
