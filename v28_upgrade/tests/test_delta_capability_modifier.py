"""Regress the real unchanged-source failure using bounded localized edits."""
import copy
import pytest

from v28_rsi.capability_agent import CapabilityBundle
from v28_rsi.delta_capability_modifier import delta_capability_modifier
from v28_rsi.program_runtime import ImprovementProgram


class API:
    public_methods={'ask','budget'}
    def __init__(self,response):self.response=response
    def ask(self,system,payload):return copy.deepcopy(self.response)
    def budget(self):return {'model_calls':3,'replays':0,'diagnostic_queries':0}


def run(edits,*,role='reader',function='improve'):
    b=CapabilityBundle.seed()
    ctx={'methods':{r:getattr(b,r) for r in ('reader','relations','judger','repairer')},
         'modifier_source':delta_capability_modifier(),'observed_process':[]}
    return ImprovementProgram(delta_capability_modifier()).run(function,ctx,API({'role':role,'edits':edits}),steps=60000)


def test_unique_real_method_edit_is_executable_and_keeps_unrelated_function():
    result=run([{'old':'Select up to two','new':'Select up to one'}])
    old=CapabilityBundle.seed()
    child=old.edit_role('reader',result['source'])
    assert child.reader!=old.reader and child.modifier==old.modifier


@pytest.mark.parametrize('edits',[
    [],[{'old':'return','new':'yield'}],[{'old':'Select up to two','new':'Select up to two'}],
    [{'old':'not present','new':'changed'}]])
def test_unchanged_or_ambiguous_edits_decline_without_fabricating_source(edits):
    assert run(edits)['source'] is None


def test_successor_can_edit_its_actual_future_learning_procedure():
    raw=run([{'old':'At most3 edits. Return edits:[]','new':'At most2 edits. Return edits:[]'}],function='revise')
    assert raw['source'] is not None
    parent=ImprovementProgram(delta_capability_modifier())
    child=ImprovementProgram(raw['source'])
    assert child.function_hash('improve')!=parent.function_hash('improve')
