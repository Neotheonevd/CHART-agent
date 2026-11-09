"""Engineering fixtures only. These are NOT measured RSI benchmark gains."""
import unittest
from test_v28_attachment import ScriptedProvider,fixture
from v28_rsi.recursive import META_CONTRACT,RecursiveV28Session,edited_fields,RecursiveProgram


class RecursiveFixtureProvider(ScriptedProvider):
    def __init__(self,cards):super().__init__(cards);self.meta_prompts=[]

    def generate(self,request):
        system=request['messages'][0]['content']
        if system.startswith(META_CONTRACT):
            self.requests.append(request);self.meta_prompts.append(system)
            return {'instruction':'Use an improved generator that tests an original-source separating premise.',
                'self_revision_instruction':'DYNAMIC_REVISION_'+str(len(self.meta_prompts))+' Inspect failed source tests before constructing future self-edits.',
                'reason':'Engineering fixture changes the actual next meta procedure.'}
        return super().generate(request)


class RecursiveTests(unittest.TestCase):
    def test_adopted_meta_procedure_is_executed_in_later_self_revision(self):
        state,cards=fixture();provider=RecursiveFixtureProvider(cards)
        session=RecursiveV28Session(state,provider,mode='rsi',max_calls=40,max_rounds=8)
        result=session.run()
        self.assertGreaterEqual(result['u_version'],1)
        self.assertGreaterEqual(len(provider.meta_prompts),2)
        self.assertNotIn('DYNAMIC_REVISION_1',provider.meta_prompts[0])
        self.assertIn('DYNAMIC_REVISION_1',provider.meta_prompts[1])
        self.assertTrue(result['adopted_meta_used_for_later_self_edit'])
        self.assertFalse(result['recursive_effectiveness_demonstrated'])
        self.assertEqual(state.legacy_request(),session.state.legacy_request())

    def test_task_only_update_cannot_be_reported_as_recursive_meta_edit(self):
        program=RecursiveProgram()
        with self.assertRaises(ValueError):edited_fields({'instruction':'Change task proposal procedure',
            'self_revision_instruction':program.self_revision_instruction},program)


if __name__=='__main__':unittest.main()
