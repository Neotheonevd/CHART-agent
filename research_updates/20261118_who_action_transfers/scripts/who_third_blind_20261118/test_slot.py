from pathlib import Path
import importlib.util
from types import SimpleNamespace
import unittest

spec=importlib.util.spec_from_file_location("who_blind_slot_integration",Path(__file__).with_name("replace_slot.py"))
method=importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)


class BranchRegistration(unittest.TestCase):
    def test_native_checkpoint_retains_its_request_during_intervention(self):
        row={"incumbent":{"agent":"A","step":0}, "case":"case", "request":{"public":"bound"}}
        public_row={"case":"case","filename":"12.json","group":"Algorithm-Generated"}
        history=[{"name":"A","content":"A source action appears here."}]
        solver=method.ReplaceableCase(SimpleNamespace(session=SimpleNamespace(case="case")),
            row,history,None,"compact","routed",True,context={"case":(public_row,{"history":history})},
            settings=("after","indexed","blind_alone"),observations={})
        self.assertIs(solver.row,row)
        self.assertIs(solver.case_row,public_row)
        self.assertEqual(solver.commit(),row["incumbent"])


if __name__=="__main__":
    unittest.main()
