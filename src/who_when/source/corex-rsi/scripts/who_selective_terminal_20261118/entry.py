"""Run one CoREx decision using a public trajectory, its seed and a three-slot review transport."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("selective_compact_source",HERE.parent/"who_outcome_review_20261118/study.py")
B=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=B
spec.loader.exec_module(B)
strategy_spec=importlib.util.spec_from_file_location("selective_worktree_rules",B.WORKTREE/"draft_rsi/__init__.py",
                                                     submodule_search_locations=[str(B.WORKTREE/"draft_rsi")])
rules=importlib.util.module_from_spec(strategy_spec)
sys.modules[strategy_spec.name]=rules
strategy_spec.loader.exec_module(rules)
from selective_worktree_rules.graph_strategy import context
native=B.native


class TerminalReview(native.DirectCase):
    def review(self,folder,packet,receipt):
        evidence=B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.selected_head=B.rule.review_head("terminal_routed",evidence)
        if self.selected_head=="direct":
            return super().review(folder,packet,receipt)
        return native.flow.StateFlowCase.review(self,folder,packet,receipt)


def run_case(case, public, seed, folder, transport):
    """Transport exposes generate(folder,request,output=2048) and enforces the configured call/token budget."""
    native.reject_gold(public)
    native.reject_gold(seed)
    history=public["history"]
    if (not isinstance(seed,dict) or type(seed.get("step")) is not int or not 0<=seed["step"]<len(history)
            or not isinstance(seed.get("agent"),str) or not seed["agent"].strip() or not isinstance(seed.get("reason"),str)):
        return dict(decision=None,route="invalid_seed",status="frozen_invalid_seed",head=None)
    if context(history,seed)=="repeated_state":
        return dict(decision={k:seed[k] for k in ("agent","step")},route="retain_seed",status="retained",head=None)
    bound,original,packet,cards=native.bootstrap(case,public,seed)
    solver=TerminalReview(transport,bound,original,True)
    solver.selected_head=None
    try:
        solver.solve(Path(folder),native.FixedTrial(),packet,cards)
        result=solver.commit()
        decision={k:result[k] for k in ("agent","step")} if result else None
        status=solver.status
    except B.InvalidWire:
        decision,status=None,"completed_invalid"
    return dict(decision=decision,status=status,route="compact",head=solver.selected_head)
