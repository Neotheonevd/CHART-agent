"""Run the frozen 76/184 parent and compare source-bound explanations of an observed deviation."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
prior_file=HERE.parent/"who_owned_transfer_20261118/deploy.py"
spec=importlib.util.spec_from_file_location("observed_requirements_parent",prior_file)
parent=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=parent
spec.loader.exec_module(parent)
from selective_worktree_rules import browser_responsibility as nav, material_provenance as material

x=parent.x
p,B,native=x.p,x.B,x.native
ARMS=("full","without_browser","without_material","without_browser_competition","without_browser_feedback",
      "without_persistence","without_origin_confirmation","without_model_diagnosis","direct_browser_only","control")
CONFIG={
    "full":("full","full"),
    "without_browser":("control","full"),
    "without_material":("full","control"),
    "without_browser_competition":("no_local_comparison","full"),
    "without_browser_feedback":("no_feedback","full"),
    "without_persistence":("no_repair_check","without_outcome_check"),
    "without_origin_confirmation":("full","without_source_check"),
    "without_model_diagnosis":("full","without_diagnostic"),
    "direct_browser_only":("direct_only","full"),
    "control":("control","control"),
}
POLICY=native.digest({f.name:B.sha(f) for f in (Path(__file__),Path(nav.__file__),Path(material.__file__))})


def evidence(public,seed):
    native.reject_gold(public)
    native.reject_gold(seed)
    return dict(browser=nav.trace(public,seed),material=material.trace(public,seed))


def register(case,public,seed,candidate):
    step,actor=candidate["step"],candidate["agent"]
    bound,history,_,cards=native.bootstrap(case,public,seed)
    assert actor==cards[step]["recorded_speaker"]
    l,r=candidate["action"]["start"],candidate["action"]["end"]
    source=history[step]["content"]
    assert 0<=l<r<=len(source) and r-l<=220
    excerpt=source[l:r]
    kind=candidate.get("kind","constructed_data_to_stdout")
    solver=native.flow.StateFlowCase(None,bound,history,True)
    solver.policy_hash=POLICY
    solver.status="switch_requested"
    solver.sources={"action":{"step":step,"speaker":actor,"text":excerpt}}
    reason=f"The observed {kind} at step {step} is registered to {actor} with supporting original source characters."
    solver.paths={"alternative":{"chain":["action"],"reason":reason},"reason":reason}
    revised=solver.commit()
    if solver.status!="committed":
        return None,solver.status,None
    assert (revised["agent"],revised["step"],revised["selected_event"]["quote"])==(actor,step,excerpt)
    return dict(agent=actor,step=step),"committed",dict(step=step,start=l,end=r,sha256=nav.tr.digest(excerpt),mechanism=kind)


def decide(case,public,seed,base,proof,arms):
    results={}
    registered={}
    for arm in arms:
        browser,program=CONFIG[arm]
        current=base["decision"]
        a=nav.choose(proof["browser"],current,seed,browser)
        b=material.choose(proof["material"],current,program)
        offers=[c for c in (a,b) if c]
        coords={(c["agent"],c["step"]) for c in offers}
        chosen=offers[0] if len(coords)==1 else None
        value,status,ref=current,("conflicting_evidence" if len(coords)>1 else "parent"),None
        if chosen and (chosen["agent"],chosen["step"])!=(current["agent"],current["step"]):
            key=native.digest(chosen)
            if key not in registered:
                registered[key]=register(case,public,seed,chosen)
            target,status,ref=registered[key]
            value=target or current
        results[arm]=dict(decision=value,status=status,citation=ref,
                          nomination=None if chosen is None else dict(agent=chosen["agent"],step=chosen["step"],
                              mechanism=chosen.get("kind","constructed_data_to_stdout")))
    return results


def run_case(case,public,seed,folder,transport,arm="full"):
    if arm not in CONFIG:
        raise ValueError("Unknown observed-requirements policy")
    base=parent.run_case(case,public,seed,folder,transport)
    return decide(case,public,seed,base,evidence(public,seed),[arm])[arm]
