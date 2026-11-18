"""Register a recurrence comparison against the recorded owner of a physical operation."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"who_cross_format_20261118"))
import reviewer as cross
import fallback_trial as parent
from selective_worktree_rules import operation_competition as policy, operation_judge as judge

b = cross.b


def decision(case, public, seed, current, routes, arm):
    proposed, evidence = policy.choose(public, seed, current, routes, arm)
    unchanged = dict(decision=current, citation=None, comparisons=evidence)
    if not proposed:
        return dict(**unchanged,status="unresolved" if evidence else "outside_episode")
    cards = b.registry(public)
    target = dict(agent=cards[proposed.step]["recorded_speaker"],step=proposed.step)
    assert target["agent"] == b.norm_name(proposed.actor)
    if target == current:
        return dict(**unchanged,status="retain_supported")
    reason = ("The original source identifies this request within the compared actions and observed results.")
    bound, history, _, _ = b.entry.native.bootstrap(case,public,seed or {**target,"reason":reason})
    mark = proposed.argument_ref
    start = mark["start"]
    action = dict(start=start,end=min(mark["end"],start+220),kind="recorded_operation_argument")
    value, status, citation = b.nom.commit(bound,history,target,action,reason)
    assert status == "committed" and value == target
    return dict(decision=value,citation=citation,comparisons=evidence,status="change")


def planning(public, candidate, routes, charges, provider):
    if not b.policy.bound(candidate,b.registry(public)):
        return None
    path = judge.select_path(routes,candidate)
    if not path:
        return None
    packet = judge.packet(public,candidate,path)
    plans = {}
    for head in judge.PROMPTS:
        req = judge.request(packet,head)
        b.entry.native.reject_gold(req)
        body, reserve = provider.prepare(req)
        plans[head] = dict(request=b.entry.native.digest(body), reserve=reserve, fits=b.nom.fits(charges,reserve))
    return dict(packet_sha256=b.entry.native.digest(packet), pair=[o.step for o in path.ops[:2]],
                source_records=len(packet["records"]),plans=plans)


def run_case(row, public, seed, fee, folder, gate, source, arm="full"):
    b.entry.native.reject_gold(public)
    b.entry.native.reject_gold(seed)
    result, extra, _ = cross.retained.run_case(row,public,seed,fee,folder,gate,source)
    _, paths = policy.paths(public)
    return decision(row["case"],public,seed,result["decision"],paths,arm), gate.charges+extra
