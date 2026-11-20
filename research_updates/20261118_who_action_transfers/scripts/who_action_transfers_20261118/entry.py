"""One-case extension of the frozen selective review, using public runtime records."""
import importlib.util
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
parent_file = HERE.parent / "who_selective_terminal_20261118/entry.py"
spec = importlib.util.spec_from_file_location("transfer_parent_entry", parent_file)
parent = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parent
spec.loader.exec_module(parent)
from selective_worktree_rules import action_transfers as rule

B, native = parent.B, parent.native
ARMS = ("full", "local_only", "state_only", "control")
POLICY = native.digest(dict(rule=B.sha(Path(rule.__file__)), entry=B.sha(Path(__file__))))


def commit(case, public, seed, witness):
    target = witness["step"]
    bound, history, _, cards = native.bootstrap(case, public, seed)
    if cards[target]["recorded_speaker"] != seed["agent"]:
        raise ValueError("Transfer did not resolve to the named actor")
    left, right = witness["action"]["start"], witness["action"]["end"]
    event = history[target]["content"]
    if not 0 <= left < right <= len(event) or right-left > 220:
        raise ValueError("Source span outside the registered event")
    quote = event[left:right]
    chain = witness["chain"]
    reason = (f"The nominated action is registered at step {target} of the observed {chain['kind']} "
              f"from step {chain['source']} to {chain['delivery']}. The recorded speaker is {seed['agent']}.")
    solver = native.flow.StateFlowCase(None, bound, history, True)
    solver.policy_hash = POLICY
    solver.status = "switch_requested"
    solver.sources = {"transfer": {"step": target, "speaker": seed["agent"], "text": quote}}
    solver.paths = {"alternative": {"chain": ["transfer"], "reason": reason}, "reason": reason}
    revised = solver.commit()
    if solver.status != "committed":
        return None, solver.status, None
    assert revised["selected_event"]["quote"] == quote and revised["step"] == target and revised["agent"] == seed["agent"]
    return dict(step=target, agent=seed["agent"]), "committed", dict(step=target, start=left, end=right, sha256=rule.digest(quote))


def apply(case, public, seed, baseline, chain_list, arms):
    current = baseline["decision"]
    eligible = bool(seed and current and current == {k: seed[k] for k in ("agent", "step")})
    proof = rule.evidence(public["history"], public["question"], seed, chain_list) if eligible else None
    decisions = {}
    cached = {}
    for arm in arms:
        witness = rule.select(proof, arm) if eligible else None
        value, status, cite = current, "parent", None
        if witness and witness["step"] != current["step"]:
            key = native.digest(witness)
            if key not in cached:
                cached[key] = commit(case, public, seed, witness)
            proposed, status, cite = cached[key]
            value = proposed or current
        decisions[arm] = dict(decision=value, status=status, citation=cite)
    return proof, decisions


def run_case(case, public, seed, folder, transport, arm="full"):
    if arm not in ARMS:
        raise ValueError("Unknown transfer policy")
    baseline = parent.run_case(case, public, seed, folder, transport)
    links = rule.transfers(public["history"])
    _, decisions = apply(case, public, seed, baseline, links, [arm])
    return decisions[arm]
