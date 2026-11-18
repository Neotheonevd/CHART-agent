"""Separate the model's comparison instructions, the terminal reviewer, and the switch predicate."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "who_native_task_ids_20261118"))
import metadata as ids

allocator, wire_study = ids.a, ids.s
engine = allocator.e
flow = engine.native.flow


@dataclass(frozen=True)
class Contract:
    compare: bool
    route_direct: bool
    bypass_only: bool

    @property
    def name(self):
        return "_".join(("compare" if self.compare else "separate",
                         "routed" if self.route_direct else "facts",
                         "bypass" if self.bypass_only else "open"))


CONTRACTS = tuple(Contract(*bits) for bits in product((True, False), (True, False), (False, True)))
DEFAULT = Contract(True, True, False)
LEGACY_SEPARATE = Contract(False, False, True)


def select_head(contract, native_head):
    if contract.route_direct and native_head == "direct":
        return "direct"
    return "compare_facts" if contract.compare else "separate_facts"


def final_request(head, packet):
    if head == "direct":
        return engine.native.DIRECT_PROMPT, packet
    if head == "compare_facts":
        return flow.FACT_REVIEW, packet
    if head != "separate_facts":
        raise ValueError("Unknown reviewer")
    # Construct the very same native separate request from the same Reader output.
    return flow.FACT_REVIEW + "\n" + flow.FACT_SEPARATE, {k: v for k, v in packet.items() if k != "hypothesis"}


def admit(head, raw, packet, receipt, sources, incumbent, bypass_only):
    relation = (receipt or {}).get("relation")
    if head == "direct":
        paths, initial = engine.native.decide_direct(raw, packet, receipt, sources, incumbent)
        if bypass_only and paths and relation != "bypassed_input":
            return {}, "relation_gate", initial
        return paths, initial, initial
    arguments = (raw, packet["candidate_steps"], receipt, sources, incumbent)
    unrestricted, initial = flow.decide_facts(*arguments, True)
    if not bypass_only:
        return unrestricted, initial, initial
    paths, actual = flow.decide_facts(*arguments, False)
    if relation == "bypassed_input" and (paths != unrestricted or actual != initial):
        raise ValueError("A bypass relation diverged under the two native predicates")
    if relation != "bypassed_input" and paths:
        raise ValueError("Native predicate accepted a different relation")
    return paths, actual, initial


def diagnostic_pair(packet, receipt, native_head, head):
    receipt = receipt or {}
    return dict(pair=dict(packet["candidate_steps"]), native_head=native_head, head=head,
                direction=receipt.get("direction"), relation=receipt.get("relation"),
                handoff=receipt.get("handoff", {}).get("status"))


def judge(solver, folder, packet, receipt, contract, native_head, *, pruning_head=None, shortcut=False):
    head = select_head(contract, native_head)
    solver.selected = head
    info = diagnostic_pair(packet, receipt, native_head, head)
    solver.diagnosis.update(info)
    reject = allocator.policy.final_exclusion(pruning_head, packet, receipt) if pruning_head else None
    if shortcut and contract.bypass_only and (receipt or {}).get("relation") != "bypassed_input":
        reject = reject or "bypass_required_by_contract"
    if reject:
        solver.pruned = reject
        solver.paths, solver.status = {}, reject
        solver.diagnosis["skip"] = reject
        return
    prompt, body = final_request(head, packet)
    raw = solver.ask(folder / "after", prompt, body)
    paths, status, initial = admit(head, raw, body, receipt, solver.sources, solver.incumbent, contract.bypass_only)
    if head == "direct":
        signal = raw.get("selected") if isinstance(raw, dict) else None
        signal = signal if signal in ("alternative", "incumbent", "unresolved") else None
    else:
        signal = bool(isinstance(raw, dict) and raw.get("alternative_status") == "material" and
                      raw.get("incumbent_status") in ("premise_refuted", "responsibility_displaced"))
    solver.paths, solver.status = paths, status
    solver.diagnosis.update(model_signal=signal, open_status=initial, effective_status=status)


class FixedReview(flow.StateFlowCase):
    def __init__(self, reviews, bound, history, contract):
        super().__init__(reviews, bound, history, True)
        self.contract = contract
        self.diagnosis = {}

    def ask(self, folder, prompt, payload):
        raw = super().ask(folder, prompt, payload)
        if folder.name == "before":
            step = raw.get("alternative_step")
            self.diagnosis["proposed_step"] = step if type(step) is int else None
        return raw

    def review(self, folder, packet, receipt):
        evidence = engine.compact.B.rule.route_evidence(self.comparison, receipt, self.sources, self.terminal)
        native_head = engine.compact.B.rule.review_head("terminal_routed", evidence)
        judge(self, folder, packet, receipt, self.contract, native_head)


def run_fixed(row, public, folder, exchange, contract):
    """The retained per-case workflow; only the three independent review settings vary."""
    engine.native.reject_gold(public)
    case = row["case"]
    session = engine.io.Session(exchange)
    req = engine.io.Request.build("seed", engine.io.public_messages(public, row["group"], "seed"))
    first = session.ask(req)
    seed = engine.executable_seed(first, public)
    fee = {k: first.charge[k] for k in ("request", "response", "tokens")}
    initial = {k: seed[k] for k in ("agent", "step")} if seed else None
    decision = initial
    details = dict(seed=initial)
    reviews = engine.Reviews(session)
    if seed and engine.compact.context(public["history"], seed) != "repeated_state":
        bound, history, packet, cards = engine.native.bootstrap(case, public, seed)
        solver = FixedReview(reviews, bound, history, contract)
        try:
            solver.solve(folder, engine.native.FixedTrial(), packet, cards)
            result = solver.commit()
            decision = {k: result[k] for k in ("agent", "step")} if result else None
        except allocator.b.B.InvalidWire:
            decision = None
        except engine.io.BudgetStop:
            decision = initial
        details.update(solver.diagnosis)
        step = details.get("proposed_step")
        if step in cards and step != seed["step"]:
            details["alternative"] = dict(agent=cards[step]["recorded_speaker"], step=step)
    details["native"] = decision
    owned = engine.owned_choice(case, public, seed, decision)
    bound = allocator.b.entry.decide(case, public, seed, {"decision": owned},
                                     allocator.b.entry.evidence(public, seed), ["full"])["full"]["decision"]
    base = allocator.b.parent.decide(case, public, seed, bound, ["phase_aware"])["phase_aware"]["decision"]
    used = session.post
    result, extras, _ = engine.retained.decide(row, public, seed, base, used, fee, reviews, "early_repair")
    assert session.post == used + extras
    return dict(decision=result["decision"], diagnosis=details, charges=[first.charge, *session.post])
