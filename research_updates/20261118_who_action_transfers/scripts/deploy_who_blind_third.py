"""Allocate original cohort resources to independent reading of a third Who&When candidate."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "who_adjudication_factors_20261118"))
import nominate
from selective_worktree_rules import who_third_blind as policy

a, cohort, io = nominate.a, nominate.cohort, nominate.a.io
roles, prior = nominate.policy, nominate.ids.family.old.entry
PHASES = ("calibration", "evaluation")


def raw_reply(db, case, fee):
    slot = db.execute("SELECT key, checksum, raw, status FROM slots WHERE case_key=? AND stage=?",
                      (case, fee["stage"])).fetchone()
    if not slot or slot[3] != "complete" or (slot[0], slot[1]) != (fee["request"], fee["response"]):
        raise io.UnresolvedExchange("The case evidence has no completed matching request")
    if sha256(slot[2]).hexdigest() != slot[1]:
        raise io.UnresolvedExchange("The stored response bytes have changed")
    return slot[2]


def candidate_data(row, public, original, db):
    case, fees = row["case"], original["charges"]
    base = cohort.grouped_trial.terminal(row, public, original, db)
    seed = prior.admitted_seed(db, row, public, fees[0])
    proposal = None
    for fee in fees:
        if fee["stage"] == "before":
            envelope = json.loads(raw_reply(db, case, fee))
            try:
                proposal = json.loads(envelope["choices"][0]["message"]["content"])
            except ValueError:
                pass
            if not isinstance(proposal, dict):
                proposal = None
    trace = roles.text.Trace(public, a.b.registry(public))
    return base, seed, trace, roles.build(trace, seed, proposal, base)


def read_view(row, public, trace, items, view, request, raw):
    if request.stage != view or request.key != a.e.core.digest(request.body):
        raise ValueError("Independent reading has different input bytes")
    envelope = json.loads(raw)
    used = envelope["usage"]["total_tokens"]
    if type(used) is not int or not 0 <= used <= request.reserve or envelope["model"] != request.body["model"]:
        raise io.UnresolvedExchange("Unverified independent reading usage")
    content = envelope["choices"][0]["message"]["content"]
    parsed = io.parse_plain(content, row["filename"])
    assessment = policy.inspect_view(trace, public, items, parsed, policy.independent.rationale(content))
    fee = dict(stage=view, request=request.key, response=sha256(raw).hexdigest(), reserve=request.reserve, tokens=used)
    return assessment, fee


def commit(case, public, seed, base, assessment, rules):
    results, cache = {}, {}
    state = None
    for rule in rules:
        mark = policy.select(assessment, rule)
        if not mark or mark["decision"] == base:
            results[rule] = dict(decision=base, status="retained")
            continue
        target, cite = mark["decision"], mark["cite"]
        key = target["step"], cite["start"], cite["end"]
        if key not in cache:
            if not seed or cite != roles.text.source.locator(public["history"], *key):
                raise ValueError("Independent citation is not bound to its original action")
            if state is None:
                bound, history, _, _ = a.e.native.bootstrap(case, public, seed)
                state = (bound, history)
            winner, status, proof = a.b.nom.commit(*state, target,
                dict(start=cite["start"], end=cite["end"], kind="blinded_step_assessment"),
                "The new diagnosis identified this recorded speaker and the trace contains the cited action.")
            if status == "committed" and (winner != target or proof["sha256"] != cite["sha256"]):
                raise ValueError("Native registrar selected a different step")
            cache[key] = dict(decision=winner if status == "committed" else base, status=status, cite=cite)
        results[rule] = cache[key]
    return results


def prepare_queue(rows, publics, values, memory):
    queue, contexts = [], {}
    for index, row in enumerate(rows):
        case = row["case"]
        base, seed, trace, items = candidate_data(row, publics[case], values[case], memory.db)
        contexts[case] = dict(base=base, seed=seed, trace=trace, items=items)
        if any(item["cite"] for item in items):
            support, explicit = policy.priority(items)
            queue.append((-support, -explicit, index))
    return [rows[i] for _, _, i in sorted(queue)], contexts


def run_phase(rows, publics, exchange, folder, cap, binding, state, experience, divisor, presentation, rules):
    phase = rows[0]["phase"]
    public_order = [[r["case"], r["group"], r["filename"], a.e.core.digest(publics[r["case"]])] for r in rows]
    identity = dict(protocol=binding, phase=phase, data=a.e.core.digest(public_order), share=divisor,
                    presentation=presentation, implementation=nominate.sha(Path(__file__)),
                    evidence=nominate.sha(Path(policy.__file__)))
    memory = a.budget.CohortLedger(folder / (phase+".sqlite"), cap["calls"], cap["tokens"], identity)
    with closing(memory):
        clock = a.budget.Timeline(memory)
        # Protect every initial diagnosis before partitioning the remaining actual spend.
        for row in rows:
            a.initial(row, publics[row["case"]], clock, exchange(row["case"]))
        seeds = clock.totals()
        base_cap = policy.base_limits(cap, seeds, divisor)
        clock.calls, clock.tokens = base_cap["calls"], base_cap["tokens"]
        values, native = a.execute_phase("online", rows, publics, exchange, folder/phase, clock, state)
        native_total = clock.totals()
        clock.calls, clock.tokens = cap["calls"], cap["tokens"]
        queue, contexts = prepare_queue(rows, publics, values, memory)
        learned = experience.best()
        starting = experience.snapshot()
        results = {}
        for row in rows:
            case = row["case"]
            ctx = contexts[case]
            results[case] = dict(base=ctx["base"], third=ctx["items"], charges=list(values[case]["charges"]),
                                 status="no_authored_candidate", view=None, assessment=None,
                                 arms=commit(case, publics[case], ctx["seed"], ctx["base"], None, rules))
        successful = 0
        for row in queue:
            case, public = row["case"], publics[row["case"]]
            ref, ctx = results[case], contexts[case]
            if presentation in policy.VIEWS:
                view = presentation
            elif presentation == "learned" and phase == "evaluation":
                view = learned
            else:
                view = policy.VIEWS[successful % len(policy.VIEWS)]
            req = io.Request.build(view, io.public_messages(public, row["group"], view))
            ref["view"] = view
            old = next((f for f in ref["charges"] if f["stage"] == view), None)
            if old:
                raw = raw_reply(memory.db, case, old)
                status = "previously_paid"
            else:
                ordinal = len(ref["charges"])
                status = clock.inspect(case, ordinal, req)
                if status not in ("new", "cached"):
                    ref["status"] = status
                    continue
                raw = clock.request(case, ordinal, req, exchange(case))
                status = "read"
            assessment, fee = read_view(row, public, ctx["trace"], ctx["items"], view, req, raw)
            if old:
                if old != fee:
                    raise ValueError("Previous reading differs from the current request")
            else:
                ref["charges"].append(fee)
            successful += 1
            if phase == "calibration":
                experience.observe(view, bool(assessment["supported"]))
            ref.update(status=status, assessment=assessment,
                       arms=commit(case, public, ctx["seed"], ctx["base"], assessment, rules))
        final = clock.totals()
        if final != memory.totals() or final["reserved"] or final["blocked"]:
            raise io.UnresolvedExchange("Logical and physical phase ledgers differ")
        a.record_ledger(results, final)
        schedule = dict(caps=cap, native_caps=base_cap, seeds=seeds, native=native_total, final=final,
                        opening_order=native["opening_order"], planned=[r["case"] for r in queue],
                        experience_before=starting, experience_after=experience.snapshot(), chosen=learned)
        return results, schedule


def execute(rows, publics, exchange_by_case, folder, caps, binding, divisor=8, presentation="indexed", rules=policy.RULES):
    if presentation not in (*policy.VIEWS, "alternate", "learned") or any(r not in policy.RULES for r in rules):
        raise ValueError("Unsupported reading or decision condition")
    if divisor not in (0, 4, 8) or not rows or set(r["phase"] for r in rows) != set(PHASES):
        raise ValueError("Invalid reservation or phases")
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Repeated case")
    folder.mkdir(parents=True, exist_ok=True)
    results, schedules = {}, {}
    state, experience = a.policy.Experience(), policy.ViewExperience()
    for phase in PHASES:
        cohort_rows = [r for r in rows if r["phase"] == phase]
        outputs, schedules[phase] = run_phase(cohort_rows, publics, exchange_by_case, folder, caps[phase], binding,
                                             state, experience, divisor, presentation, rules)
        results.update(outputs)
    return results, schedules
