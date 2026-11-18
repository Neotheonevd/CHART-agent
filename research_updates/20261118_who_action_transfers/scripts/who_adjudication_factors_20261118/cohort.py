"""Run review-contract interventions inside the 83-result budget scheduler, including its actual reopenings."""

import argparse
from contextlib import closing, nullcontext
from functools import partial
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile

import fixed
import contracts as rules

a, s, ids = rules.allocator, rules.wire_study, rules.ids
sys.path.insert(0, str(rules.HERE.parent / "who_grouped_budget_20261118"))
import grouped_trial

load, save, sha = s.load, s.save, s.sha
OUT = s.ROOT / "runs/who_cohort_adjudication184_20261118_01"
REF = s.ROOT / "runs/who_native_peer184_20261118_02"
COST_REF = s.ROOT / "runs/who_native_group_budget184_20261118_01"
PHASES = ("calibration", "evaluation")


def conditions():
    cells = {"compact_" + c.name:(c, False, False) for c in rules.CONTRACTS}
    for c in (rules.Contract(False, True, False), rules.Contract(False, False, False), rules.LEGACY_SEPARATE):
        cells["all_" + c.name] = (c, True, False)
    cells["all_separate_proof_shortcut"] = (rules.LEGACY_SEPARATE, True, True)
    return cells


DEFAULT = "compact_" + rules.DEFAULT.name


def code():
    return {p.resolve().relative_to(s.ROOT).as_posix():sha(p) for p in
            (Path(__file__), Path(fixed.__file__), Path(rules.__file__), Path(grouped_trial.__file__),
             Path(a.__file__), Path(a.policy.__file__), Path(a.budget.__file__))}


def prepare():
    rows, _ = ids.verify()
    assert len(rows) == 184 and load(REF/"DONE.json")["score_sha256"] == sha(REF/"SCORES.json")
    OUT.mkdir(exist_ok=False)
    save(OUT / "PROTOCOL.json", dict(n=184, code=code(), upstream=fixed.dependencies(),
         caps=ids.family.old.parent.prev.base_caps(), reference=sha(REF/"PREDICTIONS.json"),
         schedule_reference=sha(COST_REF/"SCHEDULES.json"), arms=list(conditions()),
         design="Rebuild the published 83-result budgeted workflow from all raw replies. Each arm keeps the original 48 calibration episodes; after that, change the facts prompt, terminal reviewer routing, and post-return relation gate independently on the original compact review path. In all eight factorial arms, reopened expanded reviews retain their original contract. All arms use the same online planner and original proof-pruning policy before dispatch. Token use, the ordering of reopenings and allowed later calls can change through actual observed replies. Keep terminal source registration enabled for every arm.",
         extension="Also apply separate instructions or admission to expanded reopenings. Run additional true end-to-end arms for separate+routed+open, separate+facts+open and separate+facts+bypass. When an unobserved request is reached, record its digest, stage, case, reservation and prefix, terminate the affected adaptive phase, and withhold the full score. A further distinct deployable condition skips a final call whenever the already validated Reader relation makes an alternative impossible under its bypass-only predicate. It uses no archive-availability lookahead. Scores cannot be inferred across these policies.",
         outcome="Whole-cohort official joint score, physical receipts, gate-specific contrasts and candidate inclusion vs selection. Public developmental data. The restored 83rd success was previously inspected. No new API expense."))
    save(OUT/"PROTOCOL_FROZEN.json", {"sha256":sha(OUT/"PROTOCOL.json")})


def verify():
    rows, _ = ids.verify()
    p = load(OUT/"PROTOCOL.json")
    assert p["code"] == code() and p["upstream"] == fixed.dependencies()
    assert p["reference"] == sha(REF/"PREDICTIONS.json") and p["schedule_reference"] == sha(COST_REF/"SCHEDULES.json")
    assert sha(OUT/"PROTOCOL.json") == load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return rows,p["caps"]


class FactorCase(a.EfficientCase):
    def __init__(self, reviews, bound, history, plan, route, head, prune, *, contract, expanded, shortcut, events):
        super().__init__(reviews,bound,history,plan,route,head,prune)
        enabled = route == "compact" or expanded
        self.contract = contract if enabled else rules.DEFAULT
        self.shortcut = shortcut and enabled
        self.events = events
        self.diagnosis = {}

    def ask(self, folder, prompt, payload):
        if folder.name != "before":
            return super().ask(folder,prompt,payload)
        case, attempt = folder.parent.parent.name, folder.parent.name
        self.events.setdefault(case,{})[attempt] = self.diagnosis
        self.diagnosis["seed"] = {k:self.incumbent[k] for k in ("agent","step")}
        raw = super().ask(folder,prompt,payload)
        step = raw.get("alternative_step")
        if type(step) is int and step != self.incumbent["step"] and 0 <= step < len(self.history):
            record = self.history[step]
            self.diagnosis["alternative"] = dict(step=step, agent=a.policy.actor(record))
        return raw

    def review(self,folder,packet,receipt):
        self.reader_receipt = receipt
        evidence = rules.engine.compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.edge,self.terminal_edge = bool(evidence["edge"]),bool(evidence["terminal"])
        native = rules.engine.compact.B.rule.review_head("terminal_routed",evidence) if self.head == "routed" else "facts"
        rules.judge(self,folder,packet,receipt,self.contract,native,pruning_head=native if self.prune else None,
                    shortcut=self.shortcut)
        # Keep the original name of the facts contract in scheduler observations.
        if self.selected == "compare_facts":
            self.selected = "facts"

    def commit(self):
        result = super().commit()
        self.diagnosis["native"] = {k:result[k] for k in ("agent","step")} if result else None
        return result


def scheduler():
    # Each condition owns the native runner namespace and injects its own case factory.
    # The published allocator source, modules used by other conditions, and its SQLite ledger stay isolated.
    spec = importlib.util.spec_from_file_location("who_factor_native_allocator", a.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_arm(rows, publics, backend, folder, caps, binding, name, opts):
    native = scheduler()
    state = a.policy.Experience()
    records, schedules = {}, {}
    phase_reports = {}
    folder.mkdir(parents=True,exist_ok=True)
    for phase in PHASES:
        selected = [r for r in rows if r["phase"] == phase]
        contract,expanded,shortcut = opts if phase == "evaluation" else (rules.DEFAULT, False, False)
        events = {}
        native.EfficientCase = partial(FactorCase,contract=contract,expanded=expanded,shortcut=shortcut,events=events)
        db_path = folder/(phase+".sqlite")
        ledger = a.budget.CohortLedger(db_path,caps[phase]["calls"],caps[phase]["tokens"],
                    dict(identity=binding,arm=name,phase=phase,order=rules.engine.core.digest([r["case"] for r in selected])))
        timeline = a.budget.Timeline(ledger)
        try:
            try:
                outputs,report = native.execute_phase("online",selected,publics,lambda _:backend,folder/phase,timeline,state)
            except fixed.previous.MissingRequest as missing:
                unknown, = ledger.db.execute("SELECT case_key,ordinal,stage,key,reserve FROM slots WHERE status='unknown'").fetchall()
                assert unknown["key"] == missing.key and unknown["stage"] == missing.stage
                assert phase == "evaluation"
                phase_reports[phase] = dict(status="unobserved_request",case=unknown["case_key"],ordinal=unknown["ordinal"],
                    stage=missing.stage,request=missing.key,reserve=unknown["reserve"],verified_prefix=timeline.totals())
                return records,schedules,phase_reports
            assert timeline.totals() == ledger.totals()
        finally:
            ledger.close()
        schedules[phase] = {k:report[k] for k in ("caps","seeds","base","final","unstarted","opening_order","start_state","end_state")}
        phase_reports[phase] = dict(status="complete", **report["final"])
        with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            for row in selected:
                case = row["case"]
                output = outputs[case]
                target = grouped_trial.terminal(row,publics[case],output,db)
                seed = ids.family.old.entry.admitted_seed(db,row,publics[case],output["charges"][0])
                info = {"seed":{k:seed[k] for k in ("agent","step")} if seed else None}
                by_attempt = events.get(case,{})
                info.update(by_attempt.get("reopened",by_attempt.get("base",{})))
                if info.get("alternative"):
                    # Use the exact registered coordinates, including special speaker aliases.
                    step = info["alternative"]["step"]
                    info["alternative"]["agent"] = a.b.registry(publics[case])[step]["recorded_speaker"]
                records[case] = dict(decision=target, before_terminal=output["decision"], diagnosis=info,
                                     attempts=by_attempt, charges=output["charges"])
    return records,schedules,phase_reports


def execute(audit):
    rows,caps = verify()
    publics = {r["case"]:s.public_case(r) for r in rows}
    old = {r["case"]:r for r in load(REF/"PREDICTIONS.json")}
    old_schedule = load(COST_REF/"SCHEDULES.json")["original"]["online"]
    binding = sha(OUT/"PROTOCOL.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    records = {r["case"]:dict(case=r["case"],phase=r["phase"],group=r["group"],arms={},receipts={}) for r in rows}
    schedules, reports = {}, {}
    with s.offline(), tempfile.TemporaryDirectory(dir=rules.HERE) as tmp:
        archive = a.parent.parent.ProposalSources()
        backend = fixed.wire.PhysicalBytes(archive) if audit else archive
        with (fixed.wire.file_boundary() if audit else nullcontext()):
            for name,opts in conditions().items():
                cells,schedules[name],reports[name] = run_arm(rows,publics,backend,Path(tmp)/name,caps,binding,name,opts)
                for case,cell in cells.items():
                    rec = records[case]
                    fees = cell.pop("charges")
                    if rec["phase"]=="calibration" or name==DEFAULT:
                        assert cell["decision"] == old[case]["arms"]["reference83"]["decision"] and fees == old[case]["charges"]
                    if name==DEFAULT:
                        rec["base"] = cell["decision"]
                    for fee in fees:
                        assert rec["receipts"].setdefault(fee["request"], fee) == fee
                    rec["arms"][name] = dict(**cell,fees=[f["request"] for f in fees])
                assert schedules[name]["calibration"] == old_schedule["calibration"]
                if name==DEFAULT:
                    assert schedules[name]==old_schedule
                print("audited" if audit else "predicted",name,reports[name]["evaluation"]["status"],flush=True)
    records = list(records.values())
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PHASES.json",reports)
        save(OUT/"SCHEDULES.json",schedules)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json","PHASES.json","SCHEDULES.json")})
        return
    assert records==load(OUT/"PREDICTIONS.json") and reports==load(OUT/"PHASES.json") and schedules==load(OUT/"SCHEDULES.json")
    save(OUT/"AUDIT.json",dict(passed=True, exact_parent_ledgers=184, exact_default_schedule=True,
         completed=[k for k,v in reports.items() if v["evaluation"]["status"]=="complete"],
         unresolved=[k for k,v in reports.items() if v["evaluation"]["status"]!="complete"],
         new_remote_calls=0,new_cost_cny=0,protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))


def grade():
    rows,_ = verify()
    records = load(OUT/"PREDICTIONS.json")
    audit = load(OUT/"AUDIT.json")
    assert audit["passed"] and sha(OUT/"PREDICTIONS.json")==audit["predictions_sha256"]
    for record,old in zip(records,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert record["case"]==old["case"]
        record["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    official=fixed.official_parser()
    scored,gold,scorer,pin,summary=official.benchmark(OUT,rows,records,(*audit["completed"],"frozen76"),DEFAULT,"frozen76")
    # Same official parser, with scratch exports kept inside this experiment's folder.
    mechanism={name:fixed.selections(rows,records,scorer,gold,name) for name in audit["completed"]}
    save(OUT/"MECHANISMS.json",dict(candidate_selection=mechanism,predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(scored.values()),official_scorer_sha256=pin,
         mechanisms_sha256=sha(OUT/"MECHANISMS.json"),audit_sha256=sha(OUT/"AUDIT.json"),predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"DONE.json",dict(passed=True, score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=parser.parse_args().stage
    if stage in ("predict","audit"):
        execute(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
