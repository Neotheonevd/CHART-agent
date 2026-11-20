"""Seal, execute and officially score blinded third-candidate tests at fixed Who&When phase budgets."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
import sqlite3
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import deploy_who_blind_third as runner

nom, a, cohort, policy = runner.nominate, runner.a, runner.cohort, runner.policy
s, wire = nom.s, nom.fixed.wire
load, save, sha = s.load, s.save, s.sha
OUT = s.ROOT / "runs/who_third_blind184_20261118_01"
SCHEDULES = {"spare_indexed": (0, "indexed"), "eighth_indexed": (8, "indexed"),
             "eighth_original": (8, "original"), "quarter_indexed": (4, "indexed"),
             "eighth_alternate": (8, "alternate"), "eighth_learned": (8, "learned")}
PRIMARY = "eighth_indexed_anchored"


def pins():
    files = [Path(__file__), HERE/"test_blind.py", Path(runner.__file__), Path(policy.__file__),
             Path(runner.roles.__file__), Path(policy.independent.__file__), Path(policy.outcome_review.__file__),
             Path(cohort.grouped_trial.__file__), Path(a.__file__), Path(a.budget.__file__), Path(a.io.__file__)]
    return {p.resolve().relative_to(s.ROOT).as_posix():sha(p) for p in files}


def prepare():
    rows, caps = nom.verify()
    assert len(rows) == 184 and load(nom.OUT/"DONE.json")["passed"]
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json", dict(n=184, caps=caps, schedules=SCHEDULES, rules=policy.RULES,
        primary=PRIMARY, code=pins(), candidates=sha(nom.OUT/"PREDICTIONS.json"),
        reference=sha(cohort.REF/"PREDICTIONS.json"), upstream=sha(nom.OUT/"PROTOCOL.json"),
        design="Before scoring, run the native 83 workflow anew from actual DeepSeek replies. An independent full-trajectory request sees just the public question, supplied task answer and transcript, with or without event numbers. It never sees the incumbent, the proposed third coordinates, the seed rationale or their ordering. It shares the model and public trace with the first diagnosis. Candidate items are taken only from the earned seed and proposal. Eligibility and priority never use gold, a previous score or availability of responses.",
        decision="Primary requires a registered exact actor/step among third candidates plus a four-token phrase or typed literal shared by the independent rationale and an authored action at that step. Stricter confirmation requires that witness to be absent from the task and all other events. Controls remove action agreement, remove candidate restriction, use exclusive same-actor evidence to recover a wrong step number, or retain every incumbent on identical requests.",
        budgets="Issue all seeds, then reserve either zero, one eighth (primary) or one quarter of both actually remaining phase resources. Give the original online planner the balance. Release all remaining resources for at most one new full read per eligible trajectory. Enforce original call and token limits per case and phase using actual pre-dispatch reservations. No unused reserve is counted as spend. The first alternative policy simply uses any resources left after the full native run. Within a queue prioritize independent seed-and-proposal sources, then explicit claims, then original input order.",
        learning="Compare fixed numbered and original presentations to alternating by completed read. A separate arm alternates during calibration then freezes the format maximizing smoothed trace-grounded confirmations. Neither cost nor a confirmed quote is an attribution label; report transfer to joint accuracy.",
        panel="For mechanism diagnosis independently read both formats for every authored third-candidate case on the original 83 path, even if its native cap is exhausted. Explicitly account for both additional receipts and report actual single-format and two-format decisions and all-budget limitations separately. The diagnostic panel is outside the matched deployment budgets.",
        exposure="All 184 trajectories are previously used for development. The seven previously uncovered true third positions and the 85-case error category were reported earlier. Neither their identities nor any correctness flag are available to inference. A preflight counted available call slots for all 53 eligible trajectories without opening either new view, then froze this design.",
        grouped="Pre-specify independent from-empty reruns of the primary indexed eighth reserve and spare-only reference on all three existing frozen whole-question partitions. Report complete and evaluation results without combining the overlapping partitions."))
    save(OUT/"PROTOCOL_FROZEN.json", dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    rows, caps = nom.verify()
    p = load(OUT/"PROTOCOL.json")
    assert p["code"] == pins() and p["caps"] == caps and p["candidates"] == sha(nom.OUT/"PREDICTIONS.json")
    assert p["upstream"] == sha(nom.OUT/"PROTOCOL.json") and p["reference"] == sha(cohort.REF/"PREDICTIONS.json")
    assert p["primary"] == PRIMARY and p["schedules"] == {k:list(v) for k,v in SCHEDULES.items()}
    assert sha(OUT/"PROTOCOL.json") == load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return rows, caps


def strip_read(record):
    return record["charges"][:-1] if record["status"] == "read" else record["charges"]


def panel(rows, publics, base_rows, backend, folder):
    records = {}
    with ExitStack() as stack:
        books = {p:stack.enter_context(closing(sqlite3.connect((folder/(p+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True)))
                 for p in runner.PHASES}
        for row in rows:
            case = row["case"]
            public, orig = publics[case], base_rows[case]
            if not any(x["cite"] for x in orig["third"]):
                continue
            seed = runner.prior.admitted_seed(books[row["phase"]], row, public, orig["charges"][0])
            trace = runner.roles.text.Trace(public, a.b.registry(public))
            assessments, fees, arms = {}, {}, {}
            for view in policy.VIEWS:
                req = a.io.Request.build(view, a.io.public_messages(public, row["group"], view))
                raw = backend(0,req)
                assessments[view], fees[view] = runner.read_view(row, public, trace, orig["third"], view, req, raw)
                for rule, result in runner.commit(case, public, seed, orig["base"], assessments[view], policy.RULES).items():
                    arms[view+"_"+rule] = result
            for rule in ("coordinate", "anchored", "exclusive", "actor_anchored"):
                left, right = (arms[view+"_"+rule] for view in policy.VIEWS)
                arms["two_"+rule] = left if left["status"] == right["status"] == "committed" and left["decision"] == right["decision"] else dict(decision=orig["base"],status="retained")
            records[case] = dict(assessments=assessments, fees=fees, arms=arms)
    return records


def run(audit):
    rows, caps = verify()
    binding = sha(OUT/"PROTOCOL.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    pubs = {r["case"]:s.public_case(r) for r in rows}
    previous = {r["case"]:r for r in load(nom.OUT/"PREDICTIONS.json")}
    records = {r["case"]:dict(case=r["case"],phase=r["phase"],group=r["group"],base=None,
                             receipts={}, paths={}, arms={}) for r in rows}
    schedules = {}
    with s.offline(), tempfile.TemporaryDirectory(dir=HERE) as tmp:
        archive = a.parent.parent.ProposalSources()
        backend = wire.PhysicalBytes(archive) if audit else archive
        with (wire.file_boundary() if audit else nullcontext()):
            for name, (divisor, view) in SCHEDULES.items():
                folder = Path(tmp)/name
                cells, schedules[name] = runner.execute(rows,pubs,lambda _: backend,folder,caps,binding,divisor,view)
                for case, v in cells.items():
                    r = records[case]
                    if name == "spare_indexed":
                        old = previous[case]
                        assert v["base"] == old["base"] and v["third"] == old["additional"] and strip_read(v) == old["charges"]
                        r["base"] = v["base"]
                        r["arms"]["reference83"] = dict(decision=v["base"])
                    for fee in v["charges"]:
                        assert r["receipts"].setdefault(fee["request"],fee) == fee
                    r["paths"][name] = dict(status=v["status"], view=v["view"], third=v["third"],
                                            assessment=v["assessment"], fees=[f["request"] for f in v["charges"]])
                    r["arms"].update({name+"_"+k:val for k,val in v["arms"].items()})
                if name == "spare_indexed":
                    panels = panel(rows,pubs,cells,backend,folder)
                for phase, sched in schedules[name].items():
                    fees = [fee for r in rows if r["phase"]==phase for fee in cells[r["case"]]["charges"]]
                    assert len(fees)==sched["final"]["calls"]<=caps[phase]["calls"]
                    assert sum(f["tokens"] for f in fees)==sched["final"]["tokens"]<=caps[phase]["tokens"]
                print("audited" if audit else "predicted",name,flush=True)
    records = list(records.values())
    artifacts = {"PREDICTIONS.json":records,"SCHEDULES.json":schedules,"PANEL.json":panels}
    if audit:
        assert all(load(OUT/k)==v for k,v in artifacts.items())
        save(OUT/"AUDIT.json",dict(passed=True, exact_parent_ledgers=len(rows), exact_candidate_lists=len(rows),
            phases=len(schedules)*2, panel_cases=len(panels), panel_confirmations=sum(len(x["fees"]) for x in panels.values()),
            new_remote_calls=0,new_cost_cny=0, protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))
    else:
        for k,v in artifacts.items():
            save(OUT/k,v)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json",*artifacts)})


def grade():
    rows, _ = verify()
    records, panels, schedules = (load(OUT/name) for name in ("PREDICTIONS.json","PANEL.json","SCHEDULES.json"))
    audit = load(OUT/"AUDIT.json")
    assert audit["passed"] and all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    assert audit["predictions_sha256"] == sha(OUT/"PREDICTIONS.json")
    previous = {r["case"]:r for r in load(nom.s.predecessor.OUT/"PREDICTIONS.json")}
    panel_names = sorted(next(iter(panels.values()))["arms"])
    for r in records:
        r["arms"]["frozen76"] = dict(decision=previous[r["case"]]["arms"]["frozen76"]["decision"])
        for k in panel_names:
            r["arms"]["panel_"+k] = panels.get(r["case"],{}).get("arms",{}).get(k,dict(decision=r["base"],status="retained"))
    official = nom.fixed.official_parser()
    arms = list(records[0]["arms"])
    data, gold, scorer, pin, summary = official.benchmark(OUT,rows,records,arms,PRIMARY,"frozen76")
    earlier = load(nom.OUT/"COVERAGE.json")["pools"]["all"]["previously_without_correct_coordinate"]
    reference = list(data.values())
    resource = {}
    for name in SCHEDULES:
        base = name+"_retain"
        stats = dict(status=dict(Counter(r["paths"][name]["status"] for r in records)))
        stats["funds"] = {phase:{k:sched[k] for k in ("caps","seeds","native_caps","native","final","experience_before","experience_after","chosen")}
                          for phase,sched in schedules[name].items()}
        stats["paired_policy_vs_native"] = {rule:official.pairs(reference,name+"_"+rule,base) for rule in policy.RULES}
        stats["native_vs_reference"] = official.pairs(reference,base,"reference83")
        resource[name] = stats
    more = {}
    for name in [PRIMARY,*("panel_"+k for k in panel_names)]:
        more[name] = dict(paired=official.pairs(reference,name,"reference83"),
                          previously_uncovered_correct=[case for case in earlier if data[case]["arms"][name]["joint"]])
    total_extra = {view:dict(calls=len(panels),tokens=sum(p["fees"][view]["tokens"] for p in panels.values()))
                   for view in policy.VIEWS}
    save(OUT/"MECHANISMS.json",dict(resources=resource,panel_extra=total_extra,selected=more,prior_uncovered=earlier,
        interpretation="Panel results use separate full reads outside the deployment caps. All conclusions are based on this public development cohort."))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=reference,official_scorer_sha256=pin,
         mechanisms_sha256=sha(OUT/"MECHANISMS.json"),predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:summary["all"]["arms"][k]["joint"] for k in ("reference83",PRIMARY,"eighth_indexed_retain","eighth_original_anchored",
          "quarter_indexed_anchored","eighth_learned_anchored","panel_indexed_anchored","panel_original_anchored","panel_two_anchored")},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare","predict","audit","score"))
    stage=p.parse_args().stage
    if stage in ("predict","audit"):
        run(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
