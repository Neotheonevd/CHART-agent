"""Route compact appeals using a Reader path for either candidate and account for the full budget."""

import argparse
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile

import cohort
import contracts as rules
import fixed
from selective_worktree_rules import who_two_sided_review as evidence

a,s,ids=cohort.a,cohort.s,cohort.ids
load,save,sha=cohort.load,cohort.save,cohort.sha
OUT=s.ROOT/"runs/who_two_sided_review184_20261118_01"
MODES=("reference83","paired_terminal","paired_bound","pair_only","terminal_only","any_verified","all_pairs")


class SymmetricCase(cohort.FactorCase):
    def ask(self,folder,prompt,payload):
        raw=super().ask(folder,prompt,payload)
        if folder.name=="after":
            self.final_reply=raw
        return raw

    def review(self,folder,packet,receipt):
        if isinstance(self.contract,rules.Contract):
            return super().review(folder,packet,receipt)
        self.reader_receipt=receipt
        original=rules.engine.compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.edge,self.terminal_edge=bool(original["edge"]),bool(original["terminal"])
        base=rules.engine.compact.B.rule.review_head("terminal_routed",original)
        proof=evidence.inspect(self.comparison,receipt,self.sources,self.terminal,
                               str(packet["task"])+"\n"+str(packet["reference_task_answer"]))
        pair=packet["candidate_steps"]
        windows={item["step"] for item in self.sources.values() if a.policy.quotable(item)}
        promoted=base!="direct" and evidence.promote(self.contract,proof,set(pair.values())<=windows)
        selected="direct" if promoted else base
        self.diagnosis.update(promoted=promoted,relation_proof=proof,original_head=base)
        # Evaluate pruning for the actual reviewer. A facts-only refusal cannot certify that a direct appeal is impossible.
        rules.judge(self,folder,packet,receipt,rules.DEFAULT,selected,pruning_head=selected if self.prune else None)
        if self.selected=="compare_facts":
            self.selected="facts"
        if promoted and self.contract=="paired_bound" and self.paths and not evidence.jointly_cited(proof,self.final_reply,pair,self.sources):
            self.paths,self.status={},"paired_excerpts_unconfirmed"
            self.diagnosis["effective_status"]=self.status


def native_runner():
    spec=importlib.util.spec_from_file_location("two_sided_native_factor_study",cohort.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FactorCase=SymmetricCase
    return module


def code():
    return {file.resolve().relative_to(s.ROOT).as_posix():sha(file) for file in (
        Path(__file__),Path(evidence.__file__),rules.HERE/"test_two_sided.py",Path(cohort.__file__),Path(rules.__file__))}


def prepare():
    rows,caps=cohort.verify()
    assert len(rows)==184
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=184,code=code(),parent=sha(cohort.OUT/"PROTOCOL.json"),caps=caps,arms=list(MODES),
        prior_results=sha(fixed.OUT/"SCORES.json"),
        hypothesis="The evidence Reader can favor the incumbent while both rivals participate in an observed transfer. If registered producer/consumer/boundary evidence physically contains both candidate steps and reaches a terminal event, allow the direct source-bound reviewer to consider either verdict. The Reader's direction is preserved verbatim. This changes compact review selection before asking for the final response; the original budget-aware reopening contract, scheduler, postprocessor and terminal correction stay active.",
        arms_tested="Primary requires both competitors plus terminal continuity. Also test requiring the final judge to cite the Reader's pair excerpts, removing just the terminal requirement, removing just pair membership, allowing any verified relation, and routing every pair of quotable original steps. The default is the unmodified deployed policy. Every condition starts with the same original 48-case calibration.",
        exposure="Built after the base 80 factorial exposed 17 correct alternatives among the 136 evaluation cases and 5 accepted in the native vote. None of their identities or attribution labels is an input. All 184 cases are public development data. Report actual promotions, gains and losses against the current baseline, including unchanged or negative findings."))
    save(OUT/"PROTOCOL_FROZEN.json",{"sha256":sha(OUT/"PROTOCOL.json")})


def verify():
    rows,caps=cohort.verify()
    p=load(OUT/"PROTOCOL.json")
    assert p["code"]==code() and p["parent"]==sha(cohort.OUT/"PROTOCOL.json")
    assert p["prior_results"]==sha(fixed.OUT/"SCORES.json") and p["caps"]==caps
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return rows,caps


def execute(audit):
    rows,caps=verify()
    publics={r["case"]:s.public_case(r) for r in rows}
    old={r["case"]:r for r in load(cohort.REF/"PREDICTIONS.json")}
    original_schedule=load(cohort.COST_REF/"SCHEDULES.json")["original"]["online"]
    binding=sha(OUT/"PROTOCOL.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    cells={r["case"]:dict(case=r["case"],group=r["group"],phase=r["phase"],arms={},receipts={}) for r in rows}
    schedules,reports={},{}
    runner=native_runner()
    with s.offline(),tempfile.TemporaryDirectory(dir=rules.HERE) as tmp:
        source=a.parent.parent.ProposalSources()
        bank=fixed.wire.PhysicalBytes(source) if audit else source
        with (fixed.wire.file_boundary() if audit else nullcontext()):
            for mode in MODES:
                selected=rules.DEFAULT if mode=="reference83" else mode
                records,schedules[mode],reports[mode]=runner.run_arm(rows,publics,bank,Path(tmp)/mode,caps,binding,mode,(selected,False,False))
                assert schedules[mode]["calibration"]==original_schedule["calibration"]
                if mode=="reference83":
                    assert schedules[mode]==original_schedule
                for case,output in records.items():
                    cell=cells[case]
                    fees=output.pop("charges")
                    if mode=="reference83" or cell["phase"]=="calibration":
                        assert fees==old[case]["charges"] and output["decision"]==old[case]["arms"]["reference83"]["decision"]
                    if mode=="reference83":
                        cell["base"]=output["decision"]
                    for fee in fees:
                        assert cell["receipts"].setdefault(fee["request"],fee)==fee
                    cell["arms"][mode]=dict(**output,fees=[fee["request"] for fee in fees])
                print("verified" if audit else "predicted",mode,reports[mode]["evaluation"]["status"],flush=True)
    values=list(cells.values())
    if not audit:
        save(OUT/"PREDICTIONS.json",values)
        save(OUT/"PHASES.json",reports)
        save(OUT/"SCHEDULES.json",schedules)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json","PHASES.json","SCHEDULES.json")})
        return
    assert values==load(OUT/"PREDICTIONS.json") and schedules==load(OUT/"SCHEDULES.json") and reports==load(OUT/"PHASES.json")
    save(OUT/"AUDIT.json",dict(passed=True,exact_parent_ledgers=184,exact_reference_schedule=True,
        complete=[k for k,v in reports.items() if v["evaluation"]["status"]=="complete"],new_remote_calls=0,new_cost_cny=0,
        protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))


def grade():
    rows,_=verify()
    results=load(OUT/"PREDICTIONS.json")
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    for r,ref in zip(results,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"]==ref["case"]
        r["arms"]["frozen76"]=dict(decision=ref["arms"]["frozen76"]["decision"])
    official=fixed.official_parser()
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,results,(*audit["complete"],"frozen76"),"reference83","frozen76")
    activation={}
    for mode in audit["complete"]:
        promoted=[r["case"] for r in results if r["arms"][mode]["diagnosis"].get("promoted")]
        activation[mode]=dict(promoted=promoted, vs_reference=official.pairs(list(data.values()),mode,"reference83"),
            switched=[r["case"] for r in results if r["arms"][mode]["decision"]!=r["base"]],
            candidates=fixed.selections(rows,results,scorer,gold,mode))
    save(OUT/"ACTIVATION.json",dict(arms=activation,predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),activation_sha256=sha(OUT/"ACTIVATION.json"),
         official_scorer_sha256=pin,audit_sha256=sha(OUT/"AUDIT.json"),predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=parser.parse_args().stage
    if stage in ("predict","audit"):
        execute(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
