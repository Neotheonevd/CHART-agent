"""Grade the two widths and verify public evidence hashes and paired factorial contrasts."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import matched
import score_results
from audit_wire import audit

study=matched.study


def check_or_store(path,value,save):
    if save:
        study.write(path,value)
    else:
        assert path.read_bytes()==study.canonical(value),str(path)


def evidence_audit(root, cohort, masked, predictions, physical):
    index=study.read(root/"EVIDENCE_INDEX.json")
    totals={w:Counter() for w in matched.WIDTHS}
    pairs={w:{} for w in matched.WIDTHS}
    for pos,row in enumerate(cohort):
        case=row["case"]
        blocks,record=matched.views(row,masked[case])
        assert record==index[case]
        for width in matched.WIDTHS:
            block=blocks[width]
            native_digest=study.checksum(block.encode())
            pairs[width][case]={"evidence_sha256":native_digest,"request_count":0}
            for cell in study.CELLS:
                entry=predictions[width][cell][pos]
                assert entry["case"]==case
                method=cell.split("_")[1]
                expected=block if method=="atap" else matched.corex_user(block)
                assert block in expected
                for charge in entry["charges"]:
                    if physical:
                        slot=root/width/"wire"/cell/case/f"slot_{charge['ordinal']:02d}"
                        message=study.read(slot/"REQUEST.json")["messages"][1]
                        assert message=={"role":"user","content":expected}
                    pairs[width][case]["request_count"]+=1
                    totals[width][cell]+=1
    return dict(case_views=pairs,requests=totals,events=sum(r["events"] for r in index.values()),
        clipped_events=sum(r["clipped_events"] for r in index.values()),cases_with_clipping=sum(r["clipped_events"]>0 for r in index.values()),
        visible_source_characters={w:sum(r[w+"_source_characters"] for r in index.values()) for w in matched.WIDTHS})


def summarize(cases, cohort, families, gold_changed):
    basis=score_results.analysis_basis()
    def vector(width,cell):
        return {c:int(stages["official_text"]["joint"]) for c,stages in cases[width][cell]["primary"].items()}
    def pooled(changes):
        return dict(n=2*len(changes),net=sum(changes.values()),difference_pp=round(100*sum(changes.values())/(2*len(changes)),4),
                    interval_pp=basis.family_interval(changes,families,2))
    contrasts={}
    for width in matched.WIDTHS:
        contrasts["reader_"+width]=[(vector(width,d+"_atap"),vector(width,d+"_corex")) for d in ("A","B")]
    for method in ("atap","corex"):
        contrasts["width_"+method]=[(vector("short",d+"_"+method),vector("full",d+"_"+method)) for d in ("A","B")]
    effects={}
    changes={}
    for name,pairs in contrasts.items():
        diffs={c:sum(b[c]-a[c] for a,b in pairs) for c in families}
        changes[name]=diffs
        result={draw:basis.paired(a,b,families) for draw,(a,b) in zip(("A","B"),pairs)}
        result["pooled"]=pooled(diffs)
        if name.startswith("width_"):
            for status in (False,True):
                subset=[c for c in families if gold_changed[c]==status]
                result["gold_step_extended" if status else "gold_step_unchanged"]=dict(cases=len(subset),
                    net_across_two_draws=sum(diffs[c] for c in subset),
                    wins=sum(b[c]>a[c] for a,b in pairs for c in subset),
                    losses=sum(b[c]<a[c] for a,b in pairs for c in subset))
        effects[name]=result
    interaction={c:changes["width_corex"][c]-changes["width_atap"][c] for c in families}
    effects["width_by_reader_interaction"]=pooled(interaction)
    confirmed=all(effects[name][d]["change"]>0 for name in ("reader_short","reader_full") for d in ("A","B"))
    confirmed=confirmed and all(effects[name]["pooled"]["interval_pp"][0]>0 for name in ("reader_short","reader_full"))
    return dict(n=len(cohort), families=len(set(families.values())), contrasts=effects,
                both_registered_reader_contrasts_positive=confirmed)


def verify(root,kit,atap,dataset,save):
    study.KIT=kit
    study.UP=atap
    study.DATA=dataset
    matched.ROOT_OUT=root
    study.load_native()
    frozen=study.read(root/"PROTOCOL.json")
    assert frozen["code"]==matched.registered_sources()
    rows=study.read(kit/"inputs/cohort.json")
    public={c:dict(v,reference_task_answer="") for c,v in study.read(kit/"inputs/public.json").items()}
    families,gold_changed={},{}
    for row in rows:
        case=row["case"]
        record=study.read(dataset/row["group"]/row["filename"])
        families[case]=study.checksum(("Who&When question_ID "+record["question_ID"]).encode())
        gold_text=record["history"][int(record["mistake_step"])]["content"]
        gold_changed[case]=len(" ".join(gold_text.split()))>400
    case_scores,predictions,physical,counts,usages={},{},{},{},{}
    all_ids=set()
    with TemporaryDirectory() as scratch:
        study.MASK=Path(scratch)/"masked"
        study.write(study.MASK/"inputs/public.json",public)
        study.write(study.MASK/"inputs/cohort.json",rows)
        for width in matched.WIDTHS:
            matched.attach(width)
            base=root/width
            if save:
                assert (base/"REPLAYED.json").read_bytes()==(base/"PREDICTIONS.json").read_bytes()
                physical[width]=audit(base)
            else:
                physical[width]=study.read(base/"PHYSICAL_AUDIT.json")
            check_or_store(base/"PHYSICAL_AUDIT.json",physical[width],save)
            with matched.common_evidence(width):
                scores=score_results.summarize(kit,base,dataset)
            for name,data in scores.items():
                check_or_store(base/name,data,save)
            case_scores[width]=scores["CASE_SCORES.json"]
            counts[width]={c:v["primary"] for c,v in scores["SCORES.json"]["counts"].items()}
            usages[width]=scores["USAGE.json"]["cells"]
            predictions[width]=study.read(base/"PREDICTIONS.json")
            new_ids={q["response_id_sha256"] for entries in predictions[width].values() for entry in entries for q in entry["charges"]}
            assert len(new_ids)==physical[width]["unique_physical"]==scores["USAGE.json"]["physical_replies"]
            assert not all_ids.intersection(new_ids)
            all_ids.update(new_ids)
    phys=dict(cells=physical,distinct=len(all_ids),
              actual_currency_cost=None,unresolved=sum(a["uncertain"] for a in physical.values()))
    check_or_store(root/"PHYSICAL_AUDIT.json",phys,save)
    exposure=evidence_audit(root,rows,public,predictions,save)
    check_or_store(root/"EVIDENCE_AUDIT.json",exposure,save)
    result=summarize(case_scores,rows,families,gold_changed)
    result.update(counts=counts,usage=usages)
    check_or_store(root/"SUMMARY.json",result,save)
    print("Official joint",{w:{c:v["all"]["official_text"]["joint"] for c,v in counts[w].items()} for w in matched.WIDTHS})
    print("Both registered reader contrasts positive:",result["both_registered_reader_contrasts_positive"])
    print("Verified common evidence blocks for",len(rows),"cases per reader and width;",len(all_ids),"distinct receipts.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,default=matched.ROOT_OUT)
    cli.add_argument("--kit",type=Path,default=study.KIT)
    cli.add_argument("--atap",type=Path,default=study.UP)
    cli.add_argument("--dataset",type=Path,default=study.DATA)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    verify(a.release.resolve(),a.kit.resolve(),a.atap.resolve(),a.dataset.resolve(),a.write)
