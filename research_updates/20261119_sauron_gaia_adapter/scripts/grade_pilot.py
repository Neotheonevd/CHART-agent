"""Score the 2 preselected GAIA traces under each registered budget and on the same CERI inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from inspect_adapter import digest,write


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(events):
    index={e["span_id"]:i for i,e in enumerate(events)}
    return dict(kinds=[e["structure"]["kind"] for e in events],
                nodes=[[index.get(e["structure"].get("parent")),[]] for e in events])


def method_pairs(case,initial,native,comparison):
    groups={"Sauron7":initial["conditions"]["within_seven"],"Sauron_initial":initial["conditions"]["author"],
            "Sauron_native":native["conditions"]["author"]}
    predictions={name:record["pairs"] for name,record in groups.items()}
    for draw in ("I","J"):
        for arm in ("peer","fitted_graph","manual_graph","anchor"):
            predictions[arm+"_"+draw]=comparison[draw][case][arm]
    return groups,predictions


def account_fork(original,native,refs,common):
    rows=original["receipts"]
    new=native["receipts"]
    assert len(refs)==len(new) and refs[:common]==list(range(1,common+1))
    used=[n for n in refs if n is not None]
    assert len(used)==len(set(used)) and all(isinstance(n,int) and 1<=n<=len(rows) for n in used)
    assert new[:common]==rows[:common]
    original_ids={r["id_hash"] for r in rows}
    physical=list(rows)
    for ref,r in zip(refs,new,strict=True):
        if ref is None:
            assert r["id_hash"] not in original_ids
            physical.append(r)
        else:
            before=rows[ref-1]
            assert {k:v for k,v in r.items() if k not in ("call","within_seven")}=={
                k:v for k,v in before.items() if k not in ("call","within_seven")}
    ids={r["id_hash"] for r in physical}
    assert len(ids)==len(physical)
    usage=Counter({key:sum(r[key] for r in physical) for key in ("prompt","completion","tokens")})
    counts=dict(common_prefix=common,reused_initial=len(used),new_after_initial=len(refs)-len(used),
                archived_not_on_native_path=len(rows)-len(used),distinct_physical=len(physical))
    return ids,usage,counts


def validate_public(case,doc,categories,spans):
    assert case==doc["case"] and len(doc["receipts"])==doc["calls"]
    assert [r["call"] for r in doc["receipts"]]==list(range(1,doc["calls"]+1))
    paid=Counter()
    ids=set()
    for m in doc["receipts"]:
        if m["status"]!="COMPLETE":
            continue
        assert m["tokens"]==m["prompt"]+m["completion"]<=m["reserve"] and m["liability"]==0
        assert m["id_hash"] not in ids
        ids.add(m["id_hash"])
        paid.update({k:m[k] for k in ("prompt","completion","tokens")})
    assert paid["tokens"]==doc["tokens"]
    for name,record in doc["conditions"].items():
        expected=set()
        for cid,evidence_id,located in record["proof"]:
            i=int(cid[1:])
            assert cid=="C%02d"%i and 0<=i<len(categories) and len(evidence_id)==64
            assert set(located)<=spans
            expected.update((sid,categories[i]) for sid in located)
        assert expected==set(map(tuple,record["pairs"]))
        assert record["decided_records"]+record["flow"].get("missing_criterion",0)==21
    return ids,paid


def grade(kit,parent,reader,traces,labels,write_scores):
    sys.path.insert(0,str(parent/"scripts"))
    import front
    from evaluate import label_at
    from indexed_portable import averages,measurement
    from location_protocol import mapped_pairs
    frozen=read(kit/"FROZEN.json")
    assert all(sha(kit/n)==h for n,h in frozen.items())
    protocol=read(kit/"FORK.json")
    provenance=read(kit/"REUSE.json")
    initial=read(kit/"INITIAL_PUBLIC.json")
    complete=read(kit/"PREDICTIONS.json")
    assert set(initial)==set(complete)==set(provenance)==set(protocol["cases"])
    assert read(kit/"INITIAL_FREEZE.json")["initial"]==sha(kit/"INITIAL_PUBLIC.json")
    assert all(digest(initial[c])==h for c,h in protocol["initial_snapshots"].items())
    assert all(sha(reader/n)==h for n,h in read(reader/"FROZEN.json").items())
    comparison=read(reader/"PREDICTIONS.json")
    old=set(read(reader/"PAST_REPLY_HASHES.json"))
    for source in read(reader/"RECEIPTS.json").values():
        for by_hash in source.values():
            old.update(r["id_hash"] for r in by_hash.values() if r["status"]=="COMPLETE")
    tax=read(parent/"TAXONOMY.json")
    manifest=read(parent/"SCORING_INPUTS.json")
    assert tax["categories"]==manifest["categories"]
    base=front.protocol(parent)
    by_case={r["case"]:r for r in base["cases"]}
    seen=set()
    paid=Counter()
    case_table={}
    stash={}
    for c in protocol["cases"]:
        events=front.events_for(traces,by_case[c])
        spans={e["span_id"] for e in events}
        geom=geometry(events)
        source=complete[c]
        a=initial[c]
        assert source["conditions"]["within_seven"]==a["conditions"]["within_seven"]
        if a["status"]=="complete":
            assert source==a
        validate_public(c,a,tax["categories"],spans)
        validate_public(c,source,tax["categories"],spans)
        assert all(r["status"]=="COMPLETE" for doc in (a,source) for r in doc["receipts"])
        ids,usage,counts=account_fork(a,source,provenance[c],protocol["initial_common_calls"][c])
        assert not seen&ids and not old&ids
        paid.update(usage)
        seen.update(ids)
        case_table[c]={"small_status":a["status"],"native_status":source["status"],"small_calls":a["calls"],
                     "native_calls":source["calls"],"small_tokens":a["tokens"],"native_tokens":source["tokens"],
                     "seven_calls":sum(r["within_seven"] for r in source["receipts"]),
                     "seven_tokens":sum(r.get("tokens",0) for r in source["receipts"] if r["within_seven"]),
                     "receipt_counts":counts,"physical_usage":dict(usage),"cases":{}}
        groups,predictions=method_pairs(c,a,source,comparison)
        case_table[c]["finalization"]={n:{"completed":v["decided_records"],**v["flow"]} for n,v in groups.items()}
        _,gold=label_at(labels,c,manifest)
        for view in ("native","mapped"):
            rec=case_table[c]["cases"][view]={}
            for method,coords in predictions.items():
                pairs=set(map(tuple,coords if view=="native" else mapped_pairs(coords,geom,events)[0]))
                values=measurement(gold,pairs)
                stash.setdefault((view,method),[]).append(values)
                rec[method]=dict(joint=values[0],precision=values[1],location=values[2],tp=len(pairs&gold),
                                 fp=len(pairs-gold),fn=len(gold-pairs),predicted_pairs=len(pairs))
    summary={}
    for (view,method),values in stash.items():
        summary.setdefault(view,{})[method]=averages(values,tax["categories"])
    out=dict(cases=case_table,summary=summary,physical=dict(new_responses=len(seen),**paid,actual_cny=None),
             initial_public_sha256=sha(kit/"INITIAL_PUBLIC.json"),predictions_sha256=sha(kit/"PREDICTIONS.json"),
             ceri_frozen_sha256=sha(reader/"FROZEN.json"),scoring_inputs_sha256=sha(parent/"SCORING_INPUTS.json"))
    if write_scores:
        write(kit/"SCORES.json",out)
    assert digest(read(kit/"SCORES.json"))==digest(out)
    print("verified pilot results",len(seen),dict(paid),{c:[v["native_status"],v["native_calls"]] for c,v in case_table.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for name in ("parent","reader","traces","labels"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    grade(args.kit,args.parent,args.reader,args.traces,args.labels,args.write)
