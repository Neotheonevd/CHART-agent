"""Check the public display and the same-speaker registration assumption against the official files."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile

from grouped import trial

OUT=trial.s.ROOT/"runs/who_third_source_contract184_20261118_01"


def build():
    nom, a, s, ids=trial.nom,trial.a,trial.s,trial.cohort.ids
    rows,_=trial.verify()
    assert trial.load(trial.OUT/"DONE.json")["passed"]
    score=trial.load(trial.OUT/"SCORES.json")
    assert trial.load(trial.OUT/"DONE.json")["score_sha256"]==s.sha(trial.OUT/"SCORES.json")
    official,pin=nom.fixed.official_parser().parser()
    reg=s.load(ids.OUT/"FAMILIES.json")
    assert [v["case"] for v in reg]==[r["case"] for r in rows]
    objects=[v["source_blob"] for v in reg]
    blobs=ids.git("cat-file","--batch",input=("\n".join(objects)+"\n").encode())
    origin={v["case"]:v for v in s.load(a.b.B.FACTS/"COHORT.json")}
    published={r["case"]:r for r in s.load(trial.OUT/"PREDICTIONS.json")}
    grades={r["case"]:r for r in score["per_case"]}
    owners,results={},[]
    position=0
    for row,oid in zip(rows,objects,strict=True):
        case=row["case"];public=s.public_case(row)
        stop=blobs.index(b"\n",position);object_id,kind,size=blobs[position:stop].split()
        assert (object_id.decode(),kind)==(oid,b"blob")
        last=stop+1+int(size)
        upstream=json.loads(blobs[stop+1:last]);position=last+1
        assert blobs[last:position]==b"\n"
        history=upstream["history"]
        assert len(history)==len(public["history"])
        group=row["group"];field="role" if group=="Hand-Crafted" else "name"
        assert public["question"]==upstream["question"] and public["reference_task_answer"]==upstream["ground_truth"]
        assert all(u[field]==v[field] and u["content"]==v["content"] for u,v in zip(history,public["history"],strict=True))
        projected=dict(question=upstream["question"],reference_task_answer=upstream["ground_truth"],
                       history=[{field:e[field],"content":e["content"]} for e in history])
        # Render requests independently from raw official events. Dropped protocol fields cannot change this input.
        ids_ui={}
        for stage in ("seed","indexed","original"):
            fresh=a.io.Request.build(stage,a.io.public_messages(public,group,stage))
            src=a.io.Request.build(stage,a.io.public_messages(projected,group,stage))
            assert fresh.key==src.key and fresh.body==src.body
            ids_ui[stage]=fresh.key
        assert published[case]["paths"]["spare_indexed"]["fees"][0]==ids_ui["seed"]
        cards=a.b.registry(public)
        authors=[cards[i]["recorded_speaker"] for i in range(len(history))]
        owners[case]=authors
        meta=origin[case]
        assert s.sha(Path(meta["source"]))==reg[len(results)]["original_file_sha256"]
        who,number=official.read_actual_data(meta["source"])
        assert who==str(upstream["mistake_agent"]) and number==str(upstream["mistake_step"])
        i=int(number)
        assert str(i)==number and 0<=i<len(history)
        results.append(dict(case=case,group=group,phase=row["phase"],events=len(history),source_blob=oid,
            all_event_fields_equal=public["history"]==history,visible_prompt_digests=ids_ui,
            native_owner_exact=authors[i]==who,locator=i,official_name=who))
    assert position==len(blobs)
    names=sorted({a for v in owners.values() for a in v}|{r["official_name"] for r in results})
    with tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
        f=Path(tmp)/"names.txt"
        f.write_bytes("".join(f"Prediction for {i}.json:\nAgent Name: {name}\nStep Number: 0\n" for i,name in enumerate(names)).encode())
        with redirect_stdout(io.StringIO()):
            parsed=official.read_predictions(str(f))
    canon={name:parsed.get(str(i)+".json",{}).get("predicted_agent") for i,name in enumerate(names)}
    for r in results:
        case,step,who=r["case"],r.pop("locator"),r.pop("official_name")
        speakers=[canon[name] for name in owners[case]]
        r["exported_owner_at_target"]=speakers[step]==who
        r["exported_owner_anywhere"]=who in speakers
        r["owner_previous_event"]=step>0 and speakers[step-1]==who
        r["owner_next_event"]=step+1<len(speakers) and speakers[step+1]==who
        r["official_actor_representable"]=canon[who]==who
        primary=published[case]["base"]
        r["reference_source_bound"]=bool(primary and canon[owners[case][primary["step"]]]==canon[primary["agent"]])
        r["reference_correct"]=grades[case]["arms"]["reference83"]["joint"]
        r["reference_step_correct"]=grades[case]["arms"]["reference83"]["step"]
    seen={}
    for group,items in [("all",results),*((team,[r for r in results if r["group"]==team]) for team in ("Hand-Crafted","Algorithm-Generated"))]:
        mismatch=[r for r in items if not r["exported_owner_at_target"]]
        seen[group]=dict(n=len(items),events=sum(r["events"] for r in items),exact_full_event_dict_trajectories=sum(r["all_event_fields_equal"] for r in items),
            native_speaker_equal=sum(r["native_owner_exact"] for r in items),same_speaker_joint_ceiling=len(items)-len(mismatch),
            differing=len(mismatch),differing_owner_present=sum(r["exported_owner_anywhere"] for r in mismatch),
            differing_adjacent=sum(r["owner_previous_event"] or r["owner_next_event"] for r in mismatch),
            differing_actor_unrepresentable=sum(not r["official_actor_representable"] for r in mismatch),
            differing_reference_step_correct=sum(r["reference_step_correct"] for r in mismatch),
            all_baseline_correct_on_owner_consistent=sum(r["reference_correct"] for r in items if r["exported_owner_at_target"]),
            baseline_predictions_bound=sum(r["reference_source_bound"] for r in items))
    return dict(passed=True,summary=seen,per_case=results,input_protocol=trial.sha(trial.OUT/"PROTOCOL.json"),
        official_scorer_sha256=pin,upstream_commit=ids.COMMIT,script_sha256=s.sha(Path(__file__)),
        interpretation="Descriptive post-score protocol audit. Exact visible speaker, text, order and public task were compared to upstream Git blobs. The ceiling applies only to mechanisms forced to output the observed speaker of their reported step. A mismatch alone cannot establish annotation error or an intended causal transfer. No new scored method is derived here.")


if __name__=="__main__":
    record=build()
    OUT.mkdir(exist_ok=True)
    dest=OUT/"SOURCE_CONTRACT.json"
    if dest.exists() and trial.load(dest)!=record:
        raise ValueError("Earlier source audit differs")
    trial.save(dest,record)
    print(record["summary"])
