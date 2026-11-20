"""Initialize from published inputs, audit the shared result, or run fresh independent requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def verify_blob(raw,expected):
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==expected


def main(args):
    release,work=args.release.resolve(),args.work.resolve()
    if release==work or work.is_relative_to(release) or release.is_relative_to(work):
        raise ValueError("Choose a separate work directory")
    run=work/("coordinate_audit" if args.stage=="check" else "new_draws")
    os.environ.update(COREX_STUDY_ROOT=str(work),COREX_PREMISE_OUT=str(run),
        COREX_MATCHED_RELEASE=str(args.matched.resolve()),COREX_WHO_KIT=str(args.kit.resolve()),
        COREX_EXTERNAL_INPUT=str(work/"masked"),COREX_ATAP=str(args.atap.resolve()))
    sys.path.insert(0,str(release/"scripts"))
    import premise_run as st
    st.s.DATA=args.dataset.resolve()
    s=st.s
    prefix="research_updates/20261120_who_shared_premise/"
    registration=s.read(release/"REGISTRATION.json")
    for filename in ("PROTOCOL.json","PROTOCOL_FROZEN.json","CASES.json"):
        value=(release/filename).read_bytes()
        verify_blob(value,registration["checked_blobs"][prefix+filename])
        s.write(run/filename,json.loads(value))
    for name in st.CODE:
        verify_blob((release/"scripts"/name).read_bytes(),registration["checked_blobs"][prefix+"scripts/"+name])
    s.write(run/"GITHUB_protocol.json",registration)
    public=s.read(st.s.KIT/"inputs/public.json")
    s.write(st.s.MASK/"inputs/public.json",{k:dict(v,reference_task_answer="") for k,v in public.items()})
    rows=s.read(st.s.KIT/"inputs/cohort.json")
    s.write(st.s.MASK/"inputs/cohort.json",rows)
    st.verify_registration()
    if args.stage=="init":
        print("All 184 masked cases, source-request digests and registered inference code verified")
        return
    if args.stage in ("live","replay"):
        if args.stage=="live" and args.settings:
            from dotenv import dotenv_values
            values=dotenv_values(args.settings.resolve(),encoding="utf-8-sig")
            assert values.get("DEEPSEEK_MODEL","deepseek-flash")=="deepseek-flash"
            assert (values.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") in (
                "https://api.deepseek.com","https://api.deepseek.com/v1")
            os.environ["DEEPSEEK_API_KEY"]=values["DEEPSEEK_API_KEY"]
        st.run(args.stage,args.workers)
        return
    import grade
    if args.stage=="check":
        receipt=s.read(release/"SEAL_RECEIPT.json")
        for name in ("FROZEN.json","training/A.json","training/B.json"):
            raw=(release/name).read_bytes()
            verify_blob(raw,receipt["checked_blobs"][prefix+name])
            s.write(run/name,json.loads(raw))
        s.write(run/"GITHUB_sealed.json",receipt)
        for name in ("PREDICTIONS.json","REPLAY_CHECK.json"):
            s.write(run/name,s.read(release/name))
        grade.run()
        from gold_exposure import compute
        compute()
        for name in ("SCORES.json","JOINT_BY_CASE.json","SOURCE_COVERAGE.json"):
            assert (run/name).read_bytes()==(release/name).read_bytes()
        print("Published case scores, contrast intervals, quote offsets and branch decisions reproduced")
    else:
        # A new reproduction seals its own predictions locally. Keep its provenance separate.
        seal=s.read(run/"FROZEN.json")
        assert seal==s.read(run/"REPLAY_CHECK.json") and seal["predictions"]==st.hash_file(run/"PREDICTIONS.json")
        by_draw=s.read(run/"PREDICTIONS.json")
        counts=grade.verify_evidence(by_draw,rows,s.read(st.s.MASK/"inputs/public.json"))
        sys.path.insert(0,str(st.s.KIT))
        from grading import grade_decisions
        scores={}
        with tempfile.TemporaryDirectory() as tmp:
            for draw,entries in by_draw.items():
                scores[draw]={}
                for name in grade.decisions(entries[0]):
                    selected={o["case"]:grade.decisions(o)[name] for o in entries}
                    loc=Path(tmp)/draw/name
                    s.write(loc/"predictions.json",[dict(case=c,decision=v) for c,v in selected.items()])
                    scores[draw][name]=grade_decisions(st.s.KIT,loc,rows,selected)["groups"]
        s.write(run/"INDEPENDENT_SCORES.json",dict(scores=scores,accounting=counts,local_seal=seal))
        print("Independent draws scored",run/"INDEPENDENT_SCORES.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("init","check","live","replay","score"))
    parser.add_argument("--release",type=Path,default=Path(__file__).resolve().parents[1])
    for name in ("work","matched","kit","atap","dataset"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--settings",type=Path)
    parser.add_argument("--workers",type=int,default=16,choices=range(1,33))
    main(parser.parse_args())
