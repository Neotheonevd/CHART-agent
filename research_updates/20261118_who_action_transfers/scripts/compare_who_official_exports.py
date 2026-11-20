"""Pair two group-specific official Who&When prediction files with a frozen CoREx run."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_dynamic_wire_20261118")))
import wire_study as s
sys.path.insert(0,str(s.e.HERE.parent/"who_observed_requirements_20261118"))
import score as official

GROUPS=("Algorithm-Generated","Hand-Crafted")
HEADER=re.compile(r"^[ \t]*Prediction for ([^:\r\n]+\.json):",re.M)


def identity(rows):
    return [{"group":r["group"],"filename":r["filename"],"public_content_sha256":s.e.core.digest(s.public_case(r))}
            for r in sorted(rows,key=lambda v:(v["group"],v["filename"]))]


def check_identity(expected,actual):
    def normalized(items):
        pairs={(v["group"],v["filename"]):v["public_content_sha256"] for v in items}
        if len(pairs)!=len(items):
            raise ValueError("Duplicate case in cohort identity")
        return pairs
    if normalized(expected)!=normalized(actual):
        raise ValueError("The supplied public cohort differs in case membership or trajectory contents")


def decode(parser,files,rows):
    if set(files)!=set(GROUPS):
        raise ValueError("Provide the separate Algorithm-Generated and Hand-Crafted exports")
    decoded={}
    summaries={}
    for group,path in files.items():
        raw=path.read_text(encoding="utf-8-sig")
        announced=[name.strip() for name in HEADER.findall(raw)]
        expected={r["filename"] for r in rows if r["group"]==group}
        if len(announced)!=len(set(announced)) or not set(announced)<=expected:
            raise ValueError("Duplicate or unknown case header in "+group)
        if raw.strip() and not announced:
            raise ValueError("Nonempty file with no official case headers in "+group)
        with redirect_stdout(StringIO()):
            values=parser.read_predictions(str(path))
        if not set(values)<=set(announced):
            raise ValueError("Official parser found an unannounced prediction in "+group)
        for key in expected:
            decoded[group,key]=(values.get(key,{}),key in announced)
        summaries[group]=dict(sha256=s.sha(path),n=len(expected),headers=len(announced),parsed=len(values),
            unparsed=len(set(announced)-set(values)),absent=len(expected-set(announced)))
    return decoded,summaries


def compare(files,candidate_run,arm,cohort_manifest=None):
    rows=s.verify()
    ident=identity(rows)
    if cohort_manifest is not None:
        check_identity(ident,cohort_manifest)
    done,audited,scores,pred=(s.load(candidate_run/n) for n in ("DONE.json","AUDIT.json","SCORES.json","PREDICTIONS.json"))
    if not (done["passed"] and audited["passed"] and scores["passed"] and done["score_sha256"]==s.sha(candidate_run/"SCORES.json")
            and scores["audit_sha256"]==done["audit_sha256"]==s.sha(candidate_run/"AUDIT.json")
            and audited["predictions_sha256"]==scores["predictions_sha256"]==s.sha(candidate_run/"PREDICTIONS.json")
            and all(s.sha(candidate_run/n)==v for n,v in s.load(candidate_run/"PREDICTIONS_FROZEN.json").items())):
        raise ValueError("Candidate run does not match its frozen evaluations")
    parser,checksum=official.parser()
    if checksum!=scores["official_scorer_sha256"]:
        raise ValueError("Candidate scorer differs from the official scorer")
    inbound,coverage=decode(parser,files,rows)
    sources={v["case"]:v for v in s.load(s.b.B.FACTS/"COHORT.json")}
    original={v["case"]:v["arms"][arm] for v in scores["per_case"]}
    with tempfile.TemporaryDirectory(dir=s.ROOT) as tmp:
        exported=official.exported(parser,Path(tmp),"candidate",rows,{v["case"]:v["arms"][arm]["decision"] for v in pred})
    observations=[]
    for row,rec in zip(rows,pred,strict=True):
        cid=row["case"]
        if rec["case"]!=cid or s.sha(sources[cid]["source"])!=sources[cid]["source_sha256"]:
            raise ValueError("Candidate input or case order did not match")
        truth=parser.read_actual_data(sources[cid]["source"])
        incoming,present=inbound[row["group"],row["filename"]]
        out={}
        for name,v in (("candidate",exported[cid]),("incoming",incoming)):
            actor,step=v.get("predicted_agent")==truth[0],v.get("predicted_step")==truth[1]
            out[name]=dict(actor=actor,step=step,joint=actor and step)
        assert all(out["candidate"][k]==original[cid][k] for k in ("actor","step","joint"))
        observations.append(dict(case=cid,group=row["group"],arms=out,declared=present,parsed=bool(incoming)))
    groups={}
    for group in ("all",*GROUPS):
        selected=[v for v in observations if group=="all" or v["group"]==group]
        groups[group]=dict(n=len(selected),counts={a:{k:sum(v["arms"][a][k] for v in selected) for k in ("actor","step","joint")}
                                                for a in ("candidate","incoming")},paired=official.pairs(selected,"candidate","incoming"))
    return dict(n=len(rows),candidate_arm=arm,candidate_predictions_sha256=audited["predictions_sha256"],
        official_scorer_sha256=checksum,cohort_identity_sha256=s.e.core.digest(ident),
        public_identity="supplied_and_matched" if cohort_manifest is not None else "not_supplied",
        protocol_and_resource_equivalence="not_attested_by_prediction_files",files=coverage,groups=groups,per_case=observations)


def write_new(path,data):
    with path.open("x",encoding="utf8",newline="\n") as out:
        json.dump(data,out,ensure_ascii=False,indent=2)
        out.write("\n")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    ident=sub.add_parser("cohort")
    ident.add_argument("--out",type=Path,required=True)
    subcompare=sub.add_parser("compare")
    for flag in ("ag","hc","out"):
        subcompare.add_argument("--"+flag,type=Path,required=True)
    subcompare.add_argument("--cohort",type=Path)
    subcompare.add_argument("--candidate-run",type=Path,default=s.OUT)
    subcompare.add_argument("--candidate-arm",default="retained80")
    args=cli.parse_args()
    with s.offline():
        if args.action=="cohort":
            data=identity(s.verify())
        else:
            data=compare(dict(zip(GROUPS,(args.ag,args.hc))),args.candidate_run,args.candidate_arm,
                         s.load(args.cohort) if args.cohort else None)
        write_new(args.out,data)


if __name__=="__main__":
    main()
