"""Reconstruct a counterfactual request locally and search the project for an actual matching provider receipt."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

import cohort

a,s=cohort.a,cohort.s
load,save,sha=cohort.load,cohort.save,cohort.sha
OUT=s.ROOT/"runs/who_adjudication_request_recovery_20261118_01"


def files(roots,pattern):
    result=subprocess.run(["rg","--files","--hidden","--no-ignore","-g",pattern,"-g","!.git",*map(str,roots)],
                          check=True,stdout=subprocess.PIPE)
    return [Path(p.decode("utf8")) for p in result.stdout.splitlines()]


def scan():
    rows,caps=cohort.verify()
    phases=load(cohort.OUT/"PHASES.json")
    assert sha(cohort.OUT/"PHASES.json")==load(cohort.OUT/"PREDICTIONS_FROZEN.json")["PHASES.json"]
    missing={name:phase["evaluation"] for name,phase in phases.items() if phase["evaluation"]["status"]=="unobserved_request"}
    target,={v["request"] for v in missing.values()}
    case,={v["case"] for v in missing.values()}
    name="all_separate_facts_bypass"
    expected=missing[name]
    src=a.parent.parent.ProposalSources()
    bank=cohort.fixed.wire.PhysicalBytes(src)
    remaining=[]
    def copy_request(ordinal,request):
        if request.key==target:
            remaining.append(request)
        return bank(ordinal,request)
    publics={r["case"]:s.public_case(r) for r in rows}
    binding=sha(cohort.OUT/"PROTOCOL.json")
    with s.offline(),tempfile.TemporaryDirectory(dir=cohort.rules.HERE) as tmp,cohort.fixed.wire.file_boundary():
        _,_,checked=cohort.run_arm(rows,publics,copy_request,Path(tmp),caps,binding,name,cohort.conditions()[name])
    assert checked["evaluation"]==expected
    request,=remaining
    assert request.stage=="after" and request.reserve==expected["reserve"]
    raw=a.e.core.canonical(request.body).encode("utf8")
    assert sha256(raw).hexdigest()==request.key==target
    roots=[s.ROOT.parent/"ceri-research/runs",s.ROOT/"runs",s.ROOT/"received",s.ROOT/"worktrees"]
    journals=files(roots,"api.json")
    matches=[p for p in journals if target.encode() in p.read_bytes()]
    prepared=files(roots,"REQUEST.json")
    group,number=case.rsplit("-",1)
    def named(path):
        parts=tuple(p.casefold() for p in path.parts)
        return case.casefold() in parts or any(x==group.casefold() and y in (number,number+".json")
                                               for x,y in zip(parts,parts[1:]))
    scoped=[p for p in prepared if named(p)]
    exact=[]
    for file in scoped:
        source=load(file)
        if isinstance(source,dict) and isinstance(source.get("messages"),list):
            if source["messages"]==request.body["messages"] and a.io.Request.build("after",source).key==target:
                exact.append(file)
    original=next(r for r in load(cohort.REF/"PREDICTIONS.json") if r["case"]==case)
    fee,=[v for v in original["charges"] if v["stage"]=="after"]
    source,=src.index[fee["request"]].values()
    old=a.io.Request.build("after",load(source[0]/"REQUEST.json"))
    assert sha256(bank.body(old)).hexdigest()==fee["response"]
    old_fields=json.loads(old.body["messages"][1]["content"])
    new_fields=json.loads(request.body["messages"][1]["content"])
    shared=set(old_fields)&set(new_fields)
    changed=sorted(k for k in shared if old_fields[k]!=new_fields[k])
    OUT.mkdir(exist_ok=False)
    private=OUT/"local_request"
    private.mkdir()
    (private/"provider_body.json").write_bytes(raw)
    result=dict(passed=True,case=case,stage=request.stage,request=target,reserve=request.reserve,body_bytes=len(raw),
                affected=sorted(missing),source=s.ROOT.name,model=request.body["model"],max_tokens=request.body["max_tokens"],
                same_observed_prefix=checked["evaluation"]==expected,verified_prefix=expected["verified_prefix"],
                scanned_journals=len(journals),journals_containing_digest=len(matches),scanned_named_case_requests=len(scoped),
                same_case_requests_with_identical_body=len(exact),provider_index_distinct_returns=len(src.index.get(target,{})),
                scope=["ceri-research/runs","corex-rsi/runs","corex-rsi/received","corex-rsi/worktrees"],
                known_original_request=old.key,known_original_response=fee["response"],known_original_tokens=fee["tokens"],
                changed_common_payload_fields=changed,removed_payload_fields=sorted(old_fields.keys()-new_fields.keys()),
                added_payload_fields=sorted(new_fields.keys()-old_fields.keys()),
                system_instruction_changed=old.body["messages"][0]!=request.body["messages"][0],
                original_relation=(new_fields.get("reader_receipt") or {}).get("relation"),
                phase_digest=sha(cohort.OUT/"PHASES.json"),code_sha256=sha(Path(__file__)),
                new_remote_calls=0,new_cost_cny=0)
    save(OUT/"RECOVERY.json",result)
    print(result,flush=True)


if __name__=="__main__":
    scan()
