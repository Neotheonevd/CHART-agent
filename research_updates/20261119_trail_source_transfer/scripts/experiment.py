"""Register and dispatch new paired draws without consulting scoring labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import source_transfer as method
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"runs/trail_source_transfer117_20261119_01"
sys.path.insert(0, str(HERE.parent/"trail_indexed_20261119"))
import run_indexed as ab
from run_indexed import base, RT, HTTPConfig, configure, load, save, sha, policy, PARENT

ARMS = ("peer", "schema", "bare", "anchor")
DRAWS = ("C", "D")
PARENT_RESULT = "ef9999ffe960f4f4a3d93617365d29a5398f3ff9"


def code_pins():
    return {q.relative_to(ROOT.parent).as_posix(): sha(q) for q in (Path(__file__), Path(method.__file__), Path(policy.__file__),
             Path(ab.__file__), Path(base.__file__), base.SRC/"trail_full148_20261116/transport.py")}


def initial_intervals(case, events, old_desc):
    folder = PARENT/"cases"/case
    def payload(name):
        return json.loads(load(folder/name/"REQUEST.json")["messages"][1]["content"])
    initial = payload("shared_draft/call_00")["span_catalogue"]
    final = payload("shared_local/call_02")
    exposed = payload("full/call_00")
    process = load(folder/"shared_local/PROCESS.json")
    assert process["error"] is None
    traces = {e["span_id"]: e["content"] for e in events}
    refs = {}
    width = max(220,min(1450,57000//len(events)))
    for n in initial:
        span = n["span"]
        text = traces[span]
        for w in n["evidence"]:
            key, quote = w["id"], w["text"]
            kind = key.rsplit("_",1)[1]
            offset = 0
            if kind == "tail":
                offset = len(text)-len(quote)
            elif kind == "signal":
                matches = list(RT.SIGNAL.finditer(text))
                offset = max(0,matches[len(matches)//2].start()-width//10)
            else:
                assert kind in ("all","head")
            assert text[offset:offset+len(quote)] == quote
            refs[key] = span, offset, quote
    for r, v in zip(process["reads"], final["reader_evidence"], strict=True):
        assert (r["span"],r["quote"],r["id"]) == (v["span"],v["quote"],v["evidence_handle"])
        start, quote = r["offset"], r["quote"]
        assert traces[r["span"]][start:start+len(quote)] == quote
        refs[r["id"]] = r["span"],start,quote
    handles = {x["id"]: x["evidence_handle"] for x in final["draft"]}
    for edit in process["edits"]:
        assert edit["op"] in ("add","relabel")
        handles[edit["id"]] = edit["handle"]
    evidence = {x["evidence_handle"]: x for x in exposed["local_report_sources"]}
    floor = load(folder/"PREDICTION.json")["local_floor"]["prediction"]["errors"]
    notes = []
    for h, record, draft, (n, _) in zip(handles.values(), floor, exposed["draft"], old_desc["draft"], strict=True):
        span, start, text = refs[h]
        prior = evidence[draft["evidence_handle"]]
        assert prior["span"] == record["location"] == draft["location"] == events[n]["span_id"] == span
        assert record["evidence"] == text and prior["quote_excerpt"] == text[:400]
        assert traces[span][start:start+len(prior["quote_excerpt"])] == prior["quote_excerpt"]
        notes.append([start,start+len(prior["quote_excerpt"])])
    return notes


def prepare():
    assert not (OUT/"PROTOCOL_FROZEN.json").exists() and not (OUT/"draws").exists()
    last = ab.plan()
    shipped = load(ab.OUT/"GITHUB_results.json")
    assert shipped["revision"] == PARENT_RESULT
    manifest = load(ab.OUT/"PUBLIC_INDEX.json")
    ids = set(load(ab.OUT/"PREVIOUS_IDS_HASHED.json"))
    history = load(ab.OUT/"RECEIPTS_HASHED.json")["draws"]
    for regs in history.values():
        assert all(x["status"] == "COMPLETE" for x in regs.values())
        ids.update(x["response_id_sha"] for x in regs.values())
    notes, rows, owners = {}, [], {}
    for prev in last["cases"]:
        case = prev["case"]; desc = manifest["cases"][case]; tax = manifest["taxonomy"]
        events = load(PARENT/prev["events"])
        assert sha(PARENT/prev["events"]) == prev["events_sha256"] and RT.digest(desc) == prev["indexed_input"]
        notes[case] = initial_intervals(case,events,desc)
        specs = {}
        for mode in ARMS:
            if mode in ("peer","schema"):
                req = load(ab.OUT/"requests"/(prev["requests"][mode]["hash"]+".json"))
            else:
                req, _, _, _ = method.build(desc,notes[case],events,tax,mode == "anchor")
                RT.reject_gold(json.loads(req["messages"][1]["content"]))
            body, reserve = base.TRANSPORT.prepare(req); h = RT.digest(body)
            if mode != "anchor":
                assert prev["requests"]["indexed_no_endpoint" if mode == "bare" else mode] == dict(hash=h,reserve=reserve)
            prefix = prev["peer_prefix_tokens" if mode == "peer" else "prefix_tokens"]
            assert reserve <= 300000 and prefix + reserve <= base.CAP
            if h in owners:
                assert owners[h] == case
            owners[h] = case
            target = OUT/"requests"/(h+".json")
            if target.exists():
                assert req == load(target)
            else:
                save(target,req)
            specs[mode] = dict(hash=h,reserve=reserve)
        rows.append({**{k:prev[k] for k in ("case","reference_case","events","events_sha256","raw_blob","indexed_input","prefix_tokens","peer_prefix_tokens")},"requests":specs})
    save(OUT/"PRIOR_CITATIONS.json",notes)
    save(OUT/"PREVIOUS_IDS_HASHED.json",sorted(ids))
    smoke = min(notes,key=lambda c: RT.digest(["installed-cli-first-final",c]))
    p = dict(cases=rows,folds=last["folds"],draws=list(DRAWS),arms=list(ARMS),variants=list(method.VARIANTS),code=code_pins(),
        parent_commit=PARENT_RESULT,parent_protocol=sha(ab.OUT/"PROTOCOL.json"),public_index_sha256=last["public_index_sha256"],
        prior_citations_sha256=sha(OUT/"PRIOR_CITATIONS.json"),previous_ids=sha(OUT/"PREVIOUS_IDS_HASHED.json"),distinct=len(owners),
        physical_slots=2*len(owners),model="deepseek-flash",temperature=0,thinking="disabled",max_output_tokens=4096,
        calls_per_trajectory=7,logical_token_cap=base.CAP,portable_draw_C_bare=smoke,
        method="All four arms start from verified historical six-call prefixes and independently resample the seventh slot in C and D. The unchanged peer uses its own sixth call. Bare reissues the exact prior endpoint-free prompt. Anchor adds to each draft item a pointer to up to 400 original characters previously presented to the fifth-call specialist; offsets recovered from the selected initial or local-reader handle. Same prompt instructions and action space. No separate terminal packet. All inputs recoverable before seeing new responses, with no label, archive prediction or extra read in the working method.",
        decision="Primary anchor_full admits a new pair only if also nominated at that exact coordinate by the earlier expert, or if the tool/step directly returns the corresponding execution error. All new members of a joint group must qualify together. A contradicted incumbent needs a local citation overlapping the earlier provided excerpt by twelve nonspace characters (entire excerpt when shorter; minimum six). For misattribution the witness must itself retain or legitimately gain the same category. Challenged incumbents cannot justify each other's removal. Paired citations remain mandatory. Report one-at-a-time removals of each screen, all drops, all additions and the joint action. Bare_full tests removing the explicit previous citation; preserve original no-drop fallback for malformed/uncertain responses.",
        primary="For each of C,D and both full117 and prespecified77, compare anchor_full with freshly rerun schema AND peer. Require strictly better native macro joint and nondecreasing native macro pair precision against each for primary promotion. Independently report direct replication of the preselected prior bare_open under the same criterion. New aggregate false-positive burden must be reported even if macro precision improves. All tasks development-exposed; no unseen generalization. Secondary symmetric Sauron-style source mapping only after native predictions are frozen.",
        accounting="Share exact duplicate bodies only within a draw. Never reuse earlier draws. Hash service IDs against A/B and past reference draws. A previous unresolved request is not resent; retain its reservation and use the known draft. One preselected C bare slot will run through the released portable executable with raw official GAIA input; its genuine response is imported once into the study. No additional billing for that verification. Record measured tokens and leave unattested currency amounts empty.")
    save(OUT/"PROTOCOL.json",p); save(OUT/"PROTOCOL_FROZEN.json",{"sha256":sha(OUT/"PROTOCOL.json")})
    print("registered", len(rows), "traces", sum(map(len,notes.values())), "prior citations", p["physical_slots"], "physical slots",flush=True)


def plan():
    p=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json") == load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and code_pins() == p["code"]
    assert sha(OUT/"PRIOR_CITATIONS.json") == p["prior_citations_sha256"] and sha(ab.OUT/"PUBLIC_INDEX.json") == p["public_index_sha256"]
    assert sha(OUT/"PREVIOUS_IDS_HASHED.json") == p["previous_ids"]
    return p


def folder(d,h):
    return OUT/"draws"/d/"network"/h


def read_slot(d,h):
    dest = folder(d,h)
    if (dest/"SKIPPED.json").exists():
        assert d == "D" and not (dest/"api.json").exists() and read_slot("C",h)[0]["status"] != "COMPLETE"
        return {"status":"NOT_SENT_PRIOR_UNRESOLVED","reserved_tokens":0},{}
    rec, = load(dest/"api.json")["receipts"]
    assert rec["request_hash"] == h and not rec["automatic_retry"]
    if rec["status"] == "COMPLETE":
        return base.receipt(OUT/"draws"/d,h)
    assert rec["status"] in ("UNKNOWN","IN_FLIGHT","REJECTED_INPUT_LIMIT")
    return rec,{}


def portable_first(p):
    case = p["portable_draw_C_bare"]
    row = next(r for r in p["cases"] if r["case"] == case)
    h = row["requests"]["bare"]["hash"]
    area = OUT/"portable_C"
    entry = ab.OUT/"release_download/scripts/portable.py"
    pins = load(ab.OUT/"GITHUB_results.json")["checked_blobs"]
    for name in ("portable.py","indexed_policy.py","location_protocol.py","transport.py"):
        assert base.blob((entry.parent/name).read_bytes()) == pins["research_updates/20261119_trail_indexed/scripts/"+name]
    subprocess.run([sys.executable,"-I","-S","-B","-X","utf8",str(entry),"fresh","--traces",str(ab.old.DATA/"benchmarking/data/GAIA"),
                    "--case",case,"--arm","indexed_no_endpoint","--out",str(area)],check=True)
    source=area/case; dest=folder("C",h); dest.mkdir(parents=True,exist_ok=True)
    files=sorted(source.iterdir(),key=lambda f:f.name=="api.json")
    for f in files:
        if not f.is_file():
            continue
        if (dest/f.name).exists():
            assert sha(dest/f.name)==sha(f)
        else:
            shutil.copyfile(f,dest/f.name)
    rec,_=read_slot("C",h)
    save(OUT/"PORTABLE_SLOT.json",dict(case=case,hash=h,status=rec["status"],source_commit=p["parent_commit"],
         response=rec.get("response_sha256"),predictions=sha(area/"PREDICTIONS.json"), count_in_draw_C_once=True))


def live(workers):
    p=plan(); os.environ["COREX_ENV_FILE"]=str(ROOT/".env"); configure()
    portable_first(p)
    jobs={s["hash"]:s["reserve"] for r in p["cases"] for s in r["requests"].values()}
    def dispatch(draw,h):
        dest=folder(draw,h)
        if not (dest/"api.json").exists() and not (dest/"SKIPPED.json").exists():
            if draw=="D" and read_slot("C",h)[0]["status"]!="COMPLETE":
                save(dest/"SKIPPED.json",{"previous_unresolved":h})
            else:
                req=load(OUT/"requests"/(h+".json"));body,reserve=base.TRANSPORT.prepare(req)
                assert RT.digest(body)==h and reserve==jobs[h]
                client=RT.HTTPDiagnosisProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=reserve,max_output_tokens=4096,
                    timeout_seconds=120,journal_path=str(dest/"api.json"),retain_response_body=True))
                try:
                    client.generate(req)
                except (ValueError,RuntimeError):
                    read_slot(draw,h)
        return read_slot(draw,h)[0]["status"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for d in DRAWS:
            seq=sorted(jobs,key=lambda h:RT.digest([d,"source-transfer",h]))
            todo=[h for h in seq if not (folder(d,h)/"api.json").exists() and not (folder(d,h)/"SKIPPED.json").exists()]
            for pos in range(0,len(todo),workers):
                chunk=todo[pos:pos+workers];status=list(pool.map(lambda h:dispatch(d,h),chunk))
                print(d,pos+len(chunk)+len(jobs)-len(todo),"/",len(seq),dict(Counter(status)),flush=True)
                if len(chunk)>=3 and all(s not in ("COMPLETE","NOT_SENT_PRIOR_UNRESOLVED") for s in status):
                    raise RuntimeError("Service failure for a whole block; stop dispatch")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("prepare","live"));cli.add_argument("--workers",type=int,default=16,choices=range(1,25))
    args=cli.parse_args()
    if args.stage=="prepare": prepare()
    else: live(args.workers)
