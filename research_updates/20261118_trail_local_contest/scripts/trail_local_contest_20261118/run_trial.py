"""Freeze exact final-call interventions, obtain genuine DeepSeek responses, and seal outputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import inventory
import policy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT.parent / "ceri-research"
SRC = RESEARCH / "src"
PARENT = RESEARCH / "runs/trail_pair_schema117_20261117_01"
ORIGINAL = RESEARCH / "runs/trail_collaborator117_20261117_01"
REGISTRY = inventory.OUT / "MANIFEST.json"
PREFIX = (("shared_draft",0),("shared_local",0),("shared_local",1),("shared_local",2),("full",0),("full",1))
CAP = 360_000
sys.path[:0] = [str(SRC / "trail_collaborator117_20261117"), str(SRC / "trail_bound_source117_20261117")]
from pair_schema_candidate import build_fixed
from runtime import HTTPConfig, blob, configure, load, save, sha
from study_bound import verify_origin

RT = build_fixed()
TRANSPORT = RT.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096))
RUNS = {"pilot":ROOT / "runs/trail_local_contest16_20261118_01",
        "remaining":ROOT / "runs/trail_local_contest101_20261118_01"}
HISTORY = (REGISTRY, inventory.PREVIEW / "PREVIEW.json", PARENT / "FROZEN.json",
           PARENT / "COHORT.json", PARENT / "PREDICTIONS.json", PARENT / "OFFLINE_REPLAY_AUDIT.json",
           PARENT / "HISTORICAL_UNKNOWN_HASHES.json", ORIGINAL / "PREDICTIONS.json")


def code_pins():
    files = [HERE / n for n in ("inventory.py","policy.py","run_trial.py","score.py")]
    files += [SRC / "trail_bound_source117_20261117/study_bound.py",
              SRC / "trail_collaborator117_20261117/runtime.py", SRC / "trail_collaborator117_20261117/pair_schema_candidate.py",
              SRC / "trail_full148_20261116/common.py", SRC / "trail_full148_20261116/transport.py",
              SRC / "trail_full148_20261116/score_reference.py"]
    return {f.relative_to(ROOT.parent).as_posix():sha(f) for f in files}


def floor_and_reference(case, events, payload, catalogue, floor, reference):
    draft = payload["draft"]
    assert [(d["location"],d["category"]) for d in draft] == [(e["location"],e["category"]) for e in floor["errors"]]
    base = {w["id"]:(entry["span"],w["text"]) for entry in catalogue for w in entry["evidence"]}
    for d,e in zip(draft, floor["errors"], strict=True):
        base[d["evidence_handle"]] = (e["location"],e["evidence"])
    reads = load(PARENT/"cases"/case/"full/PROCESS.json")["reads"]
    q = {v["id"]:v for v in reads}
    bound = {**base, **{v["id"]:(v["span"],v["quote"]) for v in reads}}
    raw = load(PARENT/"cases"/case/"full/call_02/RESULT.json")
    edits = []
    for edit in raw["edits"][:RT.MAX_RECORDS]:
        if not isinstance(edit, dict):
            continue
        handle = edit.get("evidence_handle")
        source = base.get(handle) if isinstance(handle,str) else None
        substitute = next((v["id"] for v in reads if source and source[0] == v["span"] and source[1] in v["quote"]), None)
        edits.append(dict(edit,evidence_handle=substitute or handle))
    records, _ = RT.update_draft(draft, {"edits":edits}, q, additions_only=True)
    restored = RT.native(records, bound, events)
    assert restored == reference and RT.native(draft, base, events) == floor
    return restored


def prepare(fold):
    out = RUNS[fold]
    if fold == "remaining":
        decision = load(RUNS["pilot"]/"SCORES.json")
        assert decision["expand"] and decision["n"] == 16
    registry = load(REGISTRY)
    preview = load(inventory.PREVIEW/"PREVIEW.json")
    assert registry["code_sha256"] == sha(HERE/"inventory.py")
    assert registry["source_preview_sha256"] == sha(inventory.PREVIEW/"PREVIEW.json") == load(inventory.PREVIEW/"PREVIEW_FROZEN.json")["sha256"]
    for name,h in load(PARENT/"FROZEN.json").items():
        assert sha(PARENT/name) == h
    assert load(PARENT/"OFFLINE_REPLAY_AUDIT.json")["passed"]
    for name,h in load(ORIGINAL/"FROZEN.json").items():
        assert sha(ORIGINAL/name) == h
    frozen = load(PARENT/"PREDICTIONS.json")
    collaborator = load(ORIGINAL/"PREDICTIONS.json")
    cohort = {r["case"]:r for r in load(PARENT/"COHORT.json")}
    pre = {r["case"]:r for r in preview["cases"]}
    unknown = set(load(PARENT/"HISTORICAL_UNKNOWN_HASHES.json"))
    selected = {r["case"]:r for r in registry["cases"] if r["pilot"] == (fold == "pilot")}
    assert len(selected) == (16 if fold == "pilot" else 101)
    ids = preview["pilot_cases"] if fold == "pilot" else [r["case"] for r in registry["cases"] if not r["pilot"]]
    assert set(ids) == set(selected)
    rows, requests, bundles = [], {}, {}
    for case in ids:
        item, orig = selected[case], cohort[case]
        event_file = PARENT/orig["file"]
        assert sha(event_file) == orig["sha256"]
        events = load(event_file)
        folder = PARENT/"cases"/case
        frozen_source = inventory.PREVIEW/pre[case]["file"]
        assert sha(frozen_source) == item["request_sha256"]
        payload = json.loads(load(frozen_source)["messages"][1]["content"])
        final_context = json.loads(load(folder/"full/call_02/REQUEST.json")["messages"][1]["content"])
        stripped = deepcopy(payload)
        for r in stripped["reader_evidence"]:
            r.pop("source_field_spans")
            r.pop("source_kind")
        assert final_context == stripped
        prefix = []
        for leaf, i in PREFIX:
            rel = Path("cases")/case/leaf/f"call_{i:02d}"
            origin = PARENT if (leaf,i) == ("full",1) else ORIGINAL
            v = verify_origin(RT,origin/rel)
            assert load(PARENT/rel/"REQUEST.json") == load(origin/rel/"REQUEST.json")
            assert load(PARENT/rel/"RESULT.json") == load(origin/rel/"RESULT.json")
            prefix.append(dict(role=leaf, index=i, origin=origin.name, request=v["request_hash"],
                               response=v["files"]["WIRE_RESPONSE_1.json"], tokens=v["logical_tokens"]))
        prefix_tokens = sum(q["tokens"] for q in prefix)
        assert prefix_tokens == pre[case]["prefix_known_tokens"]
        final_receipt = verify_origin(RT,folder/"full/call_02")
        catalogue = json.loads(load(folder/"shared_draft/call_00/REQUEST.json")["messages"][1]["content"])["span_catalogue"]
        floor = frozen[case]["local_floor"]["prediction"]
        ref = floor_and_reference(case,events,payload,catalogue,floor,frozen[case]["full"]["prediction"])
        bundle = dict(floor=floor, reference=ref, collaborator=collaborator[case]["full"]["prediction"])
        row = dict(case=case, reference_case=orig["reference_case"], events=orig["file"], events_sha256=sha(event_file),
                   prefix=prefix, prefix_tokens=prefix_tokens, upstream_final=final_receipt, eligible=bool(item["selected"]),
                   operation=item["selected"]["operation"] if item["selected"] else None,
                   terminal_visible=False, requests={})
        if item["selected"]:
            ctx = policy.context(case,item["selected"],payload,catalogue)
            for obs in ctx["readings"]:
                node, = (e for e in events if e["span_id"] == obs["span"])
                assert obs["quote"] in node["content"]
            # Every permitted verdict can produce a real valid edit, including a one-source relocation.
            assert len(policy.apply(floor,ctx,{"action":"both"},events,catalogue,RT.validate_native_output)["errors"]) == len(floor["errors"])+1
            assert len(policy.apply(floor,ctx,{"action":"replace"},events,catalogue,RT.validate_native_output)["errors"]) == len(floor["errors"])
            bundle.update(context=ctx,catalogue=catalogue)
            row["terminal_visible"] = ctx["outcome"] is not None
            for mode in policy.MODES:
                req = policy.request(ctx,mode)
                body, reserve = TRANSPORT.prepare(req)
                RT.reject_gold(json.loads(req["messages"][1]["content"]))
                h = RT.digest(body)
                assert h not in unknown and reserve+prefix_tokens <= CAP
                if h in requests:
                    assert requests[h] == req
                requests[h] = req
                row["requests"][mode] = dict(hash=h, reserve=reserve)
            assert len({r["hash"] for r in row["requests"].values()}) == (4 if row["terminal_visible"] else 3)
        else:
            assert final_receipt["logical_tokens"]+prefix_tokens <= CAP
        bundles[case] = bundle
        rows.append(row)
    out.mkdir(parents=True,exist_ok=False)
    for h, req in requests.items():
        save(out/"requests"/(h+".json"), req)
    for row in rows:
        name = "inputs/"+row["case"]+".json"
        save(out/name,bundles[row["case"]])
        row["input_sha256"] = sha(out/name)
    protocol = dict(fold=fold,n=len(rows),arms=list(policy.MODES),model="deepseek-flash",temperature=0,thinking="disabled",
        output_tokens=4096,logical_calls_per_task=7,logical_token_cap=CAP,prior_calls=6,reader_slots=32,
        pilot_selection_seed=preview["selection_seed"],actual_new_requests=len(requests),cases=rows,
        code=code_pins(),history={f.relative_to(ROOT.parent).as_posix():sha(f) for f in HISTORY},
        primary="Official mean per-trajectory joint recall over every scheduled task. Compare full versus frozen schema-fixed parent. Original collaborator and pre-final floor are also scored.",
        comparisons="Full versus removal of one direct endpoint observation, explicit causal competition, or independent submitted-answer observation. All share the same nominated pair, A/B ordering, response schema, action space and caps. An identical final body shares its real response. Ineligible tasks use the original verified final call. The previously observed submitted value is not a target answer.",
        actions="One preselected draft record may be replaced by its specialist rival or both retained. Each binary verdict needs a literal visible citation. Uncertain/invalid verdicts keep the pre-final report. New records use the rival's original authorized evidence. Log citations and pair changes separately.",
        diagnosis="After all predictions are sealed, enumerate keep, replace and retain-both for every registered contest. Count genuinely correct incumbents and challengers and compute the best possible macro joint in this fixed action space. This is an oracle coverage diagnostic, not a model score.",
        expansion="Proceed to all other 101 only if full improves mean joint over parent, loses zero prior correct pairs, has no lower weighted F1 or mean pair precision than parent, and is at least tied on joint with each of the three ablations. Remaining tasks and alternative nominations already fixed. Report all four arms even if component benefit is absent.",
        exposure="Previously development-exposed GAIA tasks. The six-call prefix and earlier RSI policy are held fixed per task. One conditional last-call assay, with no learning updates.",
        accounting="Each arm pays for six frozen prefix calls plus one final. Report new DeepSeek receipts separately from logical use, including reused finals. No automatic resends of uncertain requests; bounded four workers.", actual_cny=None)
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})
    print(json.dumps(dict(fold=fold,n=len(rows),eligible=sum(r["eligible"] for r in rows),
                          terminal=sum(r["terminal_visible"] for r in rows),new_calls=len(requests))))


def verify(out):
    p = load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"] and p["code"] == code_pins()
    for name,h in p["history"].items():
        assert sha(ROOT.parent/name) == h
    for row in p["cases"]:
        assert sha(PARENT/row["events"]) == row["events_sha256"]
        path = out/"inputs"/(row["case"]+".json")
        assert sha(path) == row["input_sha256"]
        if row["eligible"]:
            ctx = load(path)["context"]
            for mode,spec in row["requests"].items():
                req = load(out/"requests"/(spec["hash"]+".json"))
                assert policy.request(ctx,mode) == req
                body,reserve = TRANSPORT.prepare(req)
                assert RT.digest(body) == spec["hash"] and reserve == spec["reserve"]
    return p


def receipt(out,h):
    folder = out/"network"/h
    rec, = load(folder/"api.json")["receipts"]
    assert rec["status"] == "COMPLETE" and not rec["automatic_retry"] and not rec.get("budget_overrun")
    wire = folder/rec["wire_response_file"]
    envelope = load(wire)
    assert sha(wire) == rec["response_sha256"] and rec["request_hash"] == h
    assert envelope["id"] == rec["response_id"] and envelope["model"] == rec["response_model"] == "deepseek-flash"
    assert not rec["usage_detail_issues"] and envelope["usage"]["total_tokens"] == rec["usage"]["total_tokens"]
    try:
        value = json.loads(envelope["choices"][0]["message"]["content"])
    except (ValueError,TypeError):
        value = None
    if rec.get("output_valid") is False:
        assert not isinstance(value, dict)
        return rec, {}
    assert isinstance(value,dict) and RT.digest(value) == rec["parsed_response_hash"]
    return rec, value


def live(out):
    p = verify(out)
    configure()
    os.environ["DEEPSEEK_MODEL"] = "deepseek-flash"
    hashes = list(dict.fromkeys(spec["hash"] for row in p["cases"] for spec in row["requests"].values()))
    assert len(hashes) == p["actual_new_requests"]
    def send(h):
        folder = out/"network"/h
        if (folder/"api.json").exists():
            receipt(out,h)
            return
        folder.mkdir(parents=True,exist_ok=True)
        req = load(out/"requests"/(h+".json"))
        body, reserve = TRANSPORT.prepare(req)
        assert RT.digest(body) == h
        provider = RT.HTTPDiagnosisProvider(HTTPConfig(dry_run=False,max_calls=1,max_output_tokens=4096,
            max_total_tokens=reserve,timeout_seconds=120,journal_path=str(folder/"api.json"),retain_response_body=True))
        try:
            provider.generate(req)
        except ValueError:
            record, = load(folder/"api.json")["receipts"]
            if record["status"] != "COMPLETE" or record.get("output_valid") is not False:
                raise
        receipt(out,h)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(hashes),4):
            list(pool.map(send, hashes[start:start+4]))
            print("verified responses", min(start+4,len(hashes)), "/", len(hashes), flush=True)


def reconstruct(out, row):
    bundle = load(out/"inputs"/(row["case"]+".json"))
    events = load(PARENT/row["events"])
    records = {}
    for mode in policy.MODES:
        if row["eligible"]:
            spec = row["requests"][mode]
            rec, value = receipt(out,spec["hash"])
            req = load(out/"requests"/(spec["hash"]+".json"))
            decision = policy.decide(value,req,bundle["context"]["incumbent_letter"])
            pred = policy.apply(bundle["floor"],bundle["context"],decision,events,bundle["catalogue"],RT.validate_native_output)
            tokens = rec["usage"]["total_tokens"]
            final_hash = spec["hash"]
        else:
            decision = dict(action="unchanged",status="no_contest",findings={})
            pred, tokens = bundle["reference"], row["upstream_final"]["logical_tokens"]
            final_hash = row["upstream_final"]["request_hash"]
        assert tokens+row["prefix_tokens"] <= CAP
        records[mode] = dict(prediction=pred,decision=decision,final_request=final_hash,calls=7,tokens=tokens+row["prefix_tokens"])
    return records


def seal(out):
    p = verify(out)
    with patch.object(socket.socket,"connect",side_effect=AssertionError("offline freeze")):
        cases = {r["case"]:reconstruct(out,r) for r in p["cases"]}
    path = out/"PREDICTIONS.json"
    if path.exists():
        assert load(path) == cases
    else:
        save(path,cases)
    save(out/"PREDICTIONS_FROZEN.json",dict(predictions=sha(path),protocol=sha(out/"PROTOCOL.json")))
    print("sealed",len(cases),"cases")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","live","seal"))
    parser.add_argument("--fold",choices=RUNS,default="pilot")
    args=parser.parse_args()
    if args.phase == "prepare":
        prepare(args.fold)
    else:
        {"live":live,"seal":seal}[args.phase](RUNS[args.fold])
