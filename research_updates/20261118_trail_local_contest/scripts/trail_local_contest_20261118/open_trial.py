"""A new nomination policy on a disjoint fixed cohort, preserving the original seven-call budget."""

import argparse
from collections import Counter
import json
import socket
from unittest.mock import patch

import inventory
import open_policy
import run_trial as base
from run_trial import CAP, HERE, ORIGINAL, PARENT, PREFIX, REGISTRY, RT, ROOT, TRANSPORT, load, save, sha, verify_origin
from score import actual_usage, compare


SEED = "outside-original16-open-nomination-20261118-v1"
RUNS = {k:ROOT/f"runs/trail_open_nomination{n}_20261118_01" for k,n in (("disjoint",24),("confirm",77),("design",16))}


def sources():
    paths = [HERE/n for n in ("open_policy.py","open_trial.py","diagnose_pool.py")]
    return {**base.code_pins(),**{p.relative_to(ROOT.parent).as_posix():sha(p) for p in paths}}


def folds():
    roster = load(REGISTRY)["cases"]
    fresh = sorted((r["case"] for r in roster if not r["pilot"]),key=lambda c:inventory.key([SEED,c]))
    result = dict(disjoint=fresh[:24],confirm=fresh[24:],design=[r["case"] for r in roster if r["pilot"]])
    assert [len(x) for x in result.values()] == [24,77,16]
    assert len(set(sum(result.values(),[]))) == 117
    return result


def prepare(fold):
    if fold != "disjoint":
        earlier = RUNS["disjoint" if fold == "confirm" else "confirm"]
        assert load(earlier/"SCORES.json")["advance"]
    cases = folds()[fold]
    parents = load(PARENT/"PREDICTIONS.json")
    original = load(ORIGINAL/"PREDICTIONS.json")
    for source in (PARENT,ORIGINAL):
        for name,h in load(source/"FROZEN.json").items():
            assert sha(source/name) == h
    assert load(PARENT/"OFFLINE_REPLAY_AUDIT.json")["passed"]
    preview = load(inventory.PREVIEW/"PREVIEW.json")
    assert sha(inventory.PREVIEW/"PREVIEW.json") == load(REGISTRY)["source_preview_sha256"]
    candidates = {r["case"]:r for r in preview["cases"]}
    cohort = {r["case"]:r for r in load(PARENT/"COHORT.json")}
    unknown = set(load(PARENT/"HISTORICAL_UNKNOWN_HASHES.json"))
    rows, requests, inputs = [], {}, {}
    for case in cases:
        orig = cohort[case]
        event_file = PARENT/orig["file"]
        assert sha(event_file) == orig["sha256"]
        events = load(event_file)
        candidate = candidates[case]
        source = inventory.PREVIEW/candidate["file"]
        assert sha(source) == candidate["request_sha256"]
        payload = json.loads(load(source)["messages"][1]["content"])
        prefix = []
        for leaf,i in PREFIX:
            origin = PARENT if (leaf,i) == ("full",1) else ORIGINAL
            rel = f"cases/{case}/{leaf}/call_{i:02d}"
            origin_receipt = verify_origin(RT,origin/rel)
            assert load(PARENT/rel/"REQUEST.json") == load(origin/rel/"REQUEST.json")
            assert load(PARENT/rel/"RESULT.json") == load(origin/rel/"RESULT.json")
            prefix.append(dict(role=leaf,index=i,origin=origin.name,hash=origin_receipt["request_hash"],
                               response=origin_receipt["files"]["WIRE_RESPONSE_1.json"],tokens=origin_receipt["logical_tokens"]))
        prefix_cost = sum(q["tokens"] for q in prefix)
        assert prefix_cost == candidate["prefix_known_tokens"]
        final_receipt = verify_origin(RT,PARENT/"cases"/case/"full/call_02")
        catalogue = json.loads(load(PARENT/"cases"/case/"shared_draft/call_00/REQUEST.json")["messages"][1]["content"])["span_catalogue"]
        floor = parents[case]["local_floor"]["prediction"]
        ref = base.floor_and_reference(case, events, payload, catalogue, floor, parents[case]["full"]["prediction"])
        ctx = open_policy.context(case,payload,catalogue)
        event_text = {v["span_id"]:v["content"] for v in events}
        for win in ctx["reader"]+ctx["extra"]+([ctx["outcome"]] if ctx["outcome"] else []):
            assert win["quote"] in event_text[win["span"]]
        inputs[case] = dict(context=ctx,floor=floor,reference=ref,collaborator=original[case]["full"]["prediction"])
        row = dict(case=case,reference_case=orig["reference_case"],events=orig["file"],events_sha256=orig["sha256"],
                   prefix=prefix,prefix_tokens=prefix_cost,reference_final=final_receipt,requests={},
                   reader_windows=len(ctx["reader"]),catalogue_windows=len(ctx["extra"]),edges=len(ctx["edges"]),
                   has_submitted_answer=ctx["outcome"] is not None)
        for arm in open_policy.ARMS:
            req = open_policy.request(ctx,arm,RT.CALIBRATION)
            RT.reject_gold(json.loads(req["messages"][1]["content"]))
            body,reserve = TRANSPORT.prepare(req)
            h = RT.digest(body)
            assert h not in unknown and prefix_cost+reserve <= CAP
            assert h not in requests or requests[h] == req
            requests[h] = req
            row["requests"][arm] = dict(hash=h,reserve=reserve)
        rows.append(row)
    out = RUNS[fold]
    out.mkdir(parents=True,exist_ok=False)
    for h,req in requests.items():
        save(out/"requests"/(h+".json"),req)
    for row in rows:
        file = out/"inputs"/(row["case"]+".json")
        save(file,inputs[row["case"]])
        row["input_sha256"] = sha(file)
    p = dict(n=len(rows),fold=fold,cases=rows,folds=folds(),selection_seed=SEED,code=sources(),
        design_basis_sha256=sha(base.RUNS["pilot"]/"pool_diagnosis/RESULT.json"),
        inputs={f.relative_to(ROOT.parent).as_posix():sha(f) for f in base.HISTORY},arms=list(open_policy.ARMS),
        logical_calls_per_task=7,common_prefix=6,per_case_token_cap=CAP,max_output=4096,read_slots=32,
        model="deepseek-flash",temperature=0,thinking="disabled",actual_new_requests=len(requests),
        primary="Official per-trace macro joint of open nomination versus previous schema-fixed reference, plus same-cohort collaborator. Secondary open versus expert-only, reader-only, and no explicit relation graph.",
        method="Last call may add up to two previously unreported pairs, each with two literal observations and a local finding. Visible sources are existing Reader windows and up to 12 verbatim slices of catalogue windows already paid for in the draft call, at most 32 total windows. The final submission is a permitted corroborator only. Existing local errors are retained; counts and false positives are evaluated.",
        controls="Same six physical prior returns and same pre-case RSI policy for every branch. Expert-only restricts output pairs to the actual expert's list. Reader-only removes additional old catalogue windows. No-graph removes the explicit hypothesis edges from the finalizer, holding source selection and observed submission fixed.",
        advance_rule="Advance from 24 disjoint tasks to 77 only with strictly higher open joint than reference, no lower joint than collaborator, positive added official hits, and no lower macro pair precision than reference. Require the same rule on the 77 before running the 16 used for design. Report all comparisons and negative results. No mid-run label access.",
        scope="24 were excluded from the 16-task design pilot by ID before outcome access for this method. The parent system had historical development exposure on all 117, so this measures conditional within-benchmark transfer, not unseen task generalization.",
        accounting="Each arm is debited the original six verified model receipts plus its final call. Identical final bodies may share a reply. Physical requests and usage are independently counted. Actual CNY requires an invoice.")
    save(out/"PROTOCOL.json",p)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})
    print(json.dumps(dict(fold=fold,n=len(cases),distinct_final_calls=len(requests),
                          supplemental_windows=sum(r["catalogue_windows"] for r in rows))))


def verify(out):
    p = load(out/"PROTOCOL.json")
    assert p["code"] == sources() and sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["folds"] == folds() and [r["case"] for r in p["cases"]] == p["folds"][p["fold"]]
    for name,h in p["inputs"].items():
        assert sha(ROOT.parent/name) == h
    for row in p["cases"]:
        file = out/"inputs"/(row["case"]+".json")
        assert sha(file) == row["input_sha256"] and sha(PARENT/row["events"]) == row["events_sha256"]
        ctx = load(file)["context"]
        for arm,spec in row["requests"].items():
            req = load(out/"requests"/(spec["hash"]+".json"))
            assert req == open_policy.request(ctx,arm,RT.CALIBRATION)
            body,reserve = TRANSPORT.prepare(req)
            assert RT.digest(body) == spec["hash"] and spec["reserve"] == reserve and row["prefix_tokens"]+reserve <= CAP
    return p


def predict(out,row):
    data = load(out/"inputs"/(row["case"]+".json"))
    events = load(PARENT/row["events"])
    result = {}
    for arm,spec in row["requests"].items():
        req = load(out/"requests"/(spec["hash"]+".json"))
        rec,raw = base.receipt(out,spec["hash"])
        pred,activity = open_policy.apply(raw,req,data["floor"],events,arm,RT.validate_native_output)
        tokens = rec["usage"]["total_tokens"]+row["prefix_tokens"]
        assert tokens <= CAP
        result[arm] = dict(prediction=pred,activity=activity,final_request=spec["hash"],tokens=tokens)
    return result


def seal(out):
    p = verify(out)
    cases = {r["case"]:predict(out,r) for r in p["cases"]}
    file = out/"PREDICTIONS.json"
    if file.exists():
        assert load(file) == cases
    else:
        save(file,cases)
    save(out/"PREDICTIONS_FROZEN.json",dict(predictions=sha(file),protocol=sha(out/"PROTOCOL.json")))
    print("sealed",len(cases),"tasks")


def score(out):
    from common import official_categories,official_functions,SCORER_BLOB
    from score_reference import aggregate
    p = verify(out)
    sealed = load(out/"PREDICTIONS_FROZEN.json")
    assert sha(out/"PREDICTIONS.json") == sealed["predictions"] and sha(out/"PROTOCOL.json") == sealed["protocol"]
    outputs = load(out/"PREDICTIONS.json")
    for row in p["cases"]:
        assert outputs[row["case"]] == predict(out,row)
    labels = base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    source = load(labels/"ACQUISITION_COMPLETE.json")
    refs = {v["case"]:v for v in source["files"]}
    norm = load(labels/"SYNTAX_NORMALIZATION.json")
    assert sha(labels/"SYNTAX_NORMALIZATION.json") == source["syntax_normalization_sha256"]
    before = (labels/(norm["case"]+".json")).read_bytes()
    after = (labels/norm["effective_relative_path"]).read_bytes()
    at = norm["deleted_byte_index"]
    assert before[at:at+1] == b"," and before[:at]+before[at+1:] == after and sha(labels/norm["effective_relative_path"]) == norm["effective_sha256"]
    funcs = official_functions(["normalize_category","calculate_metrics"])
    cats = official_categories()
    def pairs(doc):
        fields = doc.get("errors",[])
        names = [funcs["normalize_category"](f["category"],cats) for f in fields if f.get("category")]
        return set(zip((f.get("location","") for f in fields),names))
    names = ("reference","collaborator","floor",*open_policy.ARMS)
    metrics, natives, counts = ({a:[] for a in names},{a:[] for a in names},{a:Counter() for a in open_policy.ARMS})
    detail = []
    for row in p["cases"]:
        case,lc = row["case"],row["reference_case"]
        file = labels/(lc+".json")
        assert sha(file) == refs[lc]["sha256"] and base.blob(file.read_bytes()) == refs[lc]["git_blob_sha"]
        gold = load(labels/norm["effective_relative_path"] if lc == norm["case"] else file)
        true = pairs(gold)
        data = load(out/"inputs"/(case+".json"))
        item = dict(case=case,label_sha256=refs[lc]["sha256"],label_pairs=sorted(true),arms={})
        for arm in names:
            if arm in open_policy.ARMS:
                record = outputs[case][arm]
                prediction,act = record["prediction"],record["activity"]
                stats = counts[arm]
                stats.update(dict(calls=7,tokens=record["tokens"],proposed=act["proposed"],accepted=len(act["accepted"]),
                                  rejected=len(act["rejected"]),tasks_changed_from_floor=int(bool(act["accepted"]))))
                for edit in act["accepted"]:
                    correct = tuple(edit["pair"]) in true
                    stats["new_hits"] += correct
                    stats["new_false"] += not correct
                    stats["hits_outside_prior_experts"] += correct and not edit["in_prior_experts"]
                    stats["hits_from_old_catalogue"] += correct and edit["source_origin"] == "earlier_catalogue"
                more = {"activity":act}
            else:
                prediction,more = data[arm],{}
            metric = funcs["calculate_metrics"](gold,prediction,cats)
            independently = RT.native_metrics(gold,prediction)
            assert metric["joint_accuracy"] == independently["location_category_joint"] and metric["location_accuracy"] == independently["location_accuracy"]
            metrics[arm].append(metric)
            natives[arm].append(independently)
            item["arms"][arm] = dict(joint=metric["joint_accuracy"],location=metric["location_accuracy"],
                                     pair_precision=independently["pair_precision"],pairs=sorted(pairs(prediction)),**more)
        detail.append(item)
    scores = {}
    for arm in names:
        official, independent = aggregate(metrics[arm]),RT.summarize_native(natives[arm])
        scores[arm] = {k:official[k] for k in ("location_category_joint","location_accuracy","weighted_category_f1")}
        assert all(abs(v-independent[k]) < 1e-12 for k,v in scores[arm].items())
        scores[arm]["pair_precision"] = independent["pair_precision"]
    matched = {f"open_vs_{a}":compare(detail,"open",a) for a in names if a!="open"}
    matched.update({f"{a}_vs_reference":compare(detail,a,"reference") for a in open_policy.ARMS if a!="open"})
    primary = matched["open_vs_reference"]
    advance = (primary["joint_delta"]>1e-12 and matched["open_vs_collaborator"]["joint_delta"]>=-1e-12
               and primary["added_hits"]>0 and scores["open"]["pair_precision"]+1e-12>=scores["reference"]["pair_precision"])
    use = actual_usage(out,p)
    report = dict(n=p["n"],fold=p["fold"],scores=scores,paired=matched,activity={k:dict(v) for k,v in counts.items()},
                  physical={k:v for k,v in use.items() if k!="receipts"},advance=advance,
                  protocol_sha256=sealed["protocol"],predictions_sha256=sealed["predictions"],scorer_git_blob=SCORER_BLOB,
                  per_case=detail,scope=p["scope"])
    save(out/"RECEIPTS.json",use["receipts"])
    save(out/"SCORES.json",report)
    print(json.dumps({k:report[k] for k in ("n","scores","activity","advance","physical")}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","live","seal","score"))
    parser.add_argument("--fold",choices=RUNS,default="disjoint")
    args=parser.parse_args()
    out=RUNS[args.fold]
    if args.phase == "prepare":
        prepare(args.fold)
    elif args.phase == "live":
        # The prior transport has frozen semantics and accepts only request hashes from its verifier.
        with patch.object(base,"verify",verify):
            base.live(out)
    else:
        with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline replay or score")):
            {"seal":seal,"score":score}[args.phase](out)
