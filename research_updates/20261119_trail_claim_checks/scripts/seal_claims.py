"""Rebind every decision to the original public trace and seal before scoring."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import claim_run as run
import claims
from portable_claims import build_request, decisions_for, peer_from_trace
from seal_transfer import meter_record
from seal import native_pairs, validate_indexed


def save_once(name, value):
    path = run.OUT / name
    if path.exists():
        assert run.load(path) == json.loads(json.dumps(value)), name
    else:
        run.save(path,value)


def peer_trace(case, events, categories, answer):
    folder = run.ab.ORIGINAL / "cases" / case
    raw = run.load(folder / "full/call_02/REQUEST.json")
    p = json.loads(raw["messages"][1]["content"])
    catalogue = json.loads(run.load(folder / "shared_draft/call_00/REQUEST.json")["messages"][1]["content"])["span_catalogue"]
    aliases = {q["id"]:(n["span"],q["text"]) for n in catalogue for q in n["evidence"]}
    floor = run.load(folder / "PREDICTION.json")["local_floor"]["prediction"]
    for item, err in zip(p["draft"],floor["errors"],strict=True):
        aliases[item["evidence_handle"]] = (err["location"],err["evidence"])
    reads = run.load(folder / "full/PROCESS.json")["reads"]
    by_handle = {r["id"]:r for r in reads}
    witness_ids = {r["id"]:i for i,r in enumerate(reads)}
    for item in reads:
        key = item.get("paired_with")
        if isinstance(key,str) and key not in witness_ids:
            witness_ids[key] = len(witness_ids)
    nodes = {v["span_id"]:i for i,v in enumerate(events)}
    edits = []
    for edit in run.RT.entries(answer,"edits")[:run.RT.MAX_RECORDS]:
        if not isinstance(edit,dict):
            continue
        h = edit.get("evidence_handle")
        bound = aliases.get(h) if isinstance(h,str) else None
        if bound:
            h = next((r["id"] for r in reads if bound[0] == r["span"] and bound[1] in r["quote"]),h)
        r = by_handle.get(h) if isinstance(h,str) else None
        source = None
        if r is not None:
            n, pos, quote = nodes[r["span"]],r["offset"],r["quote"]
            assert events[n]["content"][pos:pos+len(quote)] == quote
            source = dict(node=n,start=pos,end=pos+len(quote),quote_sha256=hashlib.sha256(quote.encode()).hexdigest(),
                          required_witness=witness_ids.get(r.get("paired_with")))
        location, witness, category = (edit.get(k) for k in ("location","relation_witness","category"))
        edits.append(dict(add=edit.get("op")=="add",reason_present=isinstance(edit.get("reason"),str) and bool(edit["reason"].strip()),
            read=source,category=categories.index(category) if category in categories else None,
            reported_node=nodes.get(location) if isinstance(location,str) else None,
            provided_witness=witness_ids.get(witness,-1) if isinstance(witness,str) else -1))
    return dict(capacity=run.RT.MAX_RECORDS, edits=edits)


def seal():
    p = run.plan()
    _, index, notes = run.source()
    for name, value in (("PUBLIC_INDEX.json",index),("PRIOR_CITATIONS.json",notes)):
        # Preserve the byte representation of the earlier public release.
        src, target = run.SOURCE/name, run.OUT/name
        if target.exists():
            assert target.read_bytes() == src.read_bytes()
        else:
            target.write_bytes(src.read_bytes())
    old = set(run.load(run.OUT / "PAST_IDS_HASHED.json"))
    unique_ids, known = set(), Counter()
    accounting = {d:{} for d in run.DRAWS}
    predictions, activity, verdicts = {}, {}, {}
    tally = Counter()
    for row in p["cases"]:
        case = row["case"]
        indexed, ev = run.util.raw_case(run.ab.old.DATA/"benchmarking/data/GAIA",row,index)
        events = run.load(run.previous.PARENT / row["events"])
        assert run.sha(run.previous.PARENT / row["events"]) == row["events_sha256"]
        assert ev == [{k:r[k] for k in ("span_id","name","content")} for r in events]
        tax = index["taxonomy"]
        floor = run.load(run.ab.old.OUT / "inputs" / (case+".json"))["floor"]
        predictions[case] = {"draft":native_pairs(floor)}
        activity[case], verdicts[case] = {}, {}
        for d in run.DRAWS:
            ps, actions, coordinates = {}, {}, {}
            for mode in run.ARMS:
                h = row["requests"][mode]["hash"]
                raw, rec = run.outcome(d,h)
                if rec["status"] != "NOT_SENT_AFTER_UNKNOWN":
                    assert rec["request_hash"] == h and rec["model"] == p["model"]
                    assert rec["dry_run"] is False and rec["automatic_retry"] is False
                    assert rec["reserved_tokens"] == row["requests"][mode]["reserve"]
                    if rec["status"] == "COMPLETE":
                        assert rec["http_status"] == 200
                if h not in accounting[d]:
                    accounting[d][h] = meter_record(rec,raw,old,unique_ids,known)
                bill = accounting[d][h]
                total = row["peer_prefix_tokens" if mode == "peer" else "prefix_tokens"] + bill["tokens"]
                assert total + bill["unreported_reserve"] <= p["logical_token_cap"]
                metered = dict(status=bill["status"], last_tokens=bill["tokens"], logical_total=total,
                               reserved_unreported=bill["unreported_reserve"])
                if mode=="peer":
                    req, baseline, baseline_floor = run.ab.archived(run.ab.ORIGINAL,case,events,raw)
                    assert run.RT.digest(run.base.TRANSPORT.prepare(req)[0]) == h and native_pairs(baseline_floor) == native_pairs(floor)
                    projection = peer_trace(case,ev,tax["categories"],raw)
                    assert peer_from_trace(projection,indexed,ev,tax["categories"]) == native_pairs(baseline)
                    coordinates["peer"] = projection
                    ps["peer"], actions["peer"] = native_pairs(baseline), metered
                else:
                    _,body,_,atoms = build_request(indexed,notes[case],ev,tax,mode,row)
                    assert run.RT.digest(body)==h
                    clean = claims.public_answer(raw,tax["categories"])
                    coordinates[mode] = clean
                    for name,decoder in decisions_for(mode):
                        out, applied, filters = claims.decide(indexed,notes[case],ev,tax,raw,mode,decoder)
                        assert (out,applied,filters)==claims.decide(indexed,notes[case],ev,tax,clean,mode,decoder)
                        validate_indexed(out,applied,floor,atoms,events)
                        ps[name], actions[name] = out, dict(**metered, actions=applied,filters=filters)
                        tally["decoded"] += 1
                tally["verified_logical_final_slots"] += 1
            predictions[case][d], activity[case][d], verdicts[case][d] = ps, actions, coordinates
    statuses = Counter(v["status"] for entries in accounting.values() for v in entries.values())
    assert sum(statuses.values()) == len(run.DRAWS) * p["physical_per_draw"]
    for d, entries in accounting.items():
        folders = {f.name for f in (run.OUT/"draws"/d).iterdir() if f.is_dir()}
        assert folders == set(entries)
    assert len(unique_ids)==statuses["COMPLETE"] and known["prompt_tokens"]+known["completion_tokens"]==known["total_tokens"]
    save_once("PREDICTIONS.json",predictions)
    save_once("ACTIVITY.json",activity)
    save_once("VERDICTS.json",verdicts)
    save_once("RECEIPTS_HASHED.json",{"known":known, "draws":accounting,"status_counts":statuses,"actual_cny":None})
    save_once("LOCAL_WIRE_CHECK.json",dict(**tally,unique_new_replies=len(unique_ids),past_reply_hashes=len(old),
               status_counts=statuses, provider_tokens=known, raw_inputs_rebuilt=len(p["cases"])*len(run.ARMS)))
    files=("PROTOCOL.json","PROTOCOL_FROZEN.json","PUBLIC_INDEX.json","PRIOR_CITATIONS.json","PAST_IDS_HASHED.json",
           "PREDICTIONS.json","ACTIVITY.json","VERDICTS.json","RECEIPTS_HASHED.json","LOCAL_WIRE_CHECK.json")
    save_once("FROZEN.json",{n:run.sha(run.OUT/n) for n in files})
    print("Sealed",len(predictions),"traces,",len(unique_ids),"distinct wire replies,",dict(known),flush=True)


if __name__=="__main__":
    seal()
