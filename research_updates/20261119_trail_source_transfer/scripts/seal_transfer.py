"""Validate the fresh wire receipts and freeze every native prediction before grading."""
from collections import Counter
import json
import shutil

from experiment import ARMS, DRAWS, OUT, PARENT, RT, ab, base, load, method, plan, read_slot, save, sha
from seal import indices_only, native_pairs, validate_indexed


def variants(arm):
    return ("open", "full") if arm == "bare" else method.VARIANTS


def meter_record(rec, raw, old_ids, seen, sums):
    complete = rec["status"] == "COMPLETE"
    identity = RT.digest(rec["response_id"]) if rec.get("response_id") else None
    usage = rec.get("usage") or {}
    if complete:
        assert identity and identity not in old_ids and identity not in seen
        seen.add(identity)
        sums.update({k:usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")})
    return dict(status=rec["status"], response_id_sha=identity, response=rec.get("response_sha256"), model=rec.get("response_model"),
                fingerprint=rec.get("system_fingerprint"), finish=rec.get("finish_reason"), output_valid=rec.get("output_valid"),
                parsed_digest=RT.digest(raw) if complete else None, tokens=usage.get("total_tokens",0),
                prompt=usage.get("prompt_tokens",0), completion=usage.get("completion_tokens",0),
                unreported_reserve=0 if complete else rec["reserved_tokens"])


def seal():
    p = plan()
    index_path = ab.OUT / "PUBLIC_INDEX.json"
    if not (OUT/"PUBLIC_INDEX.json").exists():
        shutil.copyfile(index_path,OUT/"PUBLIC_INDEX.json")
    assert sha(OUT/"PUBLIC_INDEX.json") == p["public_index_sha256"]
    manifest, notes = load(index_path), load(OUT/"PRIOR_CITATIONS.json")
    old_ids = set(load(OUT/"PREVIOUS_IDS_HASHED.json"))
    seen, sums = set(), Counter()
    ledgers = {d:{} for d in DRAWS}
    predictions, activity, cleaned = {}, {}, {}
    for row in p["cases"]:
        case = row["case"]
        events = load(PARENT/row["events"])
        assert sha(PARENT/row["events"]) == row["events_sha256"]
        desc, tax = manifest["cases"][case], manifest["taxonomy"]
        floor = load(ab.old.OUT/"inputs"/(case+".json"))["floor"]
        predictions[case] = {"draft":native_pairs(floor)}
        activity[case], cleaned[case] = {}, {}
        for draw in DRAWS:
            outputs, stats, inputs = {}, {}, {}
            for arm in ARMS:
                h = row["requests"][arm]["hash"]
                rec, raw = read_slot(draw,h)
                if h not in ledgers[draw]:
                    ledgers[draw][h] = meter_record(rec,raw,old_ids,seen,sums)
                reg = ledgers[draw][h]
                count = row["peer_prefix_tokens" if arm == "peer" else "prefix_tokens"] + reg["tokens"]
                assert count + reg["unreported_reserve"] <= p["logical_token_cap"]
                stat = dict(status=reg["status"], logical_known_tokens=count, final_known_tokens=reg["tokens"], unreported_reserve=reg["unreported_reserve"])
                if arm in ("peer","schema"):
                    req, result, historic_floor = ab.archived(ab.ORIGINAL if arm == "peer" else PARENT, case, events, raw)
                    assert native_pairs(historic_floor) == native_pairs(floor)
                    outputs[arm], stats[arm] = native_pairs(result), stat
                else:
                    expose = arm == "anchor"
                    req, _, atoms, _ = method.build(desc,notes[case],events,tax,expose)
                    redacted = indices_only(raw,tax["categories"])
                    inputs[arm] = redacted
                    for variant in variants(arm):
                        decision = method.decide(desc,notes[case],events,tax,raw,expose,variant)
                        assert decision == method.decide(desc,notes[case],events,tax,redacted,expose,variant)
                        pairs, actions, vetoes, parse_rejections = decision
                        validate_indexed(pairs,actions,floor,atoms,events)
                        name = arm+"_"+variant
                        outputs[name] = pairs
                        stats[name] = dict(**stat, accepted=actions, vetoes=vetoes, parse_rejections=parse_rejections)
                assert RT.digest(base.TRANSPORT.prepare(req)[0]) == h
            predictions[case][draw], activity[case][draw], cleaned[case][draw] = outputs, stats, inputs
    portable = load(OUT/"PORTABLE_SLOT.json")
    case = p["portable_draw_C_bare"]
    assert portable["case"] == case and portable["source_commit"] == p["parent_commit"]
    assert sha(OUT/"portable_C/PREDICTIONS.json") == portable["predictions"]
    assert list(map(tuple,load(OUT/"portable_C/PREDICTIONS.json")[case])) == predictions[case]["C"]["bare_open"]
    assert ledgers["C"][portable["hash"]]["response"] == portable["response"]
    assert len(predictions) == 117 and sum(map(len,ledgers.values())) == p["physical_slots"]
    assert sums["total_tokens"] == sums["prompt_tokens"] + sums["completion_tokens"]
    payload = {"PREDICTIONS.json":predictions, "ACTIVITY.json":activity, "INDEXED_VERDICTS.json":cleaned,
               "RECEIPTS_HASHED.json":{"draws":ledgers,"known":dict(sums),"actual_cny":None}}
    for name, obj in payload.items():
        if (OUT/name).exists():
            assert load(OUT/name) == json.loads(json.dumps(obj))
        else:
            save(OUT/name,obj)
    files = ["PROTOCOL.json","PROTOCOL_FROZEN.json","PUBLIC_INDEX.json","PRIOR_CITATIONS.json",
             "PREVIOUS_IDS_HASHED.json","PORTABLE_SLOT.json",*payload]
    freeze = {name:sha(OUT/name) for name in files}
    if (OUT/"FROZEN.json").exists():
        assert load(OUT/"FROZEN.json") == freeze
    else:
        save(OUT/"FROZEN.json",freeze)
    print("sealed",len(predictions),"traces",len(seen),"new unique responses",dict(sums),flush=True)


if __name__ == "__main__":
    seal()
