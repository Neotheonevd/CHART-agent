"""Seal portable coordinates; validate completed model calls against native SQLite and provider bytes."""
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import CELLS, FIELDS, chain, digest, encoded, read, write_once

ROOT = HERE.parents[1]
OUT = ROOT/"runs/who_unexplained184_20261119_01"
OLD = ROOT/"runs/who_seed_contest184_20261119_01"
KIT = ROOT/"runs/who_reproduction_20261119_01/from_github"
FAMILIES = ROOT/"runs/who_native_family_registry184_20261118_01"


def body_for(stage, messages):
    model = dict(model="deepseek-flash", messages=messages, stream=False, thinking={"type":"disabled"})
    is_native = stage in ("before","judge","after")
    model["max_tokens"] = 2048 if is_native else 1024
    if stage not in ("indexed", "original"):
        model["response_format"] = {"type":"json_object"}
    if is_native:
        model["temperature"] = 0
    return model, len(encoded(messages)) + model["max_tokens"] + 256


def native_path(root):
    manifest = read(root/"SEALED.json")
    source = read(root/"NATIVE_SOURCE.json")
    actual = root/"attempts"/source["attempt"]
    assert digest((actual/"SEALED.json").read_bytes()) == source["manifest"] and manifest == read(actual/"SEALED.json")
    for name, expected in manifest.items():
        assert digest((actual/name).read_bytes()) == digest((root/name).read_bytes()) == expected
    return actual, manifest


def native_rows(path, phase):
    db = path/(phase+".sqlite")
    if not db.exists():
        return []
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True) as ledger:
        records = ledger.execute(
            "select case_key,ordinal,stage,key,reserve,status,tokens,raw,checksum from slots order by case_key,ordinal").fetchall()
    output, history = [], {}
    for case, n, stage, key, reserve, status, tokens, raw, response in records:
        assert status == "complete" and digest(raw) == response
        parent, previous_n = history.get(case, ("root", -1))
        assert n == previous_n+1
        provider = json.loads(raw)
        assert provider["model"] == "deepseek-flash" and provider["usage"]["total_tokens"] == tokens
        row = dict(case=case, ordinal=n, stage=stage, request=key, reserve=reserve, tokens=tokens, response=response,
                   parent=parent, next=chain(parent,key,response), response_id_sha256=digest(provider["id"].encode()))
        output.append(row)
        history[case] = (row["next"], n)
    return output


def native_check(root, offered):
    actual, manifest = native_path(root)
    schedule = read(actual/"schedule.json")
    calls = {(m["case"],m["ordinal"]):m for m in offered}
    assert len(calls) == len(offered)
    phases, consumed = {}, set()
    for phase in ("calibration", "evaluation"):
        records = native_rows(actual, phase)
        for row in records:
            slot = row["case"], row["ordinal"]
            assert slot not in consumed and all(calls[slot][k] == v for k,v in row.items())
            consumed.add(slot)
        total = dict(calls=len(records), tokens=sum(r["tokens"] for r in records))
        assert schedule[phase]["final"] == dict(total, blocked=0,reserved=0)
        phases[phase] = total
    assert consumed == set(calls)
    return manifest, phases


def confirmed(raw, ledger, body, meta, row, draw):
    provider = json.loads(raw)
    assert digest(raw) == row["response"] and digest(encoded(body)) == row["request"]
    assert meta["http_status"] == 200 and meta["status"] == "COMPLETE"
    assert meta["automatic_retry"] is False and meta["dry_run"] is False and not meta.get("budget_overrun")
    assert provider["model"] == body["model"] == meta["response_model"] == "deepseek-flash"
    assert meta["response_id"] == provider["id"] and digest(provider["id"].encode()) == row["response_id_sha256"]
    assert meta["system_fingerprint"] == provider.get("system_fingerprint")
    assert meta["usage"] == provider["usage"] and meta["finish_reason"] == provider["choices"][0]["finish_reason"]
    assert 0 <= ledger == provider["usage"]["total_tokens"] == row["tokens"] <= row["reserve"]
    result = {k:row[k] for k in ("case","ordinal","parent","origin",*FIELDS)}
    result.update(draw=draw, usage=provider["usage"], model=provider["model"], http_status=200,
                  finish_reason=meta["finish_reason"])
    return result


def inspect_new(journal, expected, parents):
    slot = journal.parent.parent
    origin, case, draw = (p.name for p in (slot.parent,slot.parent.parent,slot.parent.parent.parent))
    n = int(slot.name.removeprefix("slot_"))
    binding = read(slot/"BINDING.json")
    receipts = read(journal)
    assert (receipts["calls"],receipts["blocked_unknown"],receipts["unknown_reserved_tokens"]) == (1,False,0), journal
    (receipt,) = receipts["receipts"]
    stage, key = binding["stage"], binding["key"]
    body, reserve = body_for(stage, read(slot/"REQUEST.json")["messages"])
    assert key == receipt["request_hash"] and reserve == receipt["reserved_tokens"] == binding["reserve"]
    blob = journal.parent/receipt["wire_response_file"]
    assert blob.resolve().parent == journal.parent.resolve() and len(list(journal.parent.glob("WIRE_RESPONSE_*.json"))) == 1
    raw = blob.read_bytes()
    assert digest(raw) == receipt["response_sha256"]
    ref = digest(receipt["response_id"].encode())
    row = expected.get(ref)
    if row is None:
        row = dict(parents[(draw,case,n,origin)],origin=origin)
    assert (row["case"],row["ordinal"],row["request"],row["stage"],row["reserve"]) == (case,n,key,stage,reserve)
    assert origin == row["origin"] == chain(row["parent"],stage,key)
    return ref, confirmed(raw, receipts["used_tokens"], body, receipt, row, draw)


def archive_receipts(draw, expected):
    hist = OLD/(draw+"_control")/"wire_bank/historical"
    assert digest((hist/"receipts.json").read_bytes()) == read(OUT/"PROTOCOL.json")["prior_receipts"][draw]
    output, previous = {}, {}
    for receipt in sorted(read(hist/"receipts.json"),key=lambda r:(r["case"],r["ordinal"])):
        c = receipt["case"]
        ref = digest(receipt["response_id"].encode())
        row = expected[ref]
        assert row["origin"] == "archived" and all(row[k] == receipt[k] for k in ("case","ordinal",*FIELDS))
        assert row["parent"] == previous.get(c,"root")
        previous[c] = chain(row["parent"],row["request"],row["response"])
        body_file = hist/"requests"/(row["request"]+".json")
        body, reservation = body_for(row["stage"], read(body_file)["messages"])
        assert digest(body_file.read_bytes()) == row["request"] and body == read(body_file) and reservation == row["reserve"]
        raw = (hist/"responses"/(row["response"]+".json")).read_bytes()
        output[ref] = confirmed(raw, row["tokens"], body, receipt, row, draw)
    return output


def main():
    predictions, meters, offline, expected = {}, {}, {}, {}
    partial = {}
    for cell in CELLS:
        live, replay = OUT/"cells"/cell, OUT/"offline"/cell
        rows, calls = read(live/"CASES.json"), read(live/"METERS.json")
        for row in rows:
            if row["proposal"]:
                alt = row["proposal"]["alternative_step"]
                assert alt is None or type(alt) is int, "Unregistered free-form text must be reviewed before sharing"
            for decision in (*row["stages"].values(), row["final"]):
                assert decision is None or (set(decision) == {"agent","step"} and
                                             isinstance(decision["agent"],str) and len(decision["agent"]) < 100)
        manifest, phases = native_check(live,calls)
        replay_manifest, replay_phases = native_check(replay,calls)
        assert manifest == replay_manifest and phases == replay_phases
        offline[cell] = dict(native=manifest, replayed=replay_manifest, sqlite=phases)
        predictions[cell], meters[cell] = rows, calls
        for row in calls:
            ref = row["response_id_sha256"]
            assert row == expected.setdefault(ref, row)
        winner = read(live/"NATIVE_SOURCE.json")["attempt"]
        for attempt in (live/"attempts").iterdir():
            if attempt.name == winner:
                continue
            for phase in ("calibration","evaluation"):
                for row in native_rows(attempt,phase):
                    key = cell[0], row["case"], row["ordinal"], chain(row["parent"],row["stage"],row["request"])
                    assert row == partial.setdefault(key,row)
    physical = {}
    for draw in ("A","C"):
        archive = archive_receipts(draw,expected)
        assert not (set(archive) & set(physical))
        physical.update(archive)
    overhead = {}
    for path in (OUT/"bank").glob("*/*/*/slot_*/attempt_*/api.json"):
        ref, record = inspect_new(path,expected,partial)
        assert ref not in physical and ref not in overhead
        if ref in expected:
            physical[ref] = record
        else:
            overhead[ref] = record
    assert set(physical) == set(expected)
    for cell, calls in meters.items():
        assert all(physical[m["response_id_sha256"]]["draw"] == cell[0] for m in calls)
    family_data = (FAMILIES/"FAMILIES.json").read_bytes()
    assert digest(family_data) == read(FAMILIES/"VERIFIED.json")["family_sha256"]
    write_once(OUT/"FAMILIES.json", family_data)
    write_once(OUT/"PREDICTIONS.json", encoded(predictions))
    write_once(OUT/"METERS.json", encoded(dict(cells=meters, receipts=physical, unused_after_admission_correction=overhead)))
    write_once(OUT/"OFFLINE_CHECK.json", encoded(dict(cells=offline, socket_disabled=True, offline_calls_to_provider=0)))
    names = ("PROTOCOL.json","PROTOCOL_FROZEN.json","ADMISSION_AMENDMENT.json","OBSERVER_CORRECTION.json","HISTORICAL_CANDIDATES.json",
             "HISTORICAL_COVERAGE.json","PREFLIGHT.json","FAMILIES.json","PREDICTIONS.json","METERS.json","OFFLINE_CHECK.json")
    pinned = ("scoring/evaluate.py","scoring/labels.json","grading.py","execution.py","inputs/cohort.json","inputs/public.json")
    freeze = dict(files={n:digest((OUT/n).read_bytes()) for n in names},kit={n:digest((KIT/n).read_bytes()) for n in pinned},
                  native={c:r["native"] for c,r in offline.items()})
    write_once(OUT/"FROZEN.json", encoded(freeze))
    print("Verified ten native runs and ten independent offline replays;",len(physical),"consumed physical receipts;",
          len(overhead),"completed unused receipts")


if __name__ == "__main__":
    main()
