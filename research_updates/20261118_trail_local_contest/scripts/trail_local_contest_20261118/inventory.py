"""Register local contests using only TRAIL's pre-final inputs and reciprocal source readings."""

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PREVIEW = ROOT.parent / "ceri-research/runs/trail_source_region_preview117_20261117_01"
OUT = ROOT / "runs/trail_local_contest117_20261118_01"
SEED = "two-readings-one-local-contest-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def key(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def quote_ref(row):
    quote = row["quote"]
    if not quote.strip() or not row.get("source_field_spans"):
        return None
    for section in row["source_field_spans"]:
        start, end = section["quote_start"], section["quote_end"]
        if not section["field"] or not 0 <= start < end <= len(quote):
            return None
    return dict(handle=row["evidence_handle"], span=row["span"], sha256=digest(quote.encode()),
                fields=[s["field"] for s in row["source_field_spans"]])


def pairs(payload):
    reads = {r["evidence_handle"]:r for r in payload["reader_evidence"]}
    comparisons = {r["id"]:r["candidate_span"] for r in payload["comparisons"]}
    for handle, first in reads.items():
        second = reads.get(first.get("paired_with"))
        if not second or handle >= second["evidence_handle"] or second.get("paired_with") != handle:
            continue
        a, b = quote_ref(first), quote_ref(second)
        if not a or not b or a["span"] == b["span"] or first["comparison"] != second["comparison"]:
            continue
        ends = {a["span"], b["span"]}
        if comparisons.get(first["comparison"]) not in ends:
            continue
        for edge in payload["error_relations"]:
            if ends == {edge["from_span"], edge["to_span"]}:
                yield dict(comparison=first["comparison"], edge=edge["id"], relation=edge["type"],
                           source=edge["from_span"], target=edge["to_span"], quotes=[a, b])


def contests(payload):
    original = {(d["location"],d["category"]) for d in payload["draft"]}
    alternatives = {(e["location"],e["category"]) for e in payload["expert_candidates"]} - original
    registered = []
    for evidence in pairs(payload):
        ends = {evidence["source"], evidence["target"]}
        for location, category in sorted(original):
            if location not in ends:
                continue
            for other, label in sorted(alternatives):
                if other not in ends:
                    continue
                if other == location and label != category:
                    operation = "reclassify"
                elif other != location and label == category:
                    operation = "relocate"
                else:
                    continue
                registered.append(dict(incumbent=[location, category], challenger=[other, label],
                                       operation=operation, evidence=evidence))
    return registered


def main():
    source = PREVIEW / "PREVIEW.json"
    manifest_hash = digest(source.read_bytes())
    assert manifest_hash == read(PREVIEW / "PREVIEW_FROZEN.json")["sha256"]
    manifest = read(source)
    rows = []
    for record in manifest["cases"]:
        case = record["case"]
        path = PREVIEW / record["file"]
        assert digest(path.read_bytes()) == record["request_sha256"]
        payload = json.loads(read(path)["messages"][1]["content"])
        candidates = contests(payload)
        selected = min(candidates, key=lambda c:key([SEED,case,c])) if candidates else None
        rows.append(dict(case=case, pilot=record["pilot_selected"], request_sha256=record["request_sha256"],
                         eligible=len(candidates), operations=sorted({c["operation"] for c in candidates}),
                         selected=selected))
    assert len({r["case"] for r in rows}) == len(rows) == 117 and sum(r["pilot"] for r in rows) == 16
    counts = Counter()
    for row in rows:
        if row["selected"]:
            counts["eligible"] += 1
            counts["eligible_in_frozen_pilot"] += row["pilot"]
            counts["both_operations_available"] += len(row["operations"]) == 2
        for action in row["operations"]:
            counts[action + "_available"] += 1
    result = dict(n=len(rows), pilot_n=16, counts=dict(counts), selection_seed=SEED, new_model_calls=0,
        source_preview_sha256=manifest_hash, code_sha256=digest(Path(__file__).read_bytes()),
        scope="Input-side inventory for the final judging call on development data. The incumbent is a draft prediction available before that call. No outcome labels, correct-pair files or final model outputs enter the inventory. One hash-selected contest at most per case. Counts describe opportunities, not accuracy.",
        study="A contest requires an existing draft pair, a distinct specialist alternative, two reciprocally linked exact quotes, a comparison at an endpoint, and an explicit edge on those endpoints. Keep, replace or retain both can be tested in the final call. Preserve the six identical prior calls; give every final-call variant the same output and total-token limits. Compare both quoted endpoints with one endpoint, and explicit competition with a final call reading the same evidence without that instruction. Include all cases, record old hits lost and new false positives, and report the official joint score. No paid comparison has been made by this registration.",
        cases=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "MANIFEST.json"
    if path.exists():
        assert read(path) == result
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(n=len(rows), pilot_n=16, **counts)))


if __name__ == "__main__":
    main()
