"""Export only exact public-source offsets and quote digests from accepted final edits."""
from collections import Counter
from hashlib import sha256
import json

from trial import OUT, PARENT, RT, load, protocol, save, snapshot, verdict


def main():
    plan = protocol()
    activity = load(OUT / "ACTIVITY.json")
    result, diagnoses = {}, {}
    for mode in verdict.ARMS:
        diagnoses[mode] = {k: Counter() for k in ("missing_fields", "redundant_ops")}
    for row in plan["cases"]:
        case = row["case"]
        events = load(PARENT / row["events"])
        bundle = load(OUT / "inputs" / (case + ".json"))
        old = {(e["node"], e["category"]) for e in bundle["packet"]["draft"]}
        result[case] = []
        for mode in verdict.ARMS:
            _, raw = snapshot(row["requests"][mode]["hash"])
            pred, actions, invalid = verdict.apply(bundle["floor"], bundle["packet"], bundle["atoms"], mode, raw, events, RT.validate_native_output)
            expected = activity[case][mode]
            assert json.loads(json.dumps(actions)) == expected["accepted"] and invalid == expected["rejected"]
            candidates = raw.get("edits", [])
            if not isinstance(candidates, list):
                candidates = []
            for v in candidates[:36]:
                if not isinstance(v, dict):
                    diagnoses[mode]["missing_fields"]["non-object"] += 1
                    continue
                fields = [k for k in ("op", "node", "category", "handle", "quote") if not isinstance(v.get(k), str)]
                if fields:
                    diagnoses[mode]["missing_fields"]["+".join(fields)] += 1
                elif v["op"] == "add" and (v["node"], v["category"]) in old:
                    diagnoses[mode]["redundant_ops"]["add_already_present"] += 1
            for a in actions:
                node, lo, hi = a["handle"].split(".")
                span, category = a["pair"]
                event = events[int(node[1:])]
                w = bundle["atoms"][a["handle"]]
                assert event["span_id"] == span == w["span"] and w["start"] == int(lo) and w["end"] == int(hi)
                quote = next(v["quote"] for v in candidates[:36] if isinstance(v, dict) and v.get("op") == a["op"] and v.get("node") == node
                             and v.get("category") == category and v.get("handle") == a["handle"] and isinstance(v.get("quote"), str)
                             and 6 <= len(v["quote"].strip()) <= 180 and v["quote"] in w["text"] and w["start"] + w["text"].index(v["quote"]) == a["offset"])
                end = a["offset"] + len(quote)
                assert event["content"][a["offset"]:end] == quote
                result[case].append(dict(arm=mode, op=a["op"], category=category, span=span, handle=a["handle"],
                                         start=a["offset"], end=end, sha256=sha256(quote.encode()).hexdigest()))
    save(OUT / "WITNESSES.json", result)
    save(OUT / "FORMAT_AUDIT.json", diagnoses)
    print("checked public source quotations", sum(map(len, result.values())), flush=True)


if __name__ == "__main__":
    main()
