"""Validate raw receipts, replay all arms, and seal coordinate predictions without labels."""
import json
from collections import Counter

import run_indexed as run
from run_indexed import ARMS, DRAWS, OUT, PARENT, ORIGINAL, RT, VARIANTS, load, save, sha, old, policy


def indices_only(answer, cats):
    allowed_basis = {"contradicted", "misattributed", "introduces", "independent", "repeat", "direct"}
    def row(x, fields):
        out = {}
        for k in fields:
            if k not in x:
                continue
            val = x[k]
            if k in ("at", "witness", "draft_id", "outcome"):
                out[k] = policy.index_of(val)
            elif k == "category":
                out[k] = val if isinstance(val, str) and val in cats else None
            elif k == "basis":
                out[k] = val if isinstance(val, str) and val in allowed_basis else None
            elif k in ("left", "right"):
                out[k] = row(val, ("at", "category")) if isinstance(val, dict) else None
        return out
    encoded = {}
    for key, fields in (("challenges", ("draft_id", "at", "witness", "basis")), ("additions", ("at", "category", "witness", "basis")),
                        ("joint", ("left", "right", "outcome"))):
        if isinstance(answer, dict) and isinstance(answer.get(key), list):
            encoded[key] = [row(x, fields) for x in answer[key][:36] if isinstance(x, dict)]
    return encoded


def native_pairs(pred):
    return sorted((e["location"], e["category"]) for e in pred["errors"])


def validate_indexed(pairs, actions, floor, atoms, events):
    result = {(e["location"], e["category"]): e for e in floor["errors"]}
    for action in actions:
        coord = tuple(action["pair"])
        atom = atoms[action["at"]]
        assert atom["span"] == coord[0]
        for i in [action["at"], *action["supports"]]:
            a = atoms[i]
            assert events[a["node"]]["content"][a["start"]:a["end"]] == a["text"]
        if action["op"] == "drop":
            del result[coord]
        else:
            assert coord not in result
            result[coord] = dict(location=coord[0], category=coord[1], evidence=atom["text"], impact="MEDIUM", description="Indexed attribution.")
    checked = RT.validate_native_output({"errors": list(result.values()), "scores": floor["scores"]}, events)
    assert not checked.get("invalid_error_records") and native_pairs(checked) == pairs


def seal():
    p = run.plan()
    manifest = load(OUT / "PUBLIC_INDEX.json")
    tax = manifest["taxonomy"]
    receipts, clean, activity, preds = {d: {} for d in DRAWS}, {}, {}, {}
    historic = set(load(OUT / "PREVIOUS_IDS_HASHED.json"))
    oldpred = load(old.OUT / "PREDICTIONS.json")
    ids, new_tokens = set(), Counter()
    for row in p["cases"]:
        case = row["case"]
        events = load(PARENT / row["events"])
        assert sha(PARENT / row["events"]) == row["events_sha256"]
        bundle = load(old.OUT / "inputs" / (case + ".json"))
        floor, desc = bundle["floor"], manifest["cases"][case]
        assert RT.digest(desc) == row["indexed_input"]
        preds[case] = {"archives": {"draft": native_pairs(floor), "old_full_archive": native_pairs(oldpred[case]["full"]),
            "schema_archive": native_pairs(load(PARENT / "cases" / case / "PREDICTION.json")["full"]["prediction"]),
            "peer_archive": native_pairs(load(ORIGINAL / "cases" / case / "PREDICTION.json")["full"]["prediction"])}}
        clean[case], activity[case] = {}, {}
        for draw in DRAWS:
            preds[case][draw], clean[case][draw], activity[case][draw] = {}, {}, {}
            for mode in ARMS:
                spec = row["requests"][mode]
                h = spec["hash"]
                rec, raw = run.snapshot(draw, h)
                status = rec["status"]
                metered = status == "COMPLETE"
                tokens = rec["usage"]["total_tokens"] if metered else 0
                liability = 0 if metered else rec["reserved_tokens"]
                cost = row["peer_prefix_tokens" if mode == "peer" else "prefix_tokens"] + tokens
                assert cost + liability <= p["logical_token_cap"]
                if h not in receipts[draw]:
                    ident = RT.digest(rec["response_id"]) if rec.get("response_id") else None
                    if metered:
                        assert ident is not None and ident not in historic | ids
                        ids.add(ident)
                        new_tokens.update({k: rec["usage"].get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")})
                    receipts[draw][h] = dict(status=status, tokens=tokens, unreported_reserve=liability, response=rec.get("response_sha256"),
                        parsed_digest=RT.digest(raw) if metered else None, response_id_sha=ident, output_valid=rec.get("output_valid"),
                        model=rec.get("response_model"), fingerprint=rec.get("system_fingerprint"), finish=rec.get("finish_reason"),
                        prompt=rec.get("usage", {}).get("prompt_tokens", 0) if metered else 0,
                        completion=rec.get("usage", {}).get("completion_tokens", 0) if metered else 0)
                stat = dict(status=status, logical_known_tokens=cost, final_known_tokens=tokens, unreported_reserve=liability)
                if mode in ("peer", "schema"):
                    root = ORIGINAL if mode == "peer" else PARENT
                    req, prediction, _ = run.archived(root, case, events, raw)
                    pairs = native_pairs(prediction)
                    assert RT.digest(run.base.TRANSPORT.prepare(req)[0]) == h
                    preds[case][draw][mode] = pairs
                    activity[case][draw][mode] = stat
                elif mode in ("old_full", "old_no_endpoint"):
                    key = "full" if mode == "old_full" else "no_endpoint"
                    pred, actions, rejected = old.verdict.apply(floor, bundle["packet"], bundle["atoms"], key, raw, events, RT.validate_native_output)
                    preds[case][draw][mode] = native_pairs(pred)
                    activity[case][draw][mode] = {**stat, "accepted": actions, "rejected": rejected}
                else:
                    redacted = indices_only(raw, tax["categories"])
                    clean[case][draw][mode] = redacted
                    req, atoms, _ = policy.materialize(desc, events, tax, mode)
                    assert RT.digest(run.base.TRANSPORT.prepare(req)[0]) == h
                    for variant in ("full", *VARIANTS) if mode == "indexed" else ("full",):
                        decision = policy.decide(desc, events, tax, mode, raw, variant)
                        assert decision == policy.decide(desc, events, tax, mode, redacted, variant)
                        pairs, actions, rejected = decision
                        validate_indexed(pairs, actions, floor, atoms, events)
                        arm = mode if variant == "full" else "indexed_" + variant
                        preds[case][draw][arm] = pairs
                        activity[case][draw][arm] = {**stat, "accepted": actions, "rejected": rejected}
    assert len(preds) == 117 and sum(len(v) for v in receipts.values()) == p["planned_physical_slots"]
    assert new_tokens["total_tokens"] == new_tokens["prompt_tokens"] + new_tokens["completion_tokens"]
    payload = {"PREDICTIONS.json": preds, "ACTIVITY.json": activity, "INDEXED_VERDICTS.json": clean,
               "RECEIPTS_HASHED.json": {"draws": receipts, "known": dict(new_tokens), "supplier_cost_cny": None}}
    for name, value in payload.items():
        path = OUT / name
        if path.exists():
            assert load(path) == json.loads(json.dumps(value))
        else:
            save(path, value)
    save(OUT / "FROZEN.json", {n: sha(OUT / n) for n in ("PROTOCOL.json", "PUBLIC_INDEX.json", *payload)})
    print("sealed", len(preds), "cases", len(ids), "complete unique new IDs", dict(new_tokens), flush=True)


if __name__ == "__main__":
    seal()
