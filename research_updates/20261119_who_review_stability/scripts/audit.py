"""Rebuild both fresh draws from physical provider returns, audit fees and export compact public results."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from run_trial import PROSPECTIVE, predict, verify
from trace_banks import HERE, KIT, OUT, STAGES, deployed, load, observe, seal, sha
from execution import run

sys.path.insert(0, str(HERE.parent / "who_reproduction_20261119"))
from package_release import pack

DEVELOPMENT_CASES = {"Algorithm-Generated-46", "Algorithm-Generated-76", "Algorithm-Generated-95", "Hand-Crafted-52"}
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")


def store_bytes(path, raw):
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def audit_returns(draw, seen):
    folder = OUT / draw
    ref = folder / "reference"
    bank = folder / "wire_bank"
    headers, compact, paths = [], [], set()
    engine = deployed.study.a
    codec = engine.e.http_library()
    records = load(ref / "predictions.json")
    assert len(records) == len({r["case"] for r in records}) == 184
    for row in records:
        case = row["case"]
        for i, fee in enumerate(row["charges"]):
            slot = ref / "journals" / case / f"slot_{i:02d}"
            req = engine.io.Request.build(fee["stage"], load(slot / "REQUEST.json"))
            assert (req.key, req.reserve) == (fee["request"], fee["reserve"])
            journal, = slot.glob("attempt_*/api.json")
            assert journal.resolve() not in paths
            paths.add(journal.resolve())
            wire = engine.e.durable.AuditedExchange(slot, codec).existing(journal, req)
            assert wire and sha256(wire).hexdigest() == fee["response"]
            info, = load(journal)["receipts"]
            provider = json.loads(wire)
            provider_id = provider["id"]
            assert provider_id and provider_id == info["response_id"] and provider_id not in seen
            seen.add(provider_id)
            assert provider["model"] == info["response_model"] and provider["usage"] == info["usage"]
            assert provider["usage"]["total_tokens"] == fee["tokens"]
            assert info["status"] == "COMPLETE" and info["http_status"] == 200
            assert not info["dry_run"] and not info["automatic_retry"]
            body = engine.e.core.canonical(req.body).encode("utf-8")
            assert sha256(body).hexdigest() == req.key
            store_bytes(bank / "historical/requests" / (req.key + ".json"), body)
            store_bytes(bank / "historical/responses" / (fee["response"] + ".json"), wire)
            selected = {k:info[k] for k in ("response_id","response_model","response_created_unix","system_fingerprint",
                        "status","http_status","finish_reason","usage","dry_run","automatic_retry")}
            headers.append(dict(case=case, ordinal=i, **fee, **selected))
            compact.append(dict(case=case, ordinal=i, **fee, response_id_sha256=sha256(provider_id.encode()).hexdigest(),
                        model=info["response_model"], fingerprint=info["system_fingerprint"], status=info["status"],
                        http_status=info["http_status"], finish_reason=info["finish_reason"], usage=info["usage"]))
    assert paths == {p.resolve() for p in (ref / "journals").rglob("api.json")}
    assert len(paths) == len(headers) == len(compact) == sum(len(r["charges"]) for r in records)
    seal(bank / "historical/receipts.json", headers)
    (bank / "expected").mkdir(exist_ok=True)
    seal(bank / "expected/archive.json", {r["case"]:{k:r[k] for k in ("decision","charges")} for r in records})
    seal(folder / "receipts_hashed.json", compact)
    zip_path = folder / ("WhoWhen-" + draw + "-receipts.zip")
    pack(bank, zip_path)
    return dict(calls=len(headers), status_counts=dict(Counter(r["status"] for r in headers)),
                models=dict(Counter(r["response_model"] for r in headers)),
                fingerprints=dict(Counter(r["system_fingerprint"] for r in headers)),
                usage={key:sum(r["usage"].get(key,0) for r in headers) for key in USAGE},
                stages=dict(Counter(r["stage"] for r in headers)), ledger_sha256=sha(folder / "receipts_hashed.json"),
                local_wire_archive_sha256=sha(zip_path))


def rebuild(draw, bank):
    """A fresh empty checkpoint forces every exchange to come from the archived wire bytes."""
    ref = OUT / draw / "reference"
    rows = load(ref / "predictions.json")
    captured = {}
    with TemporaryDirectory(dir=OUT) as fresh:
        destination = Path(fresh)
        with observe(deployed.study.a, captured):
            run(KIT, KIT / "source/corex-rsi", destination, "replay", bank)
        for name in ("predictions.json", "schedule.json", "SEALED.json"):
            assert (ref / name).read_bytes() == (destination / name).read_bytes()
        for row in rows:
            obs = captured[row["case"]]
            assert obs["charges"] == row["charges"]
            obs["stages"]["terminal"] = row["decision"]
            obs["citations"]["terminal"] = row["citation"]
            assert set(obs["stages"]) == set(STAGES)
        assert captured == load(OUT / draw / "observations.json")
        predict(draw, captured, destination)  # seals compare every arm with its pre-score immutable file


def export_cases(draw):
    folder = OUT / draw
    rows = load(folder / "PREDICTIONS.json")
    scores = load(folder / "SCORES.json")
    compact = [dict(case=r["case"], group=r["group"], phase=r["phase"], arms=r["arms"], proofs=r["proofs"],
                    calls=len(r["charges"]), tokens=sum(x["tokens"] for x in r["charges"])) for r in rows]
    cases_pin = seal(folder / "per_case.json", compact)
    pair = scores["paired_vs_control"]["full"]["official_text"]
    changed = [r for r in compact if r["arms"]["control"]["decision"] != r["arms"]["full"]["decision"]]
    by_rule = {}
    for row in changed:
        reason = row["arms"]["full"]["rule"]
        entry = by_rule.setdefault(reason, dict(gained=[], lost=[], same_correctness=[]))
        k = next((key for key in ("gained","lost") if row["case"] in pair[key]), "same_correctness")
        entry[k].append(row["case"])
    rest = [r for r in compact if r["case"] not in DEVELOPMENT_CASES]
    assert len(rest) == 180
    absolute = {}
    for arm in ("control","full"):
        judged = load(folder / "scoring" / arm / "scores.json")["by_case"]
        absolute[arm] = sum(judged[r["case"]]["official_text"]["joint"] for r in rest)
    return dict(cases_sha256=cases_pin, calls=scores["calls"], tokens=scores["tokens"], changed_cases=len(changed),
                full_vs_control=pair, changed_by_rule=by_rule, outside_four_design_cases=dict(n=len(rest),**absolute))


def main():
    verify()
    for draw in PROSPECTIVE:
        assert load(OUT / draw / "FROZEN.json")["predictions_sha256"] == sha(OUT / draw / "PREDICTIONS.json")
        assert (OUT / draw / "SCORES.json").is_file()
    seen = {r["response_id"] for bank in (KIT, KIT / "fresh-evidence") for r in load(bank / "historical/receipts.json")}
    n_old = len(seen)
    assert n_old == 1022
    physical = {}
    for draw in PROSPECTIVE:
        physical[draw] = audit_returns(draw, seen)
        rebuild(draw, OUT / draw / "wire_bank")
    cases = {draw:export_cases(draw) for draw in ("archive","fresh",*PROSPECTIVE)}
    for draw, details in physical.items():
        assert details["calls"] == cases[draw]["calls"] and details["usage"]["total_tokens"] == cases[draw]["tokens"]
    report = dict(physical=physical, draws=cases, n_old_provider_ids_checked=n_old, all_provider_ids_distinct=True,
                  full_predictions_and_schedule_rebuilt=True, all_registered_decisions_rebuilt=True,
                  archive_is_development=True, new_draws_reuse_same_184_tasks=True, billed_amount_cny=None,
                  protocol=sha(OUT / "PROTOCOL.json"))
    print("Audit sealed", seal(OUT / "AUDIT.json",report), flush=True)


if __name__ == "__main__":
    main()
