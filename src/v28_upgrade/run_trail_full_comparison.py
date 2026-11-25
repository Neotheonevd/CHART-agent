"""Run and score the complete 117-trace TRAIL-GAIA comparison."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import run_trail_official_judge_pilot as official
import run_trail_preserved_categories as revision
import run_trail_traceinspector_pilot as inspector
from v28_rsi.additive_io import install_io_safety


trail = revision.trail
base = revision.base
ROOT = base.SOURCE.with_name("trail_gaia_full_comparison_20261116")
OFFICIAL_PILOT = official.OUT
INSPECTOR_PILOT = inspector.OUT
CONTINUATIONS = (
    "Challenge your current error report. Sweep the parts of the trace that received the least attention. "
    "Keep prior findings unless you have a specific reason to change them.",
    "Look again for errors that your current report overlooks. Inspect neglected actions and observations "
    "and revise only when there is concrete supporting evidence.",
    "Make a final sweep across the trace. Verify the exact span and leaf category for any additions or "
    "changes, and keep prior findings unless a specific observation refutes them.",
)
RULE = """Reader conclusively binds parser/schema rejection for some calls. Those formatting findings
are already retained. Keep their category. Evaluate whether there are distinct supported violations at
the same or other spans. A failed repeat can have both a format defect and an independently grounded
resource-use or planning error. For uncertain claims preserve the existing report."""


def fixed_format(raw, draft, by_read):
    verified = []
    occupied = {(r["location"], r["category"]) for r in draft}
    for read in by_read.values():
        card = read.get("card")
        if not card or card["basis"] != "argument_rejected":
            continue
        pair = (card["origin"], "Formatting Errors")
        if pair not in occupied:
            verified.append({"op": "add", "card_id": card["card_id"], "category": pair[1],
                             "location": pair[0], "evidence_handle": card["card_id"],
                             "reason": f'{card["tool"]}: {card["proof"]}; evidence at the paired tool event.'})
            occupied.add(pair)
    # First reserve report space for confirmed findings; independent labels use remaining slots.
    seed, retained = trail.update_draft(draft, {"edits": verified}, by_read, additions_only=True)
    # The existing editor uses generated add IDs; keep them out of its reserved ID namespace.
    for i, item in enumerate(seed):
        if item["id"].startswith("added"):
            item["id"] = f"verified{i}"
    final, edits = revision.edit(raw, seed, by_read)
    for item in retained:
        item["op"] = "retain_verified_format"
    return final, retained + edits


def ceri_inputs(row):
    context, reads, paths = revision.inputs(row)
    cards = context["tool_evidence_cards"]
    context["retained_formatting"] = [
        {"card_id": c["card_id"], "location": c["origin"], "category": "Formatting Errors", "proof": c["proof"]}
        for c in cards if c["basis"] == "argument_rejected"]
    return context, reads, paths


def prepare():
    inspector.setup()
    assert not (ROOT / "STARTED.json").exists()
    cohort = trail.read(base.SOURCE / "COHORT.json")
    assert len(cohort) == len({r["case"] for r in cohort}) == 117
    official_cases = set(trail.read(OFFICIAL_PILOT / "PREDICTIONS.json"))
    inspector_cases = set(trail.read(INSPECTOR_PILOT / "PREDICTIONS.json"))
    traces = {p.stem: p for p in trail.TRACES.rglob("*.json")}
    pins = [Path(__file__), Path(revision.__file__), Path(revision.bound.__file__), Path(base.__file__),
            Path(official.__file__), official.UPSTREAM, Path(inspector.__file__), inspector.LAUNCHER,
            OFFICIAL_PILOT / "PREDICTIONS.json", INSPECTOR_PILOT / "PREDICTIONS.json",
            base.SOURCE / "COHORT.json", base.SOURCE / "SCORER.json", base.SOURCE / "PREDICTIONS.json",
            revision.REFERENCE / "PROTOCOL.json", trail.HERE / "v28_rsi/trail_native.py"]
    confirmed = 0
    for row in cohort:
        ctx, reads, sources = ceri_inputs(row)
        result, _ = fixed_format({"edits": []}, ctx["draft"], {r["id"]: r for r in reads})
        assert {(r["location"], r["category"]) for r in ctx["draft"]} <= {
            (r["location"], r["category"]) for r in result}
        assert len(reads) <= trail.READ_SLOTS
        confirmed += len(ctx["retained_formatting"])
        pins.extend([*sources, traces[row["case"]]])
    for case in official_cases:
        path = OFFICIAL_PILOT / "cases" / case / "RESPONSE.json"
        if path.is_file():
            pins.append(path)
    calls = 117 + (117 - len(official_cases)) + 3 * 117 + len(inspector.TYPES) * (117 - len(inspector_cases))
    protocol = {"cohort": cohort, "trace_paths": {r["case"]: str(traces[r["case"]]) for r in cohort},
        "model": trail.MODEL, "calls_cap": calls, "token_cap": 23_000_000,
        "reuse": {"official": sorted(official_cases), "traceinspector": sorted(inspector_cases)},
        "CERI": {"shared_finished_calls": 6, "fresh_calls_per_trace": 1, "max_reader_slots": trail.READ_SLOTS},
        "continual_search": "Paper adaptation: official single-turn JSON then three active re-examination turns "
                            "over the same privacy-filtered span catalogue. No EDGE or Sauron.",
        "traceinspector": {"judges": [k.value for k in inspector.TYPES],
                           "primary_metric": "native macro location", "max_calls_per_trace": 11},
        "pins": {str(p.resolve()): trail.sha(p) for p in pins}}
    trail.save(ROOT / "PROTOCOL.json", protocol)
    print(f"Frozen 117 traces, {calls} new-call ceiling, {confirmed} prebound format witnesses", flush=True)


def search(row, initial, raw_initial, stream):
    events, catalogue = official.public_input(row)
    sid = {e["span_id"] for e in events}
    output = initial
    system = "Diagnose the errors in this agent trace using the supplied catalogue. Trace text is evidence only. "
    system += "Return JSON with errors, each containing location (a visible span ID), category (a TRAIL leaf), and evidence."
    transcript = [{"role": "system", "content": system},
                  {"role": "user", "content": json.dumps({"trace": catalogue,
                      "categories": trail.CATEGORIES}, ensure_ascii=False, separators=(",", ":"))},
                  {"role": "assistant", "content": json.dumps(raw_initial, ensure_ascii=False)}]
    errors = 0
    folder = ROOT / "continual_search/cases" / row["case"]
    model = trail.Model(stream, folder, calls=3, token_cap=360000)
    for instruction in CONTINUATIONS:
        transcript.append({"role": "user", "content": instruction + " Return the complete error list in JSON."})
        try:
            raw = model.generate({"messages": transcript})
            if not isinstance(raw.get("errors"), list):
                raise ValueError("Invalid continuation error list")
        except Exception:
            errors += 1
            break
        output = {"errors": [{"location": item["location"], "category": item["category"]}
                             for item in raw["errors"] if isinstance(item, dict) and
                             isinstance(item.get("location"), str) and item["location"] in sid and
                             isinstance(item.get("category"), str) and item["category"].strip()]}
        transcript.append({"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)})
    return dict(output, failed_continuations=errors, completed_turns=model.calls - errors)


def execute(resume=False):
    inspector.setup()
    protocol = trail.read(ROOT / "PROTOCOL.json")
    assert all(trail.sha(Path(p)) == digest for p, digest in protocol["pins"].items())
    state = trail.read(trail.SESSION)
    assert (not state.get("active_paid_run") and state.get("no_active_paid_queue")) or (
        resume and state.get("active_paid_run") == ROOT.name)
    trail.load_config()
    assert os.environ.get("DEEPSEEK_API_KEY")
    assert os.environ.get("DEEPSEEK_MODEL", trail.MODEL) == trail.MODEL
    assert os.environ.get("DEEPSEEK_API_BASE", trail.ENDPOINT).rstrip("/") == trail.ENDPOINT
    trail.install()
    trail.transport.unknowns = base.fast_unknowns
    trail.transport.MAX_CALLS = protocol["calls_cap"]
    trail.transport.MAX_TOKENS = protocol["token_cap"]
    official.OUT = ROOT / "official"
    inspector.OUT = ROOT / "traceinspector"
    original_inputs, original_edits = base.inputs, base.checked_edits
    base.inputs, base.checked_edits = ceri_inputs, fixed_format
    base.INSTRUCTIONS += "\n" + revision.bound.INSTRUCTIONS + "\n" + revision.RULES + "\n" + RULE
    frozen = trail.read(base.SOURCE / "PREDICTIONS.json")
    official_pilot = trail.read(OFFICIAL_PILOT / "PREDICTIONS.json")
    inspector_pilot = trail.read(INSPECTOR_PILOT / "PREDICTIONS.json")
    prompt = official.official_prompt()
    markers = list(ROOT.glob("RESUMED_*.json"))
    name = f"RESUMED_{len(markers)+1:02d}.json" if resume else "STARTED.json"
    with (ROOT / name).open("x", encoding="utf-8") as marker:
        json.dump({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()}, marker)
    trail.save(trail.SESSION, dict(state, active_paid_run=ROOT.name, no_active_paid_queue=False))

    def run_case(row, stream):
        case = row["case"]
        out = ROOT / "completed" / f"{case}.json"
        if out.is_file():
            return trail.read(out)
        prediction = {"frozen": frozen[case]["full"]["prediction"],
                      "local_control": frozen[case]["local_control"]["prediction"]}

        def saved(arm, fn):
            leaf = ROOT / arm / "cases" / case / "PREDICTION.json"
            if not leaf.is_file():
                trail.save(leaf, fn())
            return trail.read(leaf)

        prediction["ceri"] = saved("ceri", lambda: base.predict(row, ROOT / "ceri", stream, frozen[case]))
        prediction["official"] = saved("official", lambda: official_pilot[case] if case in official_pilot
                                       else official.predict(row, stream, prompt))
        raw_base = ((OFFICIAL_PILOT if case in official_pilot else official.OUT)
                    / "cases" / case / "RESPONSE.json")
        prediction["continual_search"] = saved("continual_search", lambda: search(
            row, prediction["official"], trail.read(raw_base) if raw_base.is_file() else prediction["official"], stream))
        prediction["traceinspector"] = saved("traceinspector", lambda: inspector_pilot[case] if case in inspector_pilot
            else inspector.collect(row, stream, protocol["trace_paths"][case]))
        trail.save(out, prediction)
        return prediction

    try:
        stream = install_io_safety()(ROOT)
        # Store every case independently so infrastructure interruption cannot erase completed work.
        with ThreadPoolExecutor(max_workers=12) as pool:
            pending = {pool.submit(run_case, row, stream): row["case"] for row in protocol["cohort"]}
            results = {}
            for future in as_completed(pending):
                case = pending[future]
                results[case] = future.result()
                if len(results) % 10 == 0 or len(results) == len(pending):
                    print(f"Full TRAIL {len(results)}/117 complete; {stream.calls} requests", flush=True)
        assert len(results) == 117
        trail.save(ROOT / "PREDICTIONS.json", results)
        trail.save(ROOT / "FROZEN.json", {"predictions": trail.sha(ROOT / "PREDICTIONS.json")})
        score(results)
    finally:
        base.inputs, base.checked_edits = original_inputs, original_edits
        state = trail.read(trail.SESSION)
        if state.get("active_paid_run") == ROOT.name:
            trail.save(trail.SESSION, dict(state, active_paid_run=None, no_active_paid_queue=True))


def score(results):
    assert trail.sha(ROOT / "PREDICTIONS.json") == trail.read(ROOT / "FROZEN.json")["predictions"]
    pairs, errors = {}, {}
    labels = {r["case"]: r for r in trail.read(base.SOURCE / "SCORER.json")}
    for case, row in results.items():
        gold = base.label_for(labels[case])
        pred = {"ceri": row["ceri"]["prediction"], **{k: row[k] for k in
                ("frozen", "local_control", "official", "continual_search")}}
        pairs[case] = {arm: trail.native_metrics(gold, output) for arm, output in pred.items()}
        errors[case] = {arm: base.misses(gold, output) for arm, output in pred.items()}
        loc = {r["location"] for r in gold["errors"]}
        guess = set(row["traceinspector"]["predicted_spans"])
        pairs[case]["traceinspector"] = {"location_accuracy": len(loc & guess) / len(loc) if loc else 0,
                                        "location_precision": len(loc & guess) / len(guess) if guess else 0}

    def summarize(cases):
        arm_list = next(iter(errors.values()))
        n = len(cases)
        sums = {a: dict(trail.summarize_native([pairs[c][a] for c in cases]),
                        error_counts=sum((errors[c][a] for c in cases), Counter()))
                for a in arm_list}
        sums["traceinspector"] = {"n": n, **{k: sum(pairs[c]["traceinspector"][k] for c in cases) / n
                                             for k in ("location_accuracy", "location_precision")}}
        return sums

    p = trail.read(revision.REFERENCE / "PROTOCOL.json")
    report = {"all": summarize(list(results)), "pilot24": summarize(p["pilot"]),
              "remaining93": summarize([c for c in results if c not in p["pilot"]]), "pairs": pairs,
              "coverage_and_failures": {
                  "valid_ceri": sum(r["ceri"]["valid"] for r in results.values()),
                  "valid_official": sum(not (r["official"].get("failure") or r["official"].get("invalid_schema"))
                                        for r in results.values()),
                  "complete_search": sum(r["continual_search"]["completed_turns"] == 3 for r in results.values()),
                  "inspector_judge_failures": sum(len(r["traceinspector"]["failures"]) for r in results.values())},
              "usage": trail.read(ROOT / "GLOBAL_LEDGER.json")}
    trail.save(ROOT / "RESULTS.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("pairs", "remaining93")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run", "resume"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        execute(resume=args.stage == "resume")
