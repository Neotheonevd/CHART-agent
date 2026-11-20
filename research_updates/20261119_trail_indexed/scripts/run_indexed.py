"""Two independent final-slot draws with fresh collaborator, parent and endpoint controls."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import indexed_policy as policy
import location_protocol

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/trail_indexed117_20261119_01"
sys.path.insert(0, str(HERE.parent / "trail_outcome_20261119"))
import trial as old
from trial import PARENT, ORIGINAL, RT, base, load, save, sha, HTTPConfig, configure

ARMS = ("peer", "schema", "old_full", "old_no_endpoint", "indexed", "indexed_no_endpoint", "indexed_local")
VARIANTS = ("no_drop", "no_add", "no_joint", "single_source", "specialist_agreement")
DRAWS = ("A", "B")


def pins():
    files = [Path(__file__), Path(policy.__file__), Path(location_protocol.__file__), Path(old.__file__),
             Path(old.verdict.__file__), Path(base.__file__), base.SRC / "trail_full148_20261116/transport.py"]
    return {p.relative_to(ROOT.parent).as_posix(): sha(p) for p in files}


def archived(origin, case, events, answer=None):
    folder = origin / "cases" / case
    final_request = load(folder / "full/call_02/REQUEST.json")
    payload = json.loads(final_request["messages"][1]["content"])
    catalogue = json.loads(load(folder / "shared_draft/call_00/REQUEST.json")["messages"][1]["content"])["span_catalogue"]
    floor = load(folder / "PREDICTION.json")["local_floor"]["prediction"]
    look = {q["id"]: (n["span"], q["text"]) for n in catalogue for q in n["evidence"]}
    for d, e in zip(payload["draft"], floor["errors"], strict=True):
        assert d["location"] == e["location"] and d["category"] == e["category"]
        look[d["evidence_handle"]] = (e["location"], e["evidence"])
    reads = load(folder / "full/PROCESS.json")["reads"]
    read_lookup = {r["id"]: r for r in reads}
    if answer is None:
        answer = load(folder / "full/call_02/RESULT.json")
    proposed = []
    for edit in RT.entries(answer, "edits")[:RT.MAX_RECORDS]:
        if not isinstance(edit, dict):
            continue
        h = edit.get("evidence_handle")
        binding = look.get(h) if isinstance(h, str) else None
        sub = next((r["id"] for r in reads if binding and binding[0] == r["span"] and binding[1] in r["quote"]), None)
        proposed.append(dict(edit, evidence_handle=sub or h))
    result, _ = RT.update_draft(payload["draft"], {"edits": proposed}, read_lookup, additions_only=True)
    bound = {**look, **{k: (v["span"], v["quote"]) for k, v in read_lookup.items()}}
    return final_request, RT.native(result, bound, events), floor


def prepare():
    p = old.protocol()
    assert not (OUT / "PROTOCOL_FROZEN.json").exists() and not (OUT / "draws").exists()
    orig = {r["case"]: r for r in load(PARENT / "COHORT.json")}
    archived_ids = {v["response_id_sha"] for v in load(old.OUT / "RECEIPTS_HASHED.json").values() if v.get("response_id_sha")}
    manifest, rows, hashes = {}, [], {}
    taxonomy = None
    unknown = set(load(PARENT / "HISTORICAL_UNKNOWN_HASHES.json"))
    for previous in p["cases"]:
        case = previous["case"]
        assert sha(old.OUT / "inputs" / (case + ".json")) == previous["input_sha256"]
        bundle = load(old.OUT / "inputs" / (case + ".json"))
        source = orig[case]
        events = load(PARENT / previous["events"])
        assert sha(PARENT / previous["events"]) == previous["events_sha256"]
        raw = old.DATA / source["path"]
        original_events = policy.public_events(raw.read_bytes(), previous["raw_blob"])
        assert original_events == [{k: e[k] for k in ("span_id", "name", "content")} for e in events]
        desc = policy.descriptor(bundle, events)
        manifest[case] = desc
        t = {k: bundle["packet"][k] for k in ("categories", "definitions")}
        if taxonomy is not None:
            assert t == taxonomy
        taxonomy = t
        reqs = {}
        prefix = old.prefix_for(case)
        assert prefix == previous["prefix"]
        peer_six = base.verify_origin(RT, ORIGINAL / "cases" / case / "full/call_01")
        peer_prefix = prefix[:5] + [dict(role="full", index=1, request=peer_six["request_hash"], response=peer_six["files"]["WIRE_RESPONSE_1.json"], tokens=peer_six["logical_tokens"])]
        for mode, root in (("peer", ORIGINAL), ("schema", PARENT)):
            folder = root / "cases" / case
            req, replay, floor = archived(root, case, events)
            archived_rec = base.verify_origin(RT, folder / "full/call_02")
            archived_ids.add(RT.digest(load(folder / "full/call_02/WIRE_RESPONSE_1.json")["id"]))
            assert RT.digest(base.TRANSPORT.prepare(req)[0]) == archived_rec["request_hash"]
            assert floor == bundle["floor"] and replay == load(folder / "PREDICTION.json")["full"]["prediction"]
            reqs[mode] = req
        for mode, old_name in (("old_full", "full"), ("old_no_endpoint", "no_endpoint")):
            req = old.verdict.request(bundle["packet"], old_name)
            assert RT.digest(base.TRANSPORT.prepare(req)[0]) == previous["requests"][old_name]["hash"]
            reqs[mode] = req
        for mode in ARMS[4:]:
            req, _, _ = policy.materialize(desc, original_events, taxonomy, mode)
            RT.reject_gold(json.loads(req["messages"][1]["content"]))
            assert req == policy.materialize(desc, events, taxonomy, mode)[0]
            reqs[mode] = req
        prefix_cost = sum(i["tokens"] for i in prefix)
        peer_cost = sum(i["tokens"] for i in peer_prefix)
        specs = {}
        for arm, req in reqs.items():
            body, reserve = base.TRANSPORT.prepare(req)
            h = RT.digest(body)
            assert h not in unknown and reserve <= 300000 and reserve + (peer_cost if arm == "peer" else prefix_cost) <= base.CAP
            target = OUT / "requests" / (h + ".json")
            if target.exists():
                assert req == load(target)
            else:
                save(target, req)
            if h in hashes:
                assert hashes[h] == case
            hashes[h] = case
            specs[arm] = dict(hash=h, reserve=reserve)
        rows.append(dict(case=case, reference_case=previous["reference_case"], events=previous["events"], events_sha256=previous["events_sha256"],
                         raw_blob=previous["raw_blob"], indexed_input=RT.digest(desc), prefix=prefix, alternative_peer_sixth=peer_prefix[-1],
                         prefix_tokens=prefix_cost, peer_prefix_tokens=peer_cost, requests=specs))
    save(OUT / "PUBLIC_INDEX.json", dict(taxonomy=taxonomy, cases=manifest))
    save(OUT / "PREVIOUS_IDS_HASHED.json", sorted(archived_ids))
    protocol = dict(cases=rows, folds=p["folds"], code=pins(), public_index_sha256=sha(OUT / "PUBLIC_INDEX.json"), archive_ids=sha(OUT / "PREVIOUS_IDS_HASHED.json"),
        cohort_sha256=sha(PARENT / "COHORT.json"), input_protocol=sha(old.OUT / "PROTOCOL.json"), upstream_main="bdffd3ccfeabd8c48f3844e0476269a8298c4bb4",
        draws=list(DRAWS), arms=list(ARMS), same_reply_indexed_ablations=list(VARIANTS), distinct_requests_per_draw=len(hashes),
        planned_physical_slots=len(hashes)*len(DRAWS), logical_calls_each=7, logical_token_cap=base.CAP, max_request_reserve=300000,
        model="deepseek-flash", temperature=0, max_output_tokens=4096, thinking="disabled",
        design="Two prospectively scheduled independent final-slot draws on all 117 GAIA traces. All matched configurations pay six verified prefix calls plus the final call. Peer uses its own original sixth call; other arms share the schema-fixed six. Reissue byte-identical original peer and schema requests, plus the preceding full and no-endpoint requests. Indexed learners see public task/output evidence and coordinate-only hypotheses, with no model-authored hypothesis descriptions. Local proof-selected predictions never inspect the reference labels or Sauron mapping.",
        action="Split challenges to identified draft entries from open additions. Short integer atoms reconstruct byte-for-byte from the original benchmark. Remove an entry only for conflicting located evidence at another span; add using a second source or an explicit matching returned execution error. Two-source joint findings require a separate observed outcome. Local arm removes the cross-source requirement in both prompt and decoder. Endpoint ablation removes the dedicated packet; incidental local mentions can remain. Same-reply ablations suppress new pairs, suppress removals, remove joint groups, relax cross-source checking, or require earlier specialist agreement for additions. Limits six additions and three drops.",
        criteria="Primary native-output joint recall and pair precision, per-trace macro. Compare full indexed against fresh schema in each draw on all117 and fixed77; require strictly higher joint and nondecreasing precision in all four comparisons for promotion. Report original peer, archived references, individual mechanisms and failures. Other components are exploratory until separately confirmed. Independent draws share public tasks and six frozen replies. They assess service response stability, not unseen-task generalization.",
        external_mapping="Secondary, symmetric scoring sensitivity from Sauron Appendix D.3 (https://arxiv.org/html/2610.17724v1). Map reasoning/planning Step to last model attributed to that step, otherwise nearest preceding model; reasoning/planning Tool to preceding model. For system categories map Step to first tool in step. Keep unmappable spans; deduplicate pairs. Our interpretation assigns a nested call to its closest Step ancestor in public ordering. Apply to every method including peer, schema and earlier archives; apply unchanged official scorer against original gold. Never use this secondary projection in native promotion.",
        audit="Hash all predictions before scoring. Cross-check the official fixed scorer, an independent implementation, all public evidence offsets and reconstructed indexed request bodies. Share only indices, categories, validation results and hashes. With one malformed official label retain the registered syntax-only fix for full117 and present raw-CLI116 separately.",
        accounting="Identical final bodies within a trace share one physical response per draw; each configuration is charged its own logical prefix. Prescheduled draws have separate real service IDs; never reuse a final response across draws. Uncertain outcomes are not resent and reserve the maximum liability; a later draw with the same unresolved digest abstains. Malformed or failed finals keep the known draft; retain all tasks. RMB billing unverified.")
    save(OUT / "PROTOCOL.json", protocol)
    save(OUT / "PROTOCOL_FROZEN.json", dict(sha256=sha(OUT / "PROTOCOL.json")))
    print("registered", len(rows), "traces", len(hashes), "distinct requests per draw", len(archived_ids), "prior IDs", flush=True)


def plan():
    p = load(OUT / "PROTOCOL.json")
    assert sha(OUT / "PROTOCOL.json") == load(OUT / "PROTOCOL_FROZEN.json")["sha256"] and p["code"] == pins()
    assert p["public_index_sha256"] == sha(OUT / "PUBLIC_INDEX.json") and p["archive_ids"] == sha(OUT / "PREVIOUS_IDS_HASHED.json")
    return p


def journal(draw, h):
    return OUT / "draws" / draw / "network" / h / "api.json"


def snapshot(draw, h):
    file = journal(draw, h)
    if (file.parent / "SKIPPED.json").exists():
        assert not file.exists() and draw == "B" and snapshot("A", h)[0]["status"] != "COMPLETE"
        return {"status": "NOT_SENT_PRIOR_UNRESOLVED", "request_hash": h, "reserved_tokens": 0}, {}
    rec, = load(file)["receipts"]
    assert rec["request_hash"] == h and not rec["automatic_retry"]
    if rec["status"] == "COMPLETE":
        return base.receipt(OUT / "draws" / draw, h)
    assert rec["status"] in ("UNKNOWN", "IN_FLIGHT", "REJECTED_INPUT_LIMIT")
    return rec, {}


def live(workers):
    p = plan()
    os.environ["COREX_ENV_FILE"] = str(ROOT / ".env")
    configure()
    jobs = {v["hash"]: v["reserve"] for r in p["cases"] for v in r["requests"].values()}
    assert len(jobs) == p["distinct_requests_per_draw"]
    def dispatch(draw, h):
        path = journal(draw, h)
        if not path.exists() and not (path.parent / "SKIPPED.json").exists():
            if draw == "B" and snapshot("A", h)[0]["status"] != "COMPLETE":
                save(path.parent / "SKIPPED.json", {"prior_unresolved": h})
            else:
                req = load(OUT / "requests" / (h + ".json"))
                body, reserve = base.TRANSPORT.prepare(req)
                assert RT.digest(body) == h and reserve == jobs[h]
                client = RT.HTTPDiagnosisProvider(HTTPConfig(dry_run=False, max_calls=1, max_total_tokens=reserve, max_output_tokens=4096,
                    timeout_seconds=120, journal_path=str(path), retain_response_body=True))
                try:
                    client.generate(req)
                except (ValueError, RuntimeError):
                    snapshot(draw, h)
        return snapshot(draw, h)[0]["status"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for draw in DRAWS:
            schedule = sorted(jobs, key=lambda h: RT.digest([draw, "balanced-slot-order", h]))
            todo = [h for h in schedule if not journal(draw, h).exists() and not (journal(draw, h).parent / "SKIPPED.json").exists()]
            for i in range(0, len(todo), workers):
                chunk = todo[i:i+workers]
                status = list(pool.map(lambda h: dispatch(draw, h), chunk))
                print(draw, len(jobs)-len(todo)+i+len(status), "/", len(jobs), dict(Counter(status)), flush=True)
                if len(status) >= 3 and all(s not in ("COMPLETE", "NOT_SENT_PRIOR_UNRESOLVED") for s in status):
                    raise RuntimeError("Service unavailable for entire block; check before further dispatch")
            assert all(journal(draw, h).exists() or (journal(draw, h).parent / "SKIPPED.json").exists() for h in jobs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "live"))
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 25))
    args = parser.parse_args()
    prepare() if args.stage == "prepare" else live(args.workers)
