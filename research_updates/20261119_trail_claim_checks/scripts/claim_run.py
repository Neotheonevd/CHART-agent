"""Register and run the matched TRAIL counterevidence/accusation factorial."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/trail_claim_checks117_20261119_01"
sys.path.insert(0, str(HERE))
import claims
sys.path.insert(0, str(HERE.parent / "trail_source_transfer_20261119"))
import experiment as previous
from experiment import RT, ab, base, HTTPConfig, load, save, sha
from portable_transfer import read_wire, util

SOURCE = previous.OUT / "release_download"
DRAWS = ("E", "F")
ARMS = ("peer", *claims.MODES)


def source():
    previous.plan()
    pins = load(previous.OUT / "GITHUB_results.json")
    assert pins["revision"] == "07b9e3c87172679d11175eb2dc6329ce3a285832"
    for path in ("PROTOCOL.json", "PUBLIC_INDEX.json", "PRIOR_CITATIONS.json", "RECEIPTS_HASHED.json", "PREVIOUS_IDS_HASHED.json"):
        assert base.blob((SOURCE / path).read_bytes()) == pins["checked_blobs"]["research_updates/20261119_trail_source_transfer/" + path]
    return load(SOURCE / "PROTOCOL.json"), load(SOURCE / "PUBLIC_INDEX.json"), load(SOURCE / "PRIOR_CITATIONS.json")


def code_hashes():
    return {str(p.relative_to(ROOT)).replace(os.sep,"/"): sha(p) for p in
            (Path(__file__), Path(claims.__file__), Path(claims.prior.__file__), Path(claims.prior.policy.__file__),
             Path(ab.__file__), Path(previous.__file__))}


def prepare():
    history, index, intervals = source()
    if (OUT / "PROTOCOL_FROZEN.json").exists():
        raise FileExistsError("A frozen study already exists")
    old_ids = set(load(SOURCE / "PREVIOUS_IDS_HASHED.json"))
    for draw in load(SOURCE / "RECEIPTS_HASHED.json")["draws"].values():
        old_ids.update(row["response_id_sha"] for row in draw.values() if row["response_id_sha"])
    coords, owners = [], {}
    raw_directory = ab.old.DATA / "benchmarking/data/GAIA"
    for row in history["cases"]:
        case = row["case"]
        desc, events = util.raw_case(raw_directory, row, index)
        specs, shared_user = {}, None
        for mode in ARMS:
            if mode == "peer":
                h = row["requests"][mode]["hash"]
                request = load(previous.OUT / "requests" / (h + ".json"))
            else:
                request, *_ = claims.build(desc, intervals[case], events, index["taxonomy"], mode)
                user = request["messages"][1]
                assert user["role"] == "user"
                RT.reject_gold(json.loads(user["content"]))
                if shared_user is not None:
                    assert shared_user == user
                shared_user = user
            body, reserve = base.TRANSPORT.prepare(request)
            h = RT.digest(body)
            if mode in ("peer", "anchor"):
                assert row["requests"][mode] == dict(hash=h, reserve=reserve)
            assert h not in owners or owners[h] == case
            owners[h] = case
            prefix = row["peer_prefix_tokens" if mode == "peer" else "prefix_tokens"]
            assert reserve <= 300000 and prefix + reserve <= base.CAP
            dest = OUT / "requests" / (h + ".json")
            if dest.exists():
                assert request == load(dest)
            else:
                save(dest, request)
            specs[mode] = dict(hash=h, reserve=reserve)
        coords.append({**{k:row[k] for k in ("case","reference_case","raw_blob","events","events_sha256",
                                              "indexed_input","prefix_tokens","peer_prefix_tokens")},
                       "user_evidence_sha256":RT.digest(shared_user), "requests":specs})
    save(OUT / "PAST_IDS_HASHED.json", sorted(old_ids))
    p = dict(cases=coords, folds=history["folds"], draws=DRAWS, arms=ARMS, code=code_hashes(),
             previous=sha(SOURCE / "PROTOCOL.json"), previous_ids=sha(OUT / "PAST_IDS_HASHED.json"),
             public_index=sha(SOURCE / "PUBLIC_INDEX.json"), citations=sha(SOURCE / "PRIOR_CITATIONS.json"),
             physical_per_draw=len(owners), model="deepseek-flash", thinking="disabled", temperature=0,
             output_limit=4096, logical_calls=7, logical_token_cap=base.CAP,
             design="117 official GAIA traces, same historical first six responses and independent new seventh responses within E/F. Peer keeps its own previous sixth call. Four experimental arms receive byte-identical user evidence, original taxonomy, legacy draft and anchors. Arms form a two-by-two change in both final instructions and the corresponding acceptance rule. Previous rounds informed design, so this is repeated development evaluation.",
             withdrawal="Withdraw on affirmative evidence tied to the earlier cited material, without requiring a new charge at a rival span. Distinguish a documented relay, fulfillment of the specific obligation at the relevant time, and a later duplicate of the same resource use. Use a visible event role, actual linkage or a shared concrete identifier/three-word phrase; retain unresolved charges.",
             accusation="Require a separately supported new finding, based on an explicit typed tool failure, observed effect, source obligation or later repeated work. Prior nomination alone confers no eligibility. An accepted joint pair still requires the previous group-level conditions.",
             estimands="Report effects of withdraw and accuse under both settings of the other, their interaction and paired gained/lost true and false pairs. Re-decode each combined real response with each switch removed and both removed to isolate deterministic rule effects; this is separate from the separately sampled factorial arms.",
             promotion="Require combined to strictly beat BOTH freshly drawn peer and unmodified anchor on official raw-coordinate macro joint with no decrease in macro pair precision on both all117 and predeclared confirm77 in both draws. Report total false positives/negatives, paired bootstrap intervals, unpatched116 and secondary Sauron mapping. No scoring labels in planning or prediction.",
             accounting="Every seventh request charged against the same trajectory cap. Exact-identical requests may share within a single draw only. Every other request is new, checked against prior service IDs. Record failed/unknown attempts and leave their allowance charged; unknown dispatches are not retried. CNY requires a supplier bill.")
    save(OUT / "PROTOCOL.json", p)
    save(OUT / "PROTOCOL_FROZEN.json", {"sha256":sha(OUT / "PROTOCOL.json")})
    print("Registered", len(coords), "traces,", 2*len(owners), "final requests;", sha(OUT / "PROTOCOL.json"), flush=True)


def plan():
    p = load(OUT / "PROTOCOL.json")
    assert sha(OUT / "PROTOCOL.json") == load(OUT / "PROTOCOL_FROZEN.json")["sha256"]
    assert code_hashes() == p["code"] and sha(OUT / "PAST_IDS_HASHED.json") == p["previous_ids"]
    return p


def directory(draw, key):
    return OUT / "draws" / draw / key


def outcome(draw, h):
    dest = directory(draw,h)
    if (dest / "SKIPPED.json").is_file():
        assert draw == "F" and not (dest / "api.json").exists()
        assert outcome("E", h)[1]["status"] != "COMPLETE"
        return {}, dict(status="NOT_SENT_AFTER_UNKNOWN",reserved_tokens=0)
    return read_wire(dest, h, "deepseek-flash")


def live(workers):
    p = plan()
    assert (OUT / "GITHUB_protocol.json").is_file()
    os.environ["COREX_ENV_FILE"] = str(ROOT / ".env")
    previous.configure()
    jobs = {v["hash"]:v["reserve"] for r in p["cases"] for v in r["requests"].values()}
    assert len(jobs) == p["physical_per_draw"]
    def submit(draw, h):
        dest = directory(draw,h)
        if not any((dest/name).exists() for name in ("api.json","SKIPPED.json")):
            if draw == "F" and outcome("E",h)[1]["status"] != "COMPLETE":
                save(dest / "SKIPPED.json", {"not_resent":h})
            else:
                req = load(OUT / "requests" / (h + ".json"))
                body, reserve = base.TRANSPORT.prepare(req)
                assert RT.digest(body) == h and reserve == jobs[h]
                client = RT.HTTPDiagnosisProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=reserve,
                    max_output_tokens=4096,timeout_seconds=120,journal_path=str(dest / "api.json"),retain_response_body=True))
                try:
                    client.generate(req)
                except (ValueError,RuntimeError):
                    if not (dest / "api.json").is_file():
                        raise
        return outcome(draw,h)[1]["status"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for draw in DRAWS:
            order = sorted(jobs,key=lambda h: RT.digest([draw, "separate-claims", h]))
            for start in range(0,len(order),workers):
                chunk = order[start:start+workers]
                statuses = Counter(pool.map(lambda h: submit(draw,h), chunk))
                print(draw, start+len(chunk), "/", len(jobs), dict(statuses), flush=True)
                if len(chunk) >= 3 and not (statuses["COMPLETE"] or statuses["NOT_SENT_AFTER_UNKNOWN"]):
                    raise RuntimeError("Provider block did not complete; no further dispatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare","live"))
    cli.add_argument("--workers", type=int, default=16, choices=range(1,25))
    a = cli.parse_args()
    if a.stage == "prepare":
        prepare()
    else:
        live(a.workers)
