"""Independently check TRAIL results from official files or sample new last-stage verdicts."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claims
if (HERE / "indexed_portable.py").exists():
    import indexed_portable as util
else:
    sys.path.insert(0, str(HERE.parent / "trail_indexed_20261119"))
    import portable as util
from location_protocol import mapped_pairs


def packet(root):
    p = util.read(root / "PROTOCOL.json")
    assert util.sha(root / "PROTOCOL.json") == util.read(root / "PROTOCOL_FROZEN.json")["sha256"]
    assert util.sha(root / "PUBLIC_INDEX.json") == p["public_index"]
    assert util.sha(root / "PRIOR_CITATIONS.json") == p["citations"]
    for file in (claims.__file__,claims.prior.__file__,claims.prior.policy.__file__):
        path = Path(file)
        pin, = (v for k,v in p["code"].items() if k.endswith("/" + path.name))
        assert util.sha(path) == pin
    return p, util.read(root / "PUBLIC_INDEX.json"), util.read(root / "PRIOR_CITATIONS.json")


def build_request(desc, intervals, events, tax, mode, row):
    req, _, atoms, _ = claims.build(desc, intervals, events, tax, mode)
    body = dict(model="deepseek-flash",messages=req["messages"],stream=False,temperature=0,max_tokens=4096,
                response_format={"type":"json_object"},thinking={"type":"disabled"})
    reserve = len(util.canonical(req["messages"])) + 256 + 4096
    assert row["requests"][mode] == {"hash":util.digest(body), "reserve":reserve}
    assert util.digest(req["messages"][1]) == row["user_evidence_sha256"]
    return req, body, reserve, atoms


def peer_from_trace(trace, desc, events, categories):
    draft = {(events[n]["span_id"], categories[c]) for n,c in desc["draft"]}
    for candidate in trace["edits"]:
        source = candidate.get("read")
        if source is None:
            continue
        n, start, end = source["node"], source["start"], source["end"]
        quote = events[n]["content"][start:end]
        assert 0 <= start <= end <= len(events[n]["content"])
        assert hashlib.sha256(quote.encode()).hexdigest() == source["quote_sha256"]
        cat = candidate["category"]
        if (candidate["add"] and candidate["reason_present"] and candidate["reported_node"] == n
                and cat is not None and (source["required_witness"] is None or source["required_witness"] == candidate["provided_witness"])
                and len(draft) < trace["capacity"]):
            draft.add((events[n]["span_id"], categories[cat]))
    return sorted(draft)


def decisions_for(mode):
    if mode == "both":
        return [("both", "both"), ("both_decode_withdraw","withdraw"), ("both_decode_accuse","accuse"), ("both_decode_anchor","anchor")]
    return [(mode,mode)]


def compare_modes():
    return {
        "withdraw_without_accuse": ("withdraw","anchor"), "withdraw_with_accuse": ("both","accuse"),
        "accuse_without_withdraw": ("accuse","anchor"), "accuse_with_withdraw": ("both","withdraw"),
        "both_vs_peer": ("both","peer"), "both_vs_anchor": ("both","anchor"),
        "both_vs_draft": ("both","draft"), "withdraw_vs_peer": ("withdraw","peer"),
        "accuse_vs_peer": ("accuse","peer"), "anchor_vs_peer": ("anchor","peer"),
        "decode_withdraw": ("both","both_decode_accuse"), "decode_accuse": ("both","both_decode_withdraw"),
        "decode_both": ("both","both_decode_anchor"),
    }


def passed(views, draws):
    comparisons = []
    for draw in draws:
        for fold in ("all","confirm"):
            data = views["native"][draw][fold]["methods"]
            for reference in ("peer","anchor"):
                delta = data["both"]["joint"] - data[reference]["joint"]
                precision = data["both"]["precision"] - data[reference]["precision"]
                comparisons.append(dict(draw=draw, fold=fold, reference=reference, joint_delta=delta, precision_delta=precision,
                                        passed=delta > 0 and precision >= 0))
    return {"passed":all(c["passed"] for c in comparisons), "comparisons":comparisons}


def verify(root, traces, labels):
    p, index, notes = packet(root)
    frozen = util.read(root / "FROZEN.json")
    assert all(util.sha(root/n) == h for n,h in frozen.items())
    pred, act, recorded = [util.read(root / n) for n in ("PREDICTIONS.json","ACTIVITY.json","VERDICTS.json")]
    meter, cases, scores = [util.read(root / n) for n in ("RECEIPTS_HASHED.json","CASES.json","SCORES.json")]
    prior = set(util.read(root / "PAST_IDS_HASHED.json"))
    assert util.sha(root / "PAST_IDS_HASHED.json") == p["previous_ids"]
    ids, known, rebuilt = set(), Counter(), Counter()
    for draw, ledger in meter["draws"].items():
        assert set(ledger) == {v["hash"] for r in p["cases"] for v in r["requests"].values()}
        for rec in ledger.values():
            if rec["status"] != "COMPLETE":
                continue
            ident = rec["response_id_sha"]
            assert ident and ident not in ids and ident not in prior and rec["model"] == p["model"]
            ids.add(ident)
            assert rec["prompt"] + rec["completion"] == rec["tokens"]
            known.update(prompt_tokens=rec["prompt"],completion_tokens=rec["completion"],total_tokens=rec["tokens"])
    assert all(known[k] == meter["known"][k] for k in known)
    per_case, measured = {}, {}
    for row in p["cases"]:
        c = row["case"]
        desc, ev = util.raw_case(traces,row,index)
        tax = index["taxonomy"]
        gold = util.gold_pairs(labels,c,cases[c]["label"],scores["categories"],scores["label_patch"])
        for mode in claims.MODES:
            _,_,_,atoms = build_request(desc,notes[c],ev,tax,mode,row)
            rebuilt["candidate_request_bodies"] += 1
            for draw in p["draws"]:
                for name,decoder in decisions_for(mode):
                    pairs, actions, stats = claims.decide(desc,notes[c],ev,tax,recorded[c][draw][mode],mode,decoder)
                    assert pairs == list(map(tuple,pred[c][draw][name]))
                    assert actions == act[c][draw][name]["actions"] and stats == act[c][draw][name]["filters"]
                    rebuilt["candidate_decisions"] += 1
                    if name == "both":
                        for edit in actions:
                            for i in [edit["at"], *edit["supports"]]:
                                a = atoms[i]
                                assert a["text"] == ev[a["node"]]["content"][a["start"]:a["end"]]
                                rebuilt["both_citations"] += 1
        for draw in p["draws"]:
            actual = peer_from_trace(recorded[c][draw]["peer"],desc,ev,tax["categories"])
            assert actual == list(map(tuple,pred[c][draw]["peer"]))
            rebuilt["peer_decisions"] += 1
            for mode in p["arms"]:
                rec = meter["draws"][draw][row["requests"][mode]["hash"]]
                prefix = row["peer_prefix_tokens" if mode == "peer" else "prefix_tokens"]
                assert prefix + rec["tokens"] + rec["unreported_reserve"] <= p["logical_token_cap"]
            for name, pairs in {"draft":pred[c]["draft"], **pred[c][draw]}.items():
                mapped, _ = mapped_pairs(pairs,desc,ev)
                for view, native in (("native",pairs),("mapped",mapped)):
                    found = set(map(tuple,native))
                    tp = len(gold & found)
                    entry = cases[c]["scores"][view][draw][name]
                    assert entry["tp"] == tp and entry["fp"] == len(found-gold) and entry["fn"] == len(gold-found)
                    assert math.isclose(entry["joint"], tp/len(gold) if gold else 0)
                    assert math.isclose(entry["precision"], tp/len(found) if found else 0)
                    sample = util.measurement(gold,found)
                    assert math.isclose(entry["location"], sample[2], abs_tol=1e-12)
                    per_case[view,draw,c,name] = entry
                    measured[view,draw,c,name] = sample
    for view, draws in scores["views"].items():
        for d, folds in draws.items():
            for fold, table in folds.items():
                cohort = table["cases"]
                assert len(cohort) == table["n"]
                for n, stat in table["methods"].items():
                    sub = [per_case[view,d,c,n] for c in cohort]
                    for k in ("joint","precision","location"):
                        assert math.isclose(sum(r[k] for r in sub)/len(sub), stat[k],abs_tol=1e-12)
                    independent = util.averages([measured[view,d,c,n] for c in cohort],scores["categories"])
                    assert math.isclose(independent["weighted_category_f1"],stat["category_f1"],abs_tol=1e-12)
                    for k in ("tp","fp","fn"):
                        assert sum(r[k] for r in sub)==stat[k]
                for k,(a,b) in compare_modes().items():
                    delta = table["comparisons"][k]
                    diff = {c:per_case[view,d,c,a]["joint"]-per_case[view,d,c,b]["joint"] for c in cohort}
                    assert set(delta["wins"]) == {c for c,v in diff.items() if v>0}
                    assert set(delta["losses"]) == {c for c,v in diff.items() if v<0}
                    assert math.isclose(sum(diff.values())/len(diff), delta["joint"],abs_tol=1e-12)
    assert passed(scores["views"],p["draws"]) == scores["promotion"]
    return {"verified_traces":len(p["cases"]), "unique_provider_replies":len(ids), "tokens":dict(known), **rebuilt,
            "scores_sha256":util.sha(root/"SCORES.json"), "promotion":scores["promotion"]["passed"]}


def fresh(args):
    from transport import HTTPConfig, HTTPDiagnosisProvider
    root = args.release
    p,index,notes = packet(root)
    rows = [r for r in p["cases"] if args.case in ("all",r["case"])]
    if not rows:
        raise ValueError("Unknown trace")
    args.out.mkdir(parents=True,exist_ok=True)
    spec = dict(protocol=util.sha(root/"PROTOCOL.json"),mode=args.mode,cases=[r["case"] for r in rows])
    lock = args.out/"PROTOCOL.json"
    if lock.exists():
        assert util.read(lock)==spec
    elif any(args.out.iterdir()):
        raise FileExistsError("Select an empty deployment directory")
    else:
        with lock.open("x",encoding="utf8") as f:
            json.dump(spec,f)
    predictions = {}
    for row in rows:
        c = row["case"]
        desc, ev = util.raw_case(args.traces,row,index)
        req, body, reserve, _ = build_request(desc,notes[c],ev,index["taxonomy"],args.mode,row)
        dest = args.out / c / "api.json"
        if not dest.exists():
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raise ValueError("Set DEEPSEEK_API_KEY in the calling environment for fresh inference")
            client = HTTPDiagnosisProvider(HTTPConfig(dry_run=False,response_mode="json_object",max_calls=1,max_total_tokens=reserve,
                max_output_tokens=4096,timeout_seconds=120,journal_path=str(dest),retain_response_body=True))
            assert client.prepare(req) == (body,reserve)
            try:
                client.generate(req)
            except (ValueError,RuntimeError):
                if not dest.is_file():
                    raise
        receipt, = util.read(dest)["receipts"]
        assert receipt["request_hash"] == util.digest(body)
        assert not receipt["dry_run"] and not receipt["automatic_retry"] and not receipt.get("budget_overrun")
        raw = {}
        if receipt["status"] == "COMPLETE":
            wire = dest.parent / receipt["wire_response_file"]
            assert util.sha(wire) == receipt["response_sha256"]
            response = util.read(wire)
            assert response["id"] == receipt["response_id"]
            assert response["model"] == receipt["response_model"] == body["model"]
            assert response["usage"]["total_tokens"] == receipt["usage"]["total_tokens"]
            if receipt.get("output_valid", True):
                raw = json.loads(response["choices"][0]["message"]["content"])
                assert util.digest(raw)==receipt["parsed_response_hash"]
        pairs,*_ = claims.decide(desc,notes[c],ev,index["taxonomy"],raw,args.mode)
        predictions[c] = {"pairs":pairs,"status":receipt["status"],"tokens":(receipt.get("usage") or {}).get("total_tokens")}
    util.save(args.out/"PREDICTIONS.json",predictions)
    return {"traces":len(predictions),"known_tokens":sum(r["tokens"] or 0 for r in predictions.values())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("verify","fresh"))
    cli.add_argument("--release",type=Path,default=HERE.parent)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--labels",type=Path)
    cli.add_argument("--mode",choices=claims.MODES,default="both")
    cli.add_argument("--case",default="all")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--write-check",action="store_true")
    args=cli.parse_args()
    if args.stage=="verify" and not args.labels or args.stage=="fresh" and not args.out:
        cli.error("Verification needs --labels and a new draw needs --out")
    result = verify(args.release,args.traces,args.labels) if args.stage=="verify" else fresh(args)
    if args.stage == "verify":
        proof = args.release / "OFFLINE_CHECK.json"
        if args.write_check and not proof.exists():
            with proof.open("xb") as stream:
                stream.write(util.canonical(result))
        if proof.exists():
            assert proof.read_bytes() == util.canonical(result)
    print(json.dumps(result, ensure_ascii=False),flush=True)
