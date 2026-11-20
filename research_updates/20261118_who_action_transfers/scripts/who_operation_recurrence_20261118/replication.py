"""Count distinct physical provider returns at identical wire inputs, excluding copied/cache rows."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import recurrence_entry as rt

b = rt.b
out = b.B.PROJECT/"runs/who_operation_recurrence184_20261118_01"
roots = {"project":b.B.PROJECT/"runs", "archive":b.B.ARCHIVE/"runs"}


def journals():
    files = {}
    for prefix, root in roots.items():
        for folder in sorted(root.glob('who*')):
            if folder.is_dir():
                for path in sorted(folder.rglob('api.json')):
                    loc = path.resolve()
                    assert loc.is_relative_to(root.resolve())
                    files[prefix+"/"+loc.relative_to(root).as_posix()] = loc
    return files


def inventory(files):
    return {name:b.sha(path) for name,path in files.items()}


def source_targets():
    rows = b.load(rt.parent.OUT/"PREDICTIONS.json")
    assert b.load(rt.parent.OUT/"AUDIT.json")["predictions_sha256"] == b.sha(rt.parent.OUT/"PREDICTIONS.json")
    targets = {}
    for r in rows:
        slots = [("seed",r["seed_charge"])] + [(x["stage"],x) for x in r["charges"]+r["arms"]["early_repair"]["added"]]
        for stage, c in slots:
            assert c["request"] not in targets
            targets[c["request"]] = dict(case=r["case"],stage=stage,primary=c["response"],tokens=c["tokens"])
    assert len(targets) == b.load(rt.parent.OUT/"AUDIT.json")["resources"]["early_repair"]["calls"]
    return targets


def prepare():
    files=journals()
    spec=dict(script_sha256=b.sha(Path(__file__)),journal_count=len(files), journal_inventory_sha256=b.entry.native.digest(inventory(files)),
              target_sha256=b.entry.native.digest(source_targets()),runs_scanned=list(roots),
              inclusion="All api.json files under who* run directories in the local project and historical research archive at freeze. Selection uses no correctness labels. Match the 515 distinct wire requests of retained80, not another method or near-matching prompt.",
              definition="Require a completed physical receipt, actual wire response and reconstructed request, exact request hash and model parameters, matching response identifier and token ledger. A different provider response ID at the exact input is a second observed draw; copied IDs, cached paths and identical logical replays are not draws. Report same-model-fingerprint availability separately. A complete independent run requires evidence for every needed slot and its actual dependent path.")
    target=out/"REPLICATION_PROTOCOL.json"
    with target.open("x",encoding="utf-8",newline="\n") as file:
        json.dump(spec,file,ensure_ascii=False,indent=2)
        file.write("\n")
    b.save(out/"REPLICATION_PROTOCOL_FROZEN.json",dict(sha256=b.sha(target)))
    print(spec["journal_count"])


def expected(req, stage):
    msgs=req["messages"]
    plain=stage in ("indexed","original")
    maximum=1024 if stage == "seed" or plain else 2048
    body=dict(model="deepseek-flash",messages=msgs,max_tokens=maximum,stream=False,thinking={"type":"disabled"})
    if not plain:
        body["response_format"]={"type":"json_object"}
    if not plain and stage != "seed":
        body["temperature"]=0
    return body,len(b.entry.native.canonical(msgs).encode("utf-8"))+256+maximum


def read_receipt(folder, ledger, receipt, target):
    if (receipt.get("dry_run") is not False or receipt.get("automatic_retry") is not False or
        receipt.get("http_status") != 200 or receipt.get("status") != "COMPLETE" or
        receipt.get("budget_overrun") or receipt.get("response_model_missing") or ledger.get("unknown_reserved_tokens")):
        return None,"incomplete_or_unverified"
    if (folder/"CACHE.json").exists() or not (folder/"REQUEST.json").is_file():
        return None,"cache_or_no_original_request"
    if len(ledger.get("receipts",[])) != 1 or ledger.get("calls") != 1:
        return None,"combined_ledger"
    body,reserve=expected(b.load(folder/"REQUEST.json"),target["stage"])
    assert b.entry.native.digest(body) == receipt["request_hash"] and reserve == receipt["reserved_tokens"]
    raw=(folder/receipt["wire_response_file"]).resolve()
    assert raw.is_relative_to(folder.resolve()) and b.sha(raw) == receipt["response_sha256"]
    w=b.load(raw)
    assert w["id"] and w["id"] == receipt["response_id"]
    assert w["model"] == body["model"] == receipt["response_model"]
    assert w["usage"] == receipt["usage"] and w["usage"]["total_tokens"] == ledger["used_tokens"] <= reserve
    assert w.get("system_fingerprint") == receipt.get("system_fingerprint")
    content=w["choices"][0]["message"]["content"]
    assert isinstance(content,str)
    return dict(identifier=w["id"],response=b.sha(raw),content=hashlib.sha256(content.encode()).hexdigest(),
                fingerprint=w.get("system_fingerprint"),tokens=ledger["used_tokens"],wire=b.entry.native.digest(w)),"physical"


def audit():
    spec=b.load(out/"REPLICATION_PROTOCOL.json")
    assert b.sha(out/"REPLICATION_PROTOCOL.json") == b.load(out/"REPLICATION_PROTOCOL_FROZEN.json")["sha256"]
    files=journals();targets=source_targets()
    assert spec["script_sha256"]==b.sha(Path(__file__)) and spec["target_sha256"]==b.entry.native.digest(targets)
    assert spec["journal_inventory_sha256"]==b.entry.native.digest(inventory(files))
    instances=defaultdict(dict);ignored=Counter();matches=Counter()
    for filename, path in files.items():
        ledger=b.load(path)
        for rec in ledger.get("receipts",[]):
            key=rec.get("request_hash")
            if key not in targets:
                continue
            matches[key]+=1
            event,kind=read_receipt(path.parent,ledger,rec,targets[key])
            if not event:
                ignored[kind]+=1
                continue
            ident=event.pop("identifier")
            existing=instances[key].get(ident)
            if existing:
                assert event["wire"] == existing["wire"]
                ignored["copied_provider_response"]+=1
            else:
                instances[key][ident]=event
    results, coverage = [], defaultdict(list)
    for key, target in targets.items():
        pool=list(instances[key].values())
        held=[v for v in pool if v["response"]==target["primary"]]
        assert len(held) == 1 and held[0]["tokens"]==target["tokens"],(target["case"],target["stage"],len(pool))
        original,=held
        others=[v for v in pool if v is not original]
        same=[v for v in others if original["fingerprint"] and v["fingerprint"]==original["fingerprint"]]
        coverage[target["case"]].append(bool(same))
        results.append(dict(case=target["case"],stage=target["stage"],request=key,primary=target["primary"],
                            actual_draws=len(pool),distinct_alternate=len(others),same_fingerprint=len(same),
                            changed_content=sum(v["content"]!=original["content"] for v in others),
                            alternate_wire_digests=sorted(v["response"] for v in others)))
    data=dict(passed=True,scanned_journals=len(files), target_slots=len(results),verified_primary=len(results),
              matching_journal_receipts=sum(matches.values()),ignored=dict(ignored),case_count=len(coverage),
              slots_with_second_draw=sum(bool(s["distinct_alternate"]) for s in results),
              distinct_alternate_returns=sum(s["distinct_alternate"] for s in results),
              cases_with_any_same_fingerprint_slot=sum(any(v) for v in coverage.values()),
              cases_with_all_original_slots_repeated=sum(all(v) for v in coverage.values()),
              unchanged_path_condition="Even full slot coverage requires actually rerunning the policy on those alternate returns to verify the dependent prompts.",
              physical_new_calls=0,protocol_sha256=b.sha(out/"REPLICATION_PROTOCOL.json"),per_slot=results)
    b.save(out/"REPLICATION_COVERAGE.json",data)
    print(json.dumps({k:v for k,v in data.items() if k not in ("per_slot","unchanged_path_condition","protocol_sha256")}))


if __name__=="__main__":
    actions={"prepare":prepare,"audit":audit}
    args=argparse.ArgumentParser();args.add_argument("phase",choices=actions)
    actions[args.parse_args().phase]()
