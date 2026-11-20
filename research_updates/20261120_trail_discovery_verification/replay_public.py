"""Rebuild exact DeepSeek requests and rerun the editing policy from the public traces and numeric records."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def expose(events, budget=48000):
    lengths = [len(e["content"]) for e in events]
    available = min(budget, sum(lengths))
    # Water-fill all spans, assigning the last single characters in original trace order.
    left, right = 0, max(lengths)
    while left < right:
        middle = (left+right+1)//2
        if sum(min(middle,n) for n in lengths) <= available:
            left = middle
        else:
            right = middle-1
    amounts = [min(left,n) for n in lengths]
    rest = available - sum(amounts)
    rows = []
    for i, (event,n) in enumerate(zip(events,amounts)):
        text = event["content"]
        if rest and n<len(text):
            rest -= 1
            n += 1
        if n==len(text):
            pieces = [[0,text]]
        else:
            head, tail = (n+1)//2, n//2
            pieces = [[0,text[:head]]] if head else []
            if tail:
                pieces.append([len(text)-tail,text[-tail:]])
        rows.append(dict(event=i,actor=event["name"],pieces=pieces))
    assert rest==0
    return rows


def verify(release, previous, traces, export):
    sys.path.insert(0, str(previous/"scripts"))
    import front
    loader = importlib.util.spec_from_file_location("discovery_policy",Path(__file__).with_name("policy.py"))
    policy = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(policy)
    catalog = front.protocol(previous)["cases"]
    taxonomy = json.loads((previous/"TAXONOMY.json").read_bytes())
    cats = taxonomy["categories"]
    matrix = json.loads((release/"PUBLIC_PATHS.json").read_bytes())
    checked, accepted, anchors = 0, 0, 0
    for spec in catalog:
        c = spec["case"]
        events = front.events_for(traces,spec)
        rows = expose(events)
        record = matrix[spec["raw_blob"]]
        assert digest(canonical(rows)) == record["source_hash"]
        ids = [e["span_id"] for e in events]
        positions = {key:i for i,key in enumerate(ids)}
        trace = SimpleNamespace(events=[{"identifier":s} for s in ids])
        def pairs(values):
            return [[ids[i],cats[cat]] for i,cat in values]
        def bind(event, quote):
            if type(event) is not int or not isinstance(quote,str) or not 0 <= event < len(events):
                return None
            text = events[event]["content"]
            offset = text.find(quote)
            if not 4 <= len(quote) <= 220 or offset<0 or text.find(quote,offset+1)>=0:
                return None
            if not any(start <= offset and offset+len(quote) <= start+len(s) for start,s in rows[event]["pieces"]):
                return None
            return [event, offset, len(quote), digest(quote.encode())]
        def literal(ref):
            nonlocal anchors
            if ref is None:
                return None
            i,start,n,h = ref
            text = events[i]["content"][start:start+n]
            assert bind(i,text) == ref and digest(text.encode()) == h
            anchors += 1
            return text
        for d,v in record["draws"].items():
            src = dict(sources=rows,categories=cats,definitions=taxonomy["definitions"])
            floor = pairs(v["floor"])
            draft = {f"D{i}":a for i,a in enumerate(floor)}
            shown = policy.public_pairs(draft,positions)
            def check_request(stage, prompt, packet):
                nonlocal checked
                body = dict(model="deepseek-flash",temperature=0.0,max_tokens=4096,
                    thinking={"type":"disabled"},response_format={"type":"json_object"},
                    messages=[dict(role="system",content=prompt),dict(role="user",content=canonical(packet).decode())])
                raw = canonical(body)
                assert digest(raw) == v["request_hashes"][stage]
                checked += 1
                if export:
                    folder = export/d/c
                    folder.mkdir(parents=True,exist_ok=True)
                    (folder/(stage+".json")).write_bytes(raw)
            for reader, found in v["discoveries"].items():
                packet = dict(src,draft=shown) if reader=="visible" else src
                check_request(reader,policy.DISCOVERY+(policy.DRAFT_VISIBLE if reader=="visible" else ""),packet)
                nominations = {"findings":[{"event":i,"category":cats[a]} for i,a in found]}
                assert policy.ordered_pairs(nominations,trace,cats)==pairs(found)
            for arm, s in v["review"].items():
                reader = "visible" if arm=="visible_graph" else "blind"
                found = [] if arm=="expert_graph" else pairs(v["discoveries"][reader])
                pool = policy.make_pool(floor,found,pairs(v["extra"]),positions,cats,c+d)
                packet = dict(src,draft=shown,offers=policy.public_pairs(pool,positions))
                check_request(arm,policy.REVIEW+(policy.INDEPENDENT if arm=="blind_direct" else policy.CONTEST),packet)
                observed = []
                for item in s["verdicts"]:
                    ef = item["effect"]
                    observed.append(dict(offer=item["offer"],action=item["action"],kind=item["kind"],
                        old=item["old"],at_quote=literal(item["at"]), old_quote=literal(item["before"]),
                        effect_event=ef[0] if ef else None, effect_quote=literal(ef)))
                restored = policy.read_verdicts({"verdicts":observed},pool,draft,positions,bind)
                assert restored == s["verdicts"]
                values, edits = policy.edits(draft,pool,restored)
                assert digest(canonical(values)) == s["decision_hash"] and edits==s["applied"]
                accepted += len(edits)
    assert len(catalog)==len(matrix)==117 and checked==1404
    print(f"Rebuilt {checked} exact requests, validated {anchors} original-text coordinates and reproduced {accepted} edits.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--release",type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument("--export-requests",type=Path)
    args = cli.parse_args()
    verify(args.release,args.reference,args.traces,args.export_requests)
