"""Trace which gold steps acquired source text, then count real nominations and final decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import windows
from verify import CELLS, digest, encoded, read, write_once


def subtract(spans, extra):
    remain = list(spans)
    for start, end in sorted(extra):
        if not any(a <= start < end <= b for a,b in remain):
            raise ValueError("Added excerpt was already removed or is outside the observed source")
        remain = [(u,v) for a,b in remain for u,v in (
            [(a,b)] if end <= a or start >= b else [(a,start),(end,b)]) if u < v]
    return remain


def acquire(out, prior, kit):
    cases = read(out/"PREDICTIONS.json")
    meters = read(out/"METERS.json")["cells"]
    public = read(kit/"inputs/public.json")
    coordinates = {}
    for cell in CELLS:
        draw = cell[0]
        before = {m["case"]:m for m in meters[cell] if m["stage"] == "before"}
        coordinates[cell] = {}
        for row in cases[cell]:
            c, p = row["case"], row["proposal"]
            if not p:
                assert c not in before
                continue
            m = before[c]
            if m["origin"] == "archived":
                bank = prior/(draw+"_control")/"wire_bank/historical"
                body = read(bank/"requests"/(m["request"]+".json"))
                reply = (bank/"responses"/(m["response"]+".json")).read_bytes()
            else:
                slot = out/"bank"/draw/c/m["origin"]/f"slot_{m['ordinal']:02d}"
                body = read(slot/"REQUEST.json")
                (journal,) = slot.glob("attempt_*/api.json")
                (receipt,) = read(journal)["receipts"]
                reply = (journal.parent/receipt["wire_response_file"]).read_bytes()
            messages = body["messages"]
            request = dict(model="deepseek-flash",messages=messages,max_tokens=2048,stream=False,
                           thinking={"type":"disabled"},temperature=0,response_format={"type":"json_object"})
            assert digest(encoded(request)) == p["request"] == m["request"] and digest(reply) == m["response"]
            nominated = json.loads(json.loads(reply)["choices"][0]["message"]["content"])["alternative_step"]
            assert type(nominated) is int and nominated == p["alternative_step"]
            payload = json.loads(messages[-1]["content"])
            assert payload["reference_task_answer"] == ""
            visible = windows.visible(payload, public[c]["history"])
            coordinates[cell][c] = dict(request=m["request"], response=m["response"],
                catalog=sorted({e["step"] for e in payload["step_catalog"]}), after={str(i):s for i,s in enumerate(visible) if s})
        assert set(coordinates[cell]) == set(before)
    write_once(out/"SOURCE_INTERVALS.json", encoded(coordinates))


def analyze(release, kit):
    raw, cases = read(release/"SOURCE_INTERVALS.json"), read(release/"PREDICTIONS.json")
    public, labels = read(kit/"inputs/public.json"),read(kit/"scoring/labels.json")
    calls = read(release/"METERS.json")["cells"]
    golden = lambda c:int(labels[c]["mistake_step"])
    cells, flags = {}, {}
    for cell in CELLS:
        bills = {m["case"]:m for m in calls[cell] if m["stage"] == "before"}
        assert set(bills) == set(raw[cell])
        tally = Counter()
        flags[cell] = {}
        for r in cases[cell]:
            c, p = r["case"],r["proposal"]
            if p is None:
                assert c not in bills
                continue
            d = raw[cell][c]
            assert d["request"] == bills[c]["request"] == p["request"] and d["response"] == bills[c]["response"]
            history = public[c]["history"]
            old = {}
            for i,spans in d["after"].items():
                step = int(i)
                assert 0 <= step < len(history) and spans == [list(v) for v in windows.intervals([tuple(x) for x in spans])]
                assert all(0 <= a < b <= len(history[step]["content"]) for a,b in spans)
                extra = [(a["left"],a["right"]) for a in p["added"] if a["step"] == step]
                kept = subtract(spans,extra)
                if kept:
                    old[step] = kept
            assert len(old) == p["before_visible_steps"] and len(d["after"]) == p["after_visible_steps"]
            for s in p["added"]:
                step,l,h = s["step"],s["left"],s["right"]
                assert str(step) in d["after"] and digest(history[step]["content"][l:h].encode()) == s["text_sha256"]
            g = golden(c)
            flags[cell][c] = dict(gold=g, original=p["parent_request"], request=d["request"], catalog=g in d["catalog"],
                gold_source_before=g in old, gold_source_after=str(g) in d["after"],
                appended=any(s["step"] == g for s in p["added"]), seed_step=(r["seed"] or {}).get("step") == g,
                nominee_step=p["alternative_step"] == g, final_step=(r["final"] or {}).get("step") == g)
            f = flags[cell][c]
            tally.update(before_calls=1, gold_in_catalog=f["catalog"], gold_text_before=f["gold_source_before"],
                         gold_text_after=f["gold_source_after"], appended_gold=f["appended"],
                         first_show_gold=not f["gold_source_before"] and f["gold_source_after"],
                         nomination_exact=f["nominee_step"], final_step_exact=f["final_step"])
        cells[cell] = dict(tally)
    matched = {}
    for draw in "ACF":
        original = flags[draw+"_parent"]
        for mode in (("linked",) if draw == "F" else ("fold","chronological","linked")):
            candidate = flags[draw+"_"+mode]
            counts = {}
            for c in sorted(original.keys() & candidate.keys()):
                a,b = original[c],candidate[c]
                if a["request"] != b["original"]:
                    continue
                assert a["gold_source_after"] == b["gold_source_before"] and a["seed_step"] == b["seed_step"]
                bucket = ("first_show_gold" if not b["gold_source_before"] and b["gold_source_after"] else
                          "more_gold_text" if b["appended"] else "no_added_gold_text")
                for name in ("all",bucket,"seed_step_wrong" if not a["seed_step"] else "seed_step_right"):
                    t = counts.setdefault(name,Counter())
                    t.update(n=1,alternative_newly_right=b["nominee_step"] and not a["nominee_step"],
                             alternative_newly_wrong=a["nominee_step"] and not b["nominee_step"],
                             final_step_newly_right=b["final_step"] and not a["final_step"],
                             final_step_newly_wrong=a["final_step"] and not b["final_step"])
            matched[draw+"_"+mode] = {k:{metric:int(value) for metric,value in v.items()} for k,v in counts.items()}
    return dict(intervals_sha256=digest((release/"SOURCE_INTERVALS.json").read_bytes()),
                predictions_sha256=digest((release/"PREDICTIONS.json").read_bytes()),cells=cells,matched=matched,
                scope="Pair only identical original proposal request hashes. Source visibility means that at least one original character of that step was shown in the substantive excerpt fields. The step catalog and final correctness are separate measurements. Gold steps enter only after inference.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release",type=Path,required=True)
    ap.add_argument("--kit",type=Path,required=True)
    ap.add_argument("--prior",type=Path,help="Local historical raw bank, only for recovering source coordinates")
    args = ap.parse_args()
    if args.prior:
        acquire(args.release,args.prior,args.kit)
    result = analyze(args.release,args.kit)
    if args.prior:
        write_once(args.release/"SOURCE_NOMINATIONS.json",encoded(result))
    assert read(args.release/"SOURCE_NOMINATIONS.json") == result
    print("Verified native proposals and source coordinates", {c:v["before_calls"] for c,v in result["cells"].items()})
