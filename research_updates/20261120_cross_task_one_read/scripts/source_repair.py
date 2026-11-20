"""Fit a common evidence calibration from blinded reads and actual native Telecom outcomes."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import socket
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_policy as policy
import study_io as io

OFFICIAL = io.ROOT.parent / "ceri-research/src/tau2_v012_40f46d35"
DEPS = OFFICIAL.parent / "tau2_protocol_20261116/deps"
HELP = {
    "can_send_mms":"The actual MMS success/failure test.",
    "check_status_bar":"Status icons and connectivity indicators on the device.",
    "check_network_status":"Device network, radio and mobile data status fields.",
    "check_sim_status":"Status of the inserted SIM.",
    "check_apn_settings":"Configured access point and MMS endpoint values.",
    "check_wifi_calling_status":"Device Wi-Fi calling status and settings.",
    "check_app_permissions":"Current permissions of the messaging application.",
}
PLAN = """Two possible causes of the same failed MMS operation have been nominated.
The first repair addresses A, the second addresses B. Before any live observation,
write one source-specific binary question for EACH available tool about a
separating fact, including honest predictions for tests that cannot distinguish
the two. The terminal failure is already known. Use the tool name as the
source identifier at. Output {"questions":[...]}.""" + policy.CONTRACT


def native_code():
    sys.path.insert(0, str(io.NATIVE / "scripts"))
    import native_choice as native
    native.check(io.NATIVE, OFFICIAL)
    return native


def worlds():
    native = native_code()
    with patch.object(socket.socket, "connect", side_effect=AssertionError("offline native simulation")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("offline native simulation")):
        native.create_env, native.loaders, native.ToolCall, native.EnvFunctionCall = native.start(OFFICIAL, DEPS)
        for split in ("training", "evaluation"):
            cohort, starts = native.checkpoints(split)
            old = io.read(io.NATIVE / (split.upper() + "_COHORT.json"))
            assert old == cohort
            rows, texts = [], {}
            for sid, env in starts.items():
                cache = {}
                for a, b in combinations(native.FAULTS, 2):
                    for active in ((a,), (b,), (a,b)):
                        if active not in cache:
                            world = deepcopy(env)
                            for f in active:
                                native.inject(world, f)
                            observations = native.observations(world)
                            hashes = {}
                            for name, txt in observations.items():
                                digest = io.hash_bytes(txt.encode())
                                assert texts.setdefault(digest, txt) == txt
                                hashes[name] = digest
                            cache[active] = world, not native.healthy(world), hashes
                        world, failed, hashes = cache[active]
                        branch = native.native_paths(world, a, b)
                        rows.append(dict(state=sid, pair=[a,b], active=list(active), symptom=failed,
                            a_recovers=branch[a]["first"], b_recovers=branch[b]["first"],
                            both_ab=branch[a]["both"], both_ba=branch[b]["both"], receipts=hashes))
            for name, value in (("rows", rows), ("raw", texts)):
                io.save(io.OUT / "local_native" / (split+"_"+name+".json"), value)
            print("native", split, len(cohort), len(starts), len(rows), len(texts), flush=True)


def plan_questions(api, live, workers):
    native = native_code()
    assert set(HELP) == set(native.PROBES)
    pairs = list(combinations(native.FAULTS, 2))
    def one(pair):
        a, b = pair
        name = a + "__" + b
        payload = dict(A=a, B=b, checks=HELP)
        answer, meter = io.call(api, io.OUT / "wire/source_plans" / name, PLAN, payload, live)
        items = answer.get("questions")
        questions = {}
        for item in items if isinstance(items, list) else []:
            q = policy.checked_question(item, HELP)
            if q and q["at"] not in questions:
                questions[q["at"]] = q
        return name, dict(questions=questions, meter=meter)
    return dict(io.threaded(one,pairs,workers,"prospective native forecast"))


def inspect_sources(live, workers):
    api = io.enable_wire(live)
    plans = plan_questions(api, live, workers)
    io.save(io.OUT / "local_native/native_plans.json", plans)
    for split in ("training","evaluation"):
        worlds = io.read(io.OUT / "local_native" / (split+"_rows.json"))
        texts = io.read(io.OUT / "local_native" / (split+"_raw.json"))
        requests, by_world = {}, []
        for w in worlds:
            pair = "__".join(w["pair"])
            lookup = {}
            for tool, question in plans[pair]["questions"].items():
                receipt = w["receipts"][tool]
                payload = dict(question=question["question"],sources=[dict(id=0,text=texts[receipt])])
                ident = io.key(payload)
                requests.setdefault(ident, (receipt, payload))
                lookup[tool] = ident
            by_world.append(lookup)
        def answer_one(item):
            identity, (receipt, body) = item
            pieces = [dict(at=0,start=0,text=texts[receipt])]
            response, meter = io.call(api, io.OUT / "wire/source_reads" / identity, policy.ANSWER, body, live)
            answer, where = policy.verify_answer(response, pieces)
            return identity, dict(answer=answer, where=where, meter=meter, receipt_hash=receipt)
        responses = dict(io.threaded(answer_one, requests.items(), workers, split+" source checks"))
        policy_rows = []
        for w, lookup in zip(worlds, by_world, strict=True):
            pair = "__".join(w["pair"])
            for tool, ident in lookup.items():
                q = plans[pair]["questions"][tool]
                response = responses[ident]
                if w["symptom"]:
                    policy_rows.append(dict(pair=w["pair"],tool=tool,state=w["state"],active=w["active"],
                        a_recovers=w["a_recovers"],b_recovers=w["b_recovers"],both_ab=w["both_ab"],both_ba=w["both_ba"],
                        a=q["a"],b=q["b"],answer=response["answer"],receipt_hash=w["receipts"][tool],
                        read_id=ident))
        io.save(io.OUT / ("SOURCE_"+split.upper()+".json"), dict(plans={k:{
            "receipt":v["meter"], "questions":{t:dict(a=q["a"],b=q["b"],hash=io.key(q)) for t,q in v["questions"].items()}}
            for k,v in plans.items()}, reads=responses, rows=policy_rows))
        if split == "training":
            model = policy.fit(policy_rows)
            io.save(io.OUT / "NATIVE_CALIBRATION.json", model)
            print("fitted on",sum(sum(cell.values()) for cell in model.values()),"distinct repair-verified observations",flush=True)
    return source_score()


def source_score():
    native = native_code()
    training = io.read(io.OUT / "SOURCE_TRAINING.json")
    model = io.read(io.OUT / "NATIVE_CALIBRATION.json")
    assert model == policy.fit(training["rows"])
    seen_states = {r["state"] for r in training["rows"]}
    evaluation = io.read(io.OUT / "SOURCE_EVALUATION.json")
    by_world = {}
    for r in evaluation["rows"]:
        by_world.setdefault((r["state"],tuple(r["pair"]),tuple(r["active"])), {})[r["tool"]] = r
    eligible = io.read(io.OUT / "local_native/evaluation_rows.json")
    totals, details = {}, []
    for w in eligible:
        if not w["symptom"]:
            continue
        a,b = w["pair"]
        options = by_world.get((w["state"],(a,b),tuple(w["active"])),{})
        tools = [n for n in native.PROBES if n in options]
        sources = [options[t] for t in tools]
        decisions = {}
        for mode in ("terminal","hand","trained","hand_read_trained_decode","trained_read_hand_decode","manual_left","manual_right"):
            if mode.startswith("manual_"):
                raw = source_text_for(w)
                ordered = (a,b) if mode=="manual_left" else (b,a)
                choice = native.choose_probe.manual_choice(*ordered, lambda q:raw[w["receipts"][q]])
                tool, choose_b = choice["query"], choice["first"] == b
            elif sources:
                rank = model if mode in ("trained","trained_read_hand_decode") else None
                decode = model if mode in ("trained","hand_read_trained_decode") else None
                i = tools.index("can_send_mms") if mode=="terminal" and "can_send_mms" in tools else policy.select(sources,rank)
                tool = tools[i]
                choose_b = policy.switch(sources[i],sources[i]["answer"],decode)
            else:
                tool, choose_b = None, False
            success = w["b_recovers"] if choose_b else w["a_recovers"]
            final = success or (w["both_ba"] if choose_b else w["both_ab"])
            decisions[mode] = dict(tool=tool, choose_b=choose_b, first=success, final=final)
        details.append(dict(state=w["state"], pair=w["pair"],active=w["active"], modes=decisions))
    for group, rows in (("all",details), ("new_states",[w for w in details if w["state"] not in seen_states])):
        for case_type, samples in (("single",[w for w in rows if len(w["active"])==1]),("joint",[w for w in rows if len(w["active"])==2])):
            totals[group+"_"+case_type] = dict(n=len(samples), states=len({w["state"] for w in samples}),
                modes={mode:dict(first=sum(w["modes"][mode]["first"] for w in samples),
                                 final=sum(w["modes"][mode]["final"] for w in samples),
                                 choices=dict(Counter(w["modes"][mode]["tool"] for w in samples))) for mode in details[0]["modes"]})
    io.save(io.OUT/"SOURCE_SCORES.json",dict(summary=totals,worlds=details))
    print("Native held-out first repairs", {k:v["first"] for k,v in totals["all_single"]["modes"].items()}, flush=True)


_texts = None
def source_text_for(_world):
    global _texts
    if _texts is None:
        _texts = io.read(io.OUT / "local_native/evaluation_raw.json")
    return _texts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("worlds","live","replay"))
    cli.add_argument("--workers",type=int,default=16,choices=range(1,33))
    args=cli.parse_args()
    if args.stage == "worlds":
        worlds()
    else:
        io.verify_registration()
        inspect_sources(args.stage=="live",args.workers)
