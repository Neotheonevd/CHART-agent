"""Regrade sealed coordinates with the original evaluator and check paired evidence without a key."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
CELLS = [f"{draw}_{mode}" for draw in ("A", "C") for mode in ("parent", "fold", "chronological", "linked")]
CELLS += ["F_parent", "F_linked"]
FIELDS = ("stage", "request", "response", "reserve", "tokens")
BOOTSTRAPS = 4000


def read(path):
    return json.loads(path.read_bytes())


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Stored file differs: {path}")
        return
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_bytes(data)
    pending.replace(path)


def chain(parent, *values):
    return digest(encoded([parent, *values]))


def group_ids(cohort, families):
    groups = {"all": [r["case"] for r in cohort]}
    calibration = {families[r["case"]] for r in cohort if r["phase"] == "calibration"}
    for row in cohort:
        for name in ("phase", "group"):
            groups.setdefault(row[name], []).append(row["case"])
    groups["evaluation_families_absent_in_calibration"] = [
        r["case"] for r in cohort if r["phase"] == "evaluation" and families[r["case"]] not in calibration]
    return groups


def alternate(row, history):
    proposal = row["proposal"]
    if proposal:
        step = proposal["alternative_step"]
        if type(step) is int and 0 <= step < len(history):
            event = history[step]
            return {"agent": event.get("name") or event.get("role"), "step": step}
    return None


def case_scores(kit, scratch, cohort, public, rows, groups, labels):
    from grading import grade_decisions
    stages = {}
    for name in ("seed", "alternative", "terminal", "final"):
        decisions = {r["case"]: alternate(r, public[r["case"]]["history"]) if name == "alternative" else r[name] for r in rows}
        target = scratch / name
        target.mkdir(parents=True)
        (target / "predictions.json").write_bytes(encoded([{"case": c, "decision": v} for c, v in decisions.items()]))
        stages[name] = grade_decisions(kit, target, cohort, decisions)["by_case"]
    indexed = {r["case"]: r for r in rows}
    summary = {}
    for name, ids in groups.items():
        correct = {stage: {c for c in ids if values[c]["official_text"]["joint"]} for stage, values in stages.items()}
        seed, alt, final = (correct[k] for k in ("seed", "alternative", "final"))
        proposals = [(c, indexed[c]["proposal"]) for c in ids if indexed[c]["proposal"] is not None]
        coverage = dict(before_requests=len(proposals), added_characters=0, exposed_steps=0,
                        removed_duplicate_characters=0, tasks_with_added_gold_step_characters=0,
                        tasks_with_registered_alternative=0, tasks_with_distinct_alternative=0)
        for c, p in proposals:
            added = p["added"]
            coverage["added_characters"] += sum(s["right"] - s["left"] for s in added)
            coverage["exposed_steps"] += p["after_visible_steps"] - p["before_visible_steps"]
            coverage["removed_duplicate_characters"] += p["duplicate_chars"]
            coverage["tasks_with_added_gold_step_characters"] += any(str(s["step"]) == labels[c]["mistake_step"] for s in added)
            proposal = alternate(indexed[c], public[c]["history"])
            coverage["tasks_with_registered_alternative"] += proposal is not None
            coverage["tasks_with_distinct_alternative"] += proposal is not None and (
                not indexed[c]["seed"] or proposal["step"] != indexed[c]["seed"]["step"])
        summary[name] = dict(n=len(ids), final={
            method: {metric: sum(stages["final"][c][method][metric] for c in ids) for metric in ("agent", "step", "joint")}
            for method in ("official_text", "structured_exact")},
            seed_joint=len(seed), terminal_joint=len(correct["terminal"]), alternative_joint=len(alt),
            either_candidate_correct=len(seed | alt), only_alternative=len(alt - seed),
            final_correct_when_only_alternative=len((alt - seed) & final),
            final_correct_outside_pair=len(final - (seed | alt)), wrong_with_correct_candidate=len((seed | alt) - final),
            wrong_neither=len(set(ids) - final - seed - alt), coverage=coverage)
    return summary, {c: int(stages["final"][c]["official_text"]["joint"]) for c in groups["all"]}


def family_interval(differences, families, repeats):
    grouped = defaultdict(list)
    for case, change in differences.items():
        grouped[families[case]].append(change)
    blocks = [(sum(values), repeats * len(values)) for _, values in sorted(grouped.items())]
    rng = random.Random(20261119)
    bootstrap = []
    for _ in range(BOOTSTRAPS):
        sample = rng.choices(blocks, k=len(blocks))
        numerator, denominator = map(sum, zip(*sample))
        bootstrap.append(100 * numerator / denominator)
    bootstrap.sort()
    return [round(bootstrap[i], 4) for i in (math.floor(.025*(BOOTSTRAPS-1)), math.ceil(.975*(BOOTSTRAPS-1)))]


def paired(base, candidate, families):
    delta = {c: candidate[c] - base[c] for c in base}
    gains, losses = ([c for c in sorted(delta) if delta[c] == target] for target in (1, -1))
    discordant = len(gains) + len(losses)
    exact = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(len(gains), len(losses))+1)) / (2**discordant))
    return dict(wins=gains, losses=losses, change=sum(delta.values()), joint_delta_pp=round(100*sum(delta.values())/len(base), 4),
                family_interval_pp=family_interval(delta, families, 1), exact_p=round(exact, 8))


def validate_source(kit, protocol, cohort, family_rows, dataset):
    assert digest((kit / "inputs/cohort.json").read_bytes()) == protocol["inputs"]["cohort_sha256"]
    assert [r["case"] for r in cohort] == [r["case"] for r in family_rows] and len(cohort) == 184
    families = {r["case"]: r["family"] for r in family_rows}
    assert len(families) == 184 and len(set(families.values())) == 139
    labels = read(kit / "scoring/labels.json")
    public = read(kit / "inputs/public.json")
    masked = {c: dict(v, reference_task_answer="") for c, v in public.items()}
    assert digest(encoded(masked)) == protocol["inputs"]["public_sha256"]
    for row, registered in zip(cohort, family_rows):
        case = row["case"]
        assert all(row[k] == registered[k] for k in ("group", "phase"))
        assert registered["original_file_sha256"] == labels[case]["source_sha256"]
        if dataset:
            path = dataset / "Who&When" / row["group"] / row["filename"]
            original = read(path)
            actual = public[case]["history"]
            assert len(actual) == len(original["history"]) and original["question"] == public[case]["question"]
            for observed, event in zip(actual, original["history"]):
                assert set(observed) <= {"name", "role", "content"} and "content" in observed
                assert all(event.get(k) == v for k,v in observed.items())
            assert digest(("Who&When question_ID " + original["question_ID"]).encode()) == families[case]
            assert (original["mistake_agent"], str(original["mistake_step"])) == (labels[case]["mistake_agent"], labels[case]["mistake_step"])
    return families, labels, masked


def validate_meters(cell, rows, evidence, physical, public, caps):
    draw, mode = cell.split("_", 1)
    by_case = defaultdict(list)
    totals = defaultdict(Counter)
    for item in evidence:
        by_case[item["case"]].append(item)
    assert len(by_case) == len(rows)
    for row in rows:
        c = row["case"]
        trail = by_case[c]
        assert 1 <= len(trail) <= 4 and len(trail) == len(row["charges"])
        parent = "root"
        for i, (m, charge) in enumerate(zip(trail, row["charges"])):
            assert (m["ordinal"], m["parent"], m["next"]) == (i, parent, chain(parent, m["request"], m["response"]))
            assert i or m["stage"] == "seed"
            assert {k: m[k] for k in FIELDS} == charge and 0 <= m["tokens"] <= m["reserve"]
            phys = physical[m["response_id_sha256"]]
            assert all(m[k] == phys[k] for k in (*FIELDS, "case", "ordinal", "parent", "origin")) and phys["draw"] == draw
            assert phys["http_status"] == 200 and phys["model"] == "deepseek-flash"
            usage = phys["usage"]
            assert usage["total_tokens"] == m["tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
            if m["origin"] != "archived":
                assert m["origin"] == chain(parent, m["stage"], m["request"])
            elif draw == "F":
                raise ValueError("The prospective draw contains an archived call")
            if mode == "parent" and draw in ("A", "C"):
                assert m["origin"] == "archived"
            totals[row["phase"]].update(calls=1, **{k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")})
            parent = m["next"]
        p = row["proposal"]
        assert bool(p) == any(m["stage"] == "before" for m in trail)
        if p:
            before = next(m for m in trail if m["stage"] == "before")
            assert before["request"] == p["request"] and 0 <= p["after_bytes"] <= p["before_bytes"] and p["case"] == c
            assert p["after_visible_steps"] >= p["before_visible_steps"]
            if mode in ("parent", "fold"):
                assert p["added"] == [] and p["before_visible_steps"] == p["after_visible_steps"]
            if mode == "parent":
                assert p["parent_request"] == p["request"] and p["before_bytes"] == p["after_bytes"]
            seen = defaultdict(list)
            for s in p["added"]:
                step, l, r = s["step"], s["left"], s["right"]
                body = public[c]["history"][step]["content"]
                assert 0 <= l < r <= len(body) and digest(body[l:r].encode()) == s["text_sha256"]
                assert all(r <= a or l >= b for a, b in seen[step])
                seen[step].append((l, r))
    for phase, total in totals.items():
        assert total["calls"] <= caps[phase]["calls"] and total["total_tokens"] <= caps[phase]["tokens"]
    return dict(totals)


def calculate(kit, release, scratch, dataset=None):
    kit, release = kit.resolve(), release.resolve()
    protocol = read(release / "PROTOCOL.json")
    freeze = read(release / "FROZEN.json")
    assert protocol["cells"] == CELLS and read(release / "PROTOCOL_FROZEN.json")["sha256"] == digest((release/"PROTOCOL.json").read_bytes())
    for name, expected in freeze["files"].items():
        assert digest((release / name).read_bytes()) == expected, name
    for name, expected in freeze["kit"].items():
        assert digest((kit / name).read_bytes()) == expected, name
    sys.path.insert(0, str(kit))
    cohort = read(kit / "inputs/cohort.json")
    families, labels, public = validate_source(kit, protocol, cohort, read(release/"FAMILIES.json"), dataset)
    groups = group_ids(cohort, families)
    predictions = read(release/"PREDICTIONS.json")
    meters = read(release/"METERS.json")
    offline = read(release/"OFFLINE_CHECK.json")
    physical = meters["receipts"]
    ids = set()
    cells, grades, resources = {}, {}, {}
    assert set(CELLS) == set(predictions) == set(meters["cells"]) == set(offline["cells"])
    with TemporaryDirectory(dir=scratch) as tmp:
        for cell in CELLS:
            rows, ledger = predictions[cell], meters["cells"][cell]
            assert [r["case"] for r in rows] == groups["all"]
            manifest = offline["cells"][cell]["native"]
            assert manifest == offline["cells"][cell]["replayed"] == freeze["native"][cell]
            assert digest(encoded(rows)) == manifest["CASES.json"] and digest(encoded(ledger)) == manifest["METERS.json"]
            ids.update(m["response_id_sha256"] for m in ledger)
            resources[cell] = validate_meters(cell, rows, ledger, physical, public, protocol["inputs"]["phases"])
            for phase, total in resources[cell].items():
                assert total["calls"] == offline["cells"][cell]["sqlite"][phase]["calls"]
                assert total["total_tokens"] == offline["cells"][cell]["sqlite"][phase]["tokens"]
            cells[cell], grades[cell] = case_scores(kit, Path(tmp)/cell, cohort, public, rows, groups, labels)
    assert set(physical) == ids
    for draw in ("A","C","F"):
        parent_rows = predictions[draw+"_parent"]
        for cell, rows in predictions.items():
            if cell.startswith(draw+"_"):
                assert all(a["seed"] == b["seed"] and a["charges"][0] == b["charges"][0] for a,b in zip(rows,parent_rows))
    pairs = {}
    for draw in ("A", "C", "F"):
        for mode in (("parent",) if draw == "F" else ("parent", "fold", "chronological")):
            pairs[draw+"_linked_vs_"+mode] = paired(grades[draw+"_"+mode], grades[draw+"_linked"], families)
    pairs["pooled"] = {}
    for mode, draws in (("parent","ACF"),("fold","AC"),("chronological","AC")):
        deltas = {c: sum(grades[d+"_linked"][c] - grades[d+"_"+mode][c] for d in draws) for c in families}
        pairs["pooled"][mode] = dict(case_draws=184*len(draws), net=sum(deltas.values()),
            delta_pp=round(100*sum(deltas.values())/(184*len(draws)),4),
            family_interval_pp=family_interval(deltas, families, len(draws)))
    checks = {d+"_above_parent": pairs[d+"_linked_vs_parent"]["change"] > 0 for d in "ACF"}
    checks.update({m+"_combined_beaten": pairs["pooled"][m]["net"] > 0 for m in ("fold","chronological")})
    billing = {}
    for source in ("new","archived"):
        selected = [v for v in physical.values() if (v["origin"] == "archived") == (source == "archived")]
        billing[source] = dict(calls=len(selected), **{k:sum(v["usage"][k] for v in selected)
            for k in ("prompt_tokens","completion_tokens","total_tokens")})
    overhead = meters["unused_after_admission_correction"]
    assert set(overhead).isdisjoint(physical)
    assert all(v["origin"] != "archived" and v["http_status"] == 200 and v["usage"]["total_tokens"] == v["tokens"]
               for v in overhead.values())
    billing["new_unused"] = dict(calls=len(overhead), **{k:sum(v["usage"][k] for v in overhead.values())
        for k in ("prompt_tokens","completion_tokens","total_tokens")})
    billing["new_total"] = {k:billing["new"][k]+billing["new_unused"][k] for k in billing["new"]}
    return dict(cells=cells, paired=pairs, criteria=checks, promote=all(checks.values()), logical_usage=resources,
                physical_usage=billing, actual_cny=None, family_count=len(set(families.values())), bootstrap_replicates=BOOTSTRAPS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit", required=True, type=Path)
    cli.add_argument("--release", required=True, type=Path)
    cli.add_argument("--dataset", type=Path)
    cli.add_argument("--scratch", type=Path)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    result = calculate(args.kit, args.release, args.scratch or args.release.parent, args.dataset)
    dest = args.release/"SCORES.json"
    if args.record:
        write_once(dest, encoded(result))
    assert read(dest) == result
    print("Official joint counts", {c:d["all"]["final"]["official_text"]["joint"] for c,d in result["cells"].items()})
    print("Promotion", result["promote"], "physical usage", result["physical_usage"])
