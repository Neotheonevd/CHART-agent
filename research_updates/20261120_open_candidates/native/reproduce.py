"""Reconstruct the Telecom experiment from pinned public simulator inputs. No API or saved case outputs."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policies import GATES, Investigator, Handbook


def encode(values):
    return tuple(sha256(x.encode()).hexdigest() for x in values)


def world(native, base, active):
    env = deepcopy(base)
    for fault in active:
        native.inject(env, fault)
    assert not native.healthy(env)
    return env


def training(native, faults, probes, starts):
    dataset = {}
    for state, env in starts.items():
        for n in (1, 2):
            for active in combinations(faults, n):
                branch = world(native, env, active)
                readings = native.observations(branch)
                if n == 1:
                    assert native.repair(deepcopy(branch), active[0], [])
                else:
                    paths = native.native_paths(branch, *active)
                    assert all(not r["first"] and r["both"] for r in paths.values())
                dataset[state, active] = encode(readings[q] for q in probes)
    return dataset


def measure(native, starts, train, faults, probes):
    manual = native.choose_probe.MANUAL
    def fit(samples):
        return Investigator(samples, faults, probes, manual)
    scores = {gate: Counter() for gate in GATES}
    training_states = {s for s, _ in train}
    for sid in training_states:
        model = fit({k: v for k, v in train.items() if k[0] != sid})
        for (s, active), observations in train.items():
            if s == sid and len(active) == 1:
                for pair in combinations(faults, 2):
                    _, counts, verdicts, _ = model.inspect(pair, observations)
                    for gate in GATES:
                        pick = model.order(pair, counts, verdicts, gate)[0]
                        scores[gate].update(n=1, correct=int(pick in active), outside=int(pick not in pair))
    winner = max(GATES, key=lambda g: (scores[g]["correct"], -scores[g]["outside"]))
    model, expert = fit(train), Handbook(faults, probes, manual)
    groups = defaultdict(lambda: defaultdict(Counter))
    handbook_groups = defaultdict(lambda: defaultdict(Counter))
    denominators, states = Counter(), defaultdict(set)
    for sid, start in starts.items():
        for n in (1, 2):
            for active in combinations(faults, n):
                base = world(native, start, active)
                raw = native.observations(base)
                observation = encode(raw[q] for q in probes)
                cache = {}
                for pair in combinations(faults, 2):
                    indices, counts, evidence, _ = model.inspect(pair, observation)
                    _, fixed_counts, fixed_evidence, _ = model.inspect(pair, observation, manual_second=True)
                    orders = {g: model.order(pair, counts, evidence, g) for g in GATES}
                    orders["trained"] = orders[winner]
                    orders["fixed_queries"] = model.order(pair, fixed_counts, fixed_evidence, winner)
                    confirmed = [f for f in pair if (manual[f][1] in raw[manual[f][0]].lower()) == manual[f][2]]
                    orders["handbook"] = tuple(confirmed + [f for f in pair if f not in confirmed])
                    queries = [probes[i] for i in indices]
                    alternatives = {k: expert.choose(pair, raw, *q) for k, q in {
                        "matched_tools": queries, "nominee_first": (manual[pair[0]][0], None),
                        "unrestricted": (None, None)}.items()}
                    alternatives["trained_replay"] = orders["trained"], queries
                    overlap = ("none", "one", "two")[len(set(active) & set(pair))]
                    labels = ["all", ("single_" if n == 1 else "dual_") + overlap]
                    if sid not in training_states:
                        labels.append("new_states")
                    for g in labels:
                        denominators[g] += 1
                        states[g].add(sid)
                    for m, actions in {**orders, **{k: v[0] for k, v in alternatives.items()}}.items():
                        if actions not in cache:
                            env = deepcopy(base)
                            log = []
                            first = native.repair(env, actions[0], log)
                            final = first or native.repair(env, actions[1], log)
                            cache[actions] = dict(first=int(first), final=int(final), writes=len(log))
                        for g in labels:
                            ctr = handbook_groups[g][m] if m in alternatives else groups[g][m]
                            ctr.update(cache[actions], outside_first=int(actions[0] not in pair))
                            if m in alternatives:
                                ctr.update(n=1, queries=len(set(alternatives[m][1])))
    return dict(winner_index=GATES.index(winner), folds=len(training_states), training_worlds=len(train), cv=scores,
                groups={g: dict(n=denominators[g], states=len(states[g]), methods=v) for g, v in groups.items()},
                manual=handbook_groups)


def main(args):
    sys.path.insert(0, str(args.reference.resolve() / "scripts"))
    import native_choice as native
    pin = json.loads((args.reference / "PROTOCOL.json").read_bytes())
    assert pin["source"] == "40f46d3540dc95aca145ddecb0464fdd9a1e8c15"
    native.check(args.reference, args.official)
    with patch.object(socket.socket, "connect", side_effect=AssertionError("offline reproduction")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("offline reproduction")):
        native.create_env, native.loaders, native.ToolCall, native.EnvFunctionCall = native.start(args.official, args.deps)
        faults, probes = tuple(native.FAULTS), tuple(native.PROBES)
        cohort, starts = native.checkpoints("training")
        assert len(cohort) == 114
        samples = training(native, faults, probes, starts)
        cohort, held = native.checkpoints("evaluation")
        assert len(cohort) == 20
        result = measure(native, held, samples, faults, probes)
    expected = json.loads(args.expected.read_bytes())["native"]
    if expected != result:
        raise ValueError("Independent native measurement differs from the released numbers")
    print(f"Verified {len(samples)} training worlds, {len(held)} evaluation states, "
          f"{result['groups']['all']['n']} nomination/world pairs, all five gates and all handbook controls.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, required=True, help="Earlier released native experiment directory")
    cli.add_argument("--official", type=Path, required=True, help="Checkout of the pinned tau2-bench source")
    cli.add_argument("--deps", type=Path, help="Optional directory of already installed official simulator dependencies")
    cli.add_argument("--expected", type=Path, default=HERE.parent / "NUMERIC_TOTALS.json")
    main(cli.parse_args())
