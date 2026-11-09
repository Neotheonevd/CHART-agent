"""Active probes and conservative updates for a finite declared hypothesis model.

This is an exact reference model, not a calibrated LLM causal inference engine.
Only audited executable predictions may remove a hypothesis. Unverified model
predictions may rank probes, but are never converted to empirical facts here.
"""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from typing import Mapping


@dataclass(frozen=True)
class Prediction:
    outcomes: frozenset[str]
    audited: bool = False

    def __post_init__(self):
        if not self.outcomes or any(not isinstance(x, str) or not x for x in self.outcomes):
            raise ValueError("Predictions require nonempty symbolic outcomes")


@dataclass(frozen=True)
class Hypothesis:
    id: str
    predictions: Mapping[str, Prediction]


@dataclass(frozen=True)
class Probe:
    id: str
    cost: float

    def __post_init__(self):
        if not isfinite(self.cost) or self.cost <= 0:
            raise ValueError("Probe cost must be positive and finite")


@dataclass(frozen=True)
class Update:
    id: str
    lower_gain_by_hypothesis: Mapping[str, float]
    cost: float
    audited: bool = False

    def __post_init__(self):
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError("Update cost must be finite and nonnegative")
        if any(not isfinite(value) for value in self.lower_gain_by_hypothesis.values()):
            raise ValueError("Gain bounds must be finite")


def _check(hypotheses):
    if not hypotheses or any(not h.id for h in hypotheses):
        raise ValueError("Need nonempty named hypotheses")
    if len({h.id for h in hypotheses}) != len(hypotheses):
        raise ValueError("Hypothesis IDs must be unique")


def choose_probe(hypotheses, probes, budget, used=()):
    """Choose maximal pair separation per cost under declared signatures.

    This score is a design heuristic, not measured information gain. For sets of
    outcomes, only disjoint predictions count as separating a pair. Missing
    predictions cannot be assumed to separate anything.
    """
    _check(hypotheses)
    if not isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative")
    if len({p.id for p in probes}) != len(probes):
        raise ValueError("Probe IDs must be unique")
    ranked = []
    for probe in probes:
        if probe.id in used or probe.cost > budget:
            continue
        pairs = []
        audited_pairs = []
        for left, right in combinations(hypotheses, 2):
            a, b = left.predictions.get(probe.id), right.predictions.get(probe.id)
            if a is not None and b is not None and a.outcomes.isdisjoint(b.outcomes):
                pairs.append((left.id, right.id))
                if a.audited and b.audited:
                    audited_pairs.append((left.id, right.id))
        if pairs:
            ranked.append({"probe": probe.id, "cost": probe.cost,
                           "separated_pairs": pairs, "audited_pairs": audited_pairs,
                           "score": len(pairs) / probe.cost,
                           "scope": "declared_model_design_score"})
    ranked.sort(key=lambda x: (-x["score"], -len(x["audited_pairs"]), x["cost"], x["probe"]))
    return ranked[0] if ranked else None


def observe(hypotheses, probe_id, outcome, *, execution_verified):
    """Preserve ambiguity unless verified execution contradicts audited model.

    An empty survivor set signals model misspecification, not permission to pick
    a favorite rejected hypothesis. The caller must expand/review the model.
    """
    _check(hypotheses)
    if not isinstance(outcome, str) or not outcome:
        raise ValueError("Outcome must be a named observation")
    survivors, removed, unverified = [], [], []
    for hypothesis in hypotheses:
        prediction = hypothesis.predictions.get(probe_id)
        if prediction is None or not prediction.audited or not execution_verified:
            survivors.append(hypothesis)
            unverified.append(hypothesis.id)
        elif outcome in prediction.outcomes:
            survivors.append(hypothesis)
        else:
            removed.append(hypothesis.id)
    return {"survivors": survivors, "removed": removed,
            "unverified_or_missing": unverified,
            "model_misspecified": not survivors,
            "unique_under_audited_model": len(survivors) == 1 and not unverified}


def signature_classes(hypotheses, probe_ids):
    """Group identical declared signatures, with epistemic status preserved.

    Different overlapping signatures may ALSO be empirically indistinguishable;
    this function does not certify all possible identifiability relations.
    """
    _check(hypotheses)
    groups = {}
    for hypothesis in hypotheses:
        signature = tuple(
            (probe_id, tuple(sorted(hypothesis.predictions[probe_id].outcomes)),
             hypothesis.predictions[probe_id].audited)
            if probe_id in hypothesis.predictions else (probe_id, None, False)
            for probe_id in probe_ids)
        groups.setdefault(signature, []).append(hypothesis.id)
    return list(groups.values())


def choose_robust_update(hypotheses, updates, *, cost_weight=0.0, min_utility=0.0):
    """Select positive worst-case gain using externally audited bounds only.

    User/LLM-supplied unverified gain estimates cannot certify safe improvement.
    Bounds must cover ALL remaining hypotheses, including interaction models.
    Returning None means defer this method's promotion, not abandon recovery.
    """
    _check(hypotheses)
    if not isfinite(cost_weight) or cost_weight < 0 or not isfinite(min_utility):
        raise ValueError("Invalid utility settings")
    ids = {h.id for h in hypotheses}
    candidates = []
    for update in updates:
        if not update.audited or not ids.issubset(update.lower_gain_by_hypothesis):
            continue
        worst_gain = min(update.lower_gain_by_hypothesis[i] for i in ids)
        utility = worst_gain - cost_weight * update.cost
        if utility > min_utility:
            candidates.append({"update": update.id, "worst_gain": worst_gain,
                               "utility": utility, "cost": update.cost,
                               "scope": "conditional_on_supplied_audited_bounds"})
    candidates.sort(key=lambda x: (-x["utility"], x["cost"], x["update"]))
    return candidates[0] if candidates else None
