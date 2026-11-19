"""Select one public diagnostic read for a nominated pair of possible MMS faults."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations


def fingerprint(text):
    return sha256(text.encode("utf-8")).hexdigest()


def fit(records, faults, probes):
    counts = {fault: {query: Counter() for query in probes} for fault in faults}
    for row in records:
        if row["symptom_failed"] and row["own_repair_restored"]:
            for query, observed in row["observations"].items():
                counts[row["fault"]][query][observed] += 1
    if any(not counts[fault][probes[0]] for fault in faults):
        raise ValueError("A fault has no verified single-fault training example")

    pair_queries = {}
    global_scores = {query: Fraction() for query in probes}
    for left, right in combinations(faults, 2):
        separation = {}
        for query in probes:
            first = counts[left][query]
            second = counts[right][query]
            n_first, n_second = sum(first.values()), sum(second.values())
            observations = first.keys() | second.keys()
            # Expected correct first choices under equally likely single faults.
            separation[query] = sum(
                max(Fraction(first[x], n_first), Fraction(second[x], n_second))
                for x in observations
            ) / 2
            global_scores[query] += separation[query]
        pair_queries[left + "|" + right] = {
            "query": max(probes, key=separation.get),
            "training_separation": {q: str(score) for q, score in separation.items()},
        }
    return {
        "counts": counts,
        "pair_queries": pair_queries,
        "global_query": max(probes, key=global_scores.get),
        "probe_order": list(probes),
    }


def learned_choice(model, left, right, mode, read):
    if mode == "terminal":
        query = "can_send_mms"
    elif mode == "global":
        query = model["global_query"]
    elif mode == "pair":
        query = model["pair_queries"][left + "|" + right]["query"]
    else:
        raise ValueError(mode)
    observed = fingerprint(read(query))
    likelihood = []
    for fault in (left, right):
        examples = model["counts"][fault][query]
        likelihood.append(Fraction(examples.get(observed, 0), sum(examples.values())))
    return {
        "query": query,
        "first": right if likelihood[1] > likelihood[0] else left,
        "unresolved": likelihood[0] == likelihood[1],
        "unseen_observation": not any(likelihood),
    }


# Each condition uses the published troubleshooting manual and user-tool text.
# These two stronger comparators need neither training trajectories nor state access.
MANUAL = {
    "airplane": ("check_network_status", "airplane mode: on", True),
    "apn_mms": ("check_apn_settings", "mmsc url (for picture messages): not set", True),
    "data_disabled": ("check_network_status", "mobile data enabled: no", True),
    "sim_unseated": ("check_sim_status", "no sim card detected", True),
    "sms_permission": ("check_app_permissions", "sms", False),
    "storage_permission": ("check_app_permissions", "storage", False),
    "wifi_mms": ("check_wifi_calling_status", "currently turned on", True),
}


def manual_choice(target, other, read):
    query, marker, expected_present = MANUAL[target]
    detected = (marker in read(query).lower()) == expected_present
    return {
        "query": query,
        "first": target if detected else other,
        "unresolved": False,
        "unseen_observation": None,
    }
