"""Check counterevidence against a draft finding independently of any new accusation."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if not (HERE / "source_transfer.py").is_file():
    sys.path.insert(0, str(HERE.parent / "trail_source_transfer_20261119"))
import source_transfer as prior

MODES = ("anchor", "withdraw", "accuse", "both")
WITHDRAW = """For an existing finding, decide whether there is positive evidence that THIS named charge at THIS span is wrong. A previously faulty operation stays faulty even when a later retry worked. A different location does not have to receive any new report for the old charge to be withdrawn. Add a 'finding' to each challenge. Use 'requirement_met' only if observed output shows that the obligation in question was already fulfilled at that time. Use 'faithful_relay' only if the original source/action is actually visible and the accused event transmitted or recorded it. For Resource Abuse use 'later_duplicate' only if a later identified occurrence of the same repeated work owns the last charge. 'at' must address the draft's cited material; 'witness' identifies the specific positive observation. For requirement_met these may be separate fields of the same node. Missing context, eventual task success, or a second accusation alone does not refute a finding. Omit a challenge when the record leaves the competing accounts unresolved."""
ACCUSE = """For a new accusation, decide independently whether the cited local event introduced the specified error. A removed draft entry never licenses a replacement. For a paired addition also return 'finding': 'observed_effect' when a separate execution or downstream use exhibits the consequence, 'violated_requirement' when the supplied obligation and actual action conflict, or 'repeated_work' for the last occurrence of unnecessary repeated work. Select 'at' at the act itself and the witness at the return, obligation or other execution. A previous specialist's suggestion is a lead only. An explicit typed error at its real return can use the existing direct form. Use the original joint form for actually jointly blocking causes. Return evidence indices only."""
CAUSE = {"model_output", "arguments_received_by_tool", "tool_return", "step_return"}
RETURN = {"tool_return", "step_return", "agent_return"}
INPUT = {"received_state", "received_history", "arguments_received_by_tool"}
OBSERVED = CAUSE | RETURN
WITHDRAW_CODES = {"requirement_met", "faithful_relay", "later_duplicate"}
ADD_CODES = {"observed_effect", "violated_requirement", "repeated_work"}
STOP = set("a an and are as at be by can could did do does for from had has have here how i if in into is it its may my new no not of on one or our out output input provided result should so some that the their them then there these they this those to use used user was we were what when which will with would you your assistant tool function arguments content response error failed return step true false none null python call information search agent".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9._/-]*")
POSITIVE = re.compile(r"\b(?:succeeded|successful(?:ly)?|completed|confirmed|found|retrieved|saved|matches|returned|created|uploaded|downloaded|acknowledged|passed|verified|status.?200)\b", re.I)
NEGATIVE = re.compile(r"\b(?:not|never|no|un|unsuccessfully)\s+(?:successful(?:ly)?|complete[d]?|found|confirmed|retrieved|saved|verified)\b", re.I)


def build(desc, intervals, events, taxonomy, mode):
    if mode not in MODES:
        raise ValueError(mode)
    req, data, atoms, roles = prior.build(desc, intervals, events, taxonomy, True)
    req = deepcopy(req)
    if mode in ("withdraw", "both"):
        req["messages"][0]["content"] += "\n" + WITHDRAW
    if mode in ("accuse", "both"):
        req["messages"][0]["content"] += "\n" + ACCUSE
    return req, data, atoms, roles


def signature(text):
    tokens = [w.strip("._/-") for w in TOKEN.findall(text.lower())]
    specific = {w for w in tokens if len(w) >= 3 and w not in STOP and
                (any(c.isdigit() for c in w) or any(c in "._/-" for c in w))}
    phrases = {tuple(tokens[i:i+3]) for i in range(len(tokens)-2)
               if sum(len(w) >= 3 and w not in STOP for w in tokens[i:i+3]) >= 2}
    return specific | phrases


def effective_roles(atoms, roles):
    result = {i: set(group) - {"previously_cited_by_draft"} for i, group in roles.items()}
    by_span = {}
    for i, a in atoms.items():
        if result[i]:
            by_span.setdefault(a["span"], []).append((a, set(result[i])))
    for i, a in atoms.items():
        if result[i]:
            continue
        for candidate, fields in by_span.get(a["span"], []):
            length = min(a["end"], candidate["end"]) - max(a["start"], candidate["start"])
            if length >= min(12, a["end"] - a["start"]):
                result[i].update(fields)
    return result


def close_nodes(desc, a, b):
    if a == b:
        return True
    parent_a, parent_b = desc["nodes"][a][0], desc["nodes"][b][0]
    return parent_a == b or parent_b == a


def public_answer(raw, categories):
    """Keep only the numeric evidence addresses and the declared relation vocabulary."""
    idx = prior.policy.index_of
    if not isinstance(raw, dict):
        return {}
    def atoms(row, fields):
        result = {}
        for key in fields:
            value = row.get(key)
            if key not in row:
                continue
            if key in ("draft_id", "at", "witness", "outcome"):
                result[key] = idx(value)
            elif key in ("left", "right"):
                result[key] = atoms(value, ("at", "category")) if isinstance(value, dict) else None
            else:
                allowed = {"category": categories, "finding": WITHDRAW_CODES | ADD_CODES,
                           "basis": {"contradicted","misattributed","introduces","independent","repeat","direct"}}[key]
                result[key] = value if isinstance(value, str) and value in allowed else None
        return result
    result = {}
    for group, fields in (("challenges", ("draft_id","at","witness","basis","finding")),
                          ("additions", ("at","category","witness","basis","finding")),
                          ("joint", ("left","right","outcome"))):
        if isinstance(raw.get(group), list):
            result[group] = [atoms(x, fields) for x in raw[group][:36] if isinstance(x, dict)]
    return result


def withdraw_actions(desc, intervals, events, categories, obs, roles, answer):
    edits, refused, used = [], Counter(), set()
    for c in answer.get("challenges", []):
        d, i, j = c.get("draft_id", -1), c.get("at", -1), c.get("witness", -1)
        code = c.get("finding")
        if not 0 <= d < len(desc["draft"]) or i not in obs or j not in obs or i == j or code not in WITHDRAW_CODES:
            refused["incomplete_counterevidence"] += 1
            continue
        n, cat = desc["draft"][d]
        local, witness = obs[i], obs[j]
        lo, hi = intervals[d]
        intersection = min(hi, local["end"]) - max(lo, local["start"])
        if n != local["node"] or intersection < min(8, hi-lo) or min(len(local["text"].strip()), len(witness["text"].strip())) < 6:
            refused["different_original_claim"] += 1
            continue
        m = witness["node"]
        shared = bool(signature(local["text"]) & signature(witness["text"]))
        if code == "faithful_relay":
            valid = n != m and shared and bool(roles[j] & OBSERVED) and bool(roles[i] & (INPUT | RETURN | {"model_output"}))
            basis = "misattributed"
        elif code == "later_duplicate":
            valid = categories[cat] == "Resource Abuse" and n < m and shared and bool(roles[i] & CAUSE) and bool(roles[j] & CAUSE)
            basis = "misattributed"
        else:
            distinct = n != m or bool(roles[i] - roles[j]) or bool(roles[j] - roles[i])
            positive = POSITIVE.search(witness["text"]) and not NEGATIVE.search(witness["text"])
            valid = distinct and bool(roles[j] & OBSERVED) and bool(positive) and (shared or close_nodes(desc, n, m))
            basis = "contradicted"
        if not valid or c.get("basis") != basis:
            refused["positive_fact_not_bound"] += 1
            continue
        if d in used or len(edits) == 3:
            refused["duplicate_or_capped_drop"] += 1
            continue
        used.add(d)
        edits.append(dict(op="drop", pair=[events[n]["span_id"], categories[cat]], at=i, supports=[j], relation=basis, finding=code))
    return edits, dict(refused)


def accuse_actions(desc, taxonomy, events, obs, roles, answer, old_actions):
    _, open_actions, _ = prior.policy.decide(desc, events, taxonomy, "indexed_no_endpoint", answer)
    # Joint diagnoses retain the previous method's group-level eligibility as a unit.
    accepted = [a for a in old_actions if a["op"] == "add" and a["relation"] == "joint"]
    refused = Counter()
    reasons = {}
    for a in answer.get("additions", []):
        key = a.get("at"), a.get("category"), a.get("witness"), a.get("basis")
        reasons.setdefault(key, a.get("finding"))
    for a in open_actions:
        if a["op"] != "add" or a["relation"] == "joint":
            continue
        i, rel = a["at"], a["relation"]
        if rel == "direct":
            accepted.append(a)
            continue
        j, = a["supports"]
        code = reasons.get((i, a["pair"][1], j, rel))
        n, m = obs[i]["node"], obs[j]["node"]
        shared = bool(signature(obs[i]["text"]) & signature(obs[j]["text"]))
        if code == "observed_effect":
            valid = rel in ("introduces","independent") and bool(roles[j] & (RETURN | INPUT)) and (shared or close_nodes(desc,n,m))
        elif code == "violated_requirement":
            valid = rel in ("introduces","independent") and bool(roles[j] & INPUT) and (shared or close_nodes(desc,n,m))
        elif code == "repeated_work":
            valid = rel == "repeat" and a["pair"][1] == "Resource Abuse" and n > m and shared and bool(roles[j] & CAUSE)
        else:
            valid = False
        if valid and roles[i] & CAUSE:
            accepted.append(dict(a, finding=code))
        else:
            refused["separate_evidence_for_new_charge_missing"] += 1
    return accepted, dict(refused)


def decide(desc, intervals, events, tax, raw, mode, decode=None):
    apply = decode or mode
    clean = public_answer(raw, tax["categories"])
    original, actions, vetoes, parse = prior.decide(desc, intervals, events, tax, clean, True)
    if apply == "anchor":
        return original, actions, {"legacy":vetoes, "parse":parse}
    if apply not in MODES:
        raise ValueError(apply)
    _, data, obs, roles = build(desc, intervals, events, tax, mode)
    roles = effective_roles(obs, roles)
    old_drops = [a for a in actions if a["op"] == "drop"]
    old_adds = [a for a in actions if a["op"] == "add"]
    drops, adds = old_drops, old_adds
    audit = {"legacy_parser":parse, "legacy_filters":vetoes}
    if apply in ("withdraw","both"):
        drops, audit["withdraw"] = withdraw_actions(data, intervals, events, tax["categories"], obs, roles, clean)
    if apply in ("accuse","both"):
        adds, audit["accuse"] = accuse_actions(data, tax, events, obs, roles, clean, actions)
    draft = {(events[n]["span_id"],tax["categories"][c]) for n,c in data["draft"]}
    if apply == "accuse":
        surviving = (draft - {tuple(a["pair"]) for a in drops}) | {tuple(a["pair"]) for a in adds}
        drops = [a for a in drops if a["relation"] != "misattributed" or (obs[a["supports"][0]]["span"],a["pair"][1]) in surviving]
    result = (draft - {tuple(a["pair"]) for a in drops}) | {tuple(a["pair"]) for a in adds}
    return sorted(result), drops + adds, audit
