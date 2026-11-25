"""Refine tool-bound TRAIL category judgments without erasing established findings."""

import argparse
from collections import Counter
from pathlib import Path
import re

import run_trail_bound_evidence as bound


base = bound.base
trail = bound.trail
REFERENCE = bound.OUT
OUT = REFERENCE.with_name("trail_gaia_preserved_categories_20261116")
NO_CALL = re.compile(r"(?:^|\n)tool_calls:\s*\nNone\s*$")
PRETEND_CALL = re.compile(r"(?:in a real scenario|pretend|as a placeholder)[^\n]{0,170}"
                          r"(?:would|now) (?:call|invoke|use)[^\n]{0,110}", re.I)
EXECUTION_LOG = re.compile(r"(?:^|\n)Execution logs:")
PAGE_POSITION = re.compile(r"Viewport position:\s*Showing page\s+(\d+) of (\d+)", re.I)
STEP = re.compile(r"^Step \d+$")
RULES = """The shared draft is preserved when evidence is inconclusive. Do not propose a replacement
just because another category is compatible with the same span. Independent violations can coexist.
When Reader has matched tool evidence, choose the card and category. The evidence indicates which
categories are possible, but only report those with a concrete failure judgment.
- A malformed call that was rejected supports Formatting Errors. Repeating the same ineffective
  operation or repeatedly submitting the same rejected argument can also be Resource Abuse.
  Identify actual redundant retries and mark the last instance of the pattern with evidence. A
  corrected call that still returns the same state needs evidence of no progress before counting.
- Goal Deviation needs an active plan/subgoal and observed persistence away from it, e.g. a
  failed repeated operation in a plan whose required state never advances. Do not infer deviation
  from a single malformed call. Quote a concrete independent reason.
- If a plan explicitly required delegation but the emitted code merely prints a request or comments
  about a hypothetical call, while native tool_calls is None and the enclosing execution only
  logged text, the selected action did not invoke the retrieval tool. Tool Selection Errors can
  be supported by this execution evidence even though there is no tool response.
- Instruction Non-compliance needs a concrete requirement supplied before the action and a
  visible violation. For example, the documented no-argument contract and a later explicit
  instruction to use that contract have different evidentiary roles.
For a bound decision emit an add with card_id, category, and a specific reason; do not copy any
span or receipt handle. For a local finding without a card use the original source evidence
format in the preceding instructions. If uncertain, leave its current label unchanged."""


def event_output(event):
    marker = "\noutput.value:"
    text = event["content"]
    if marker in text:
        return text.rsplit(marker, 1)[1]
    return ""


def supplemental_cards(events, indexed):
    """Infer what happened from recorded commands; do not use any gold or prior predictions."""
    by_id = {event["span_id"]: event for event in events}
    tools_by_group = Counter((e["structure"].get("parent") for e in events
                              if e["structure"].get("kind") == "TOOL"))
    augmented = {}
    last = {}
    rejected = Counter()
    for e in events:
        sid = e["span_id"]
        if e["structure"].get("kind") != "LLM":
            continue
        parent = by_id.get(e["structure"].get("parent"))
        view = event_output(e)
        if parent is None or not STEP.fullmatch(parent["name"]):
            continue
        episode = parent["structure"].get("parent")
        parsed = indexed.get(sid)
        if parsed:
            call = bound.previous.CALL.search(view)
            tool = parsed["tool"]
            args = call["args"].strip() if call else ""
            key = (episode, tool)
            old = last.get(key)
            pos = PAGE_POSITION.search(parsed["receipt"])
            repeated = bool(old and ((
                old["basis"] == parsed["basis"] == "argument_rejected" and old["arguments"] == args)
                or (pos and old["position"] == pos.groups())))
            retry_series = bool(pos and rejected[key] >= 2 and old)
            if repeated or retry_series:
                prior = {"origin": old["origin"], "receiver": old["receiver"], "basis": old["basis"],
                         "same_arguments": old["arguments"] == args,
                         "same_viewport": bool(pos and old["position"] == pos.groups()),
                         "prior_rejected_attempts": rejected[key],
                         "current_call_returned": bool(pos)}
                choices = [bound.CATEGORY[parsed["basis"]], "Resource Abuse"]
                if parsed["basis"] == "argument_rejected":
                    choices += ["Goal Deviation"]
                augmented[sid] = dict(parsed, allowed=choices, repetition=prior)
            last[key] = dict(parsed, position=pos.groups() if pos else None, arguments=args)
            if parsed["basis"] == "argument_rejected":
                rejected[key] += 1
            else:
                rejected[key] = 0
        if (NO_CALL.search(view) and PRETEND_CALL.search(view)
                and EXECUTION_LOG.search(event_output(parent)) and not tools_by_group[parent["span_id"]]):
            matched = PRETEND_CALL.search(view)
            receipt = event_output(parent)
            augmented[sid] = {"card_id": "omit" + str(e["internal_step"]), "origin": sid,
                "receiver": parent["span_id"], "call_quote": view[max(0, matched.start()-700):matched.end()+300],
                "receipt": receipt[:1400], "basis": "delegation_not_executed",
                "proof": "explicit hypothetical invocation, no native tool call, print-only recorded step",
                "allowed": ["Tool Selection Errors"]}
    # A schema-only violation is admissible as formatting. A separate earlier instruction not to
    # repeat a failure can also support non-compliance; its literal evidence must be supplied in
    # an ordinary Reader source, so this function never stamps it on a card automatically.
    return augmented


def inputs(row):
    context, reads, paths = bound.inputs(row)
    events = trail.read(paths[0])
    special = supplemental_cards(events, bound.card_index(events))
    for card in context["tool_evidence_cards"]:
        if card["origin"] in special:
            card.update(special.pop(card["origin"]))
    def priority(card):
        # Keep alternate-category evidence for the latest repetitions, and execution omissions first.
        return (card["basis"] != "delegation_not_executed",
                not card.get("repetition", {}).get("same_viewport", False), card["origin"])

    for card in sorted(special.values(), key=priority)[:2]:
        removable = [i for i, r in enumerate(reads) if not r.get("paired_with")
                     and r["comparison"] not in ("bound_tool_origin", "bound_tool_receipt")]
        required = max(0, len(reads) + 2 - trail.READ_SLOTS)
        if len(removable) < required:
            continue
        for i in sorted(removable[-required:] if required else [], reverse=True):
            reads.pop(i)
        key = card["card_id"]
        if any(r["id"] == key for r in reads):
            continue
        reads.extend([{"id": key, "span": card["origin"], "quote": card["call_quote"],
                       "comparison": "bound_tool_origin", "card": card},
                      {"id": key + "_receipt", "span": card["receiver"], "quote": card["receipt"],
                       "comparison": "bound_tool_receipt"}])
        context["tool_evidence_cards"].append(card)
    keep = {r["id"] for r in reads}
    context["reader_evidence"] = [r for r in context["reader_evidence"] if r["evidence_handle"] in keep]
    assert len(reads) <= trail.READ_SLOTS and len({r["id"] for r in reads}) == len(reads)
    return context, reads, paths


def edit(raw, draft, by_read):
    # This trial uses additions, so an ambiguous revision cannot erase the shared draft.
    accepted = []
    for proposal in trail.entries(raw, "edits")[:trail.MAX_RECORDS]:
        if not isinstance(proposal, dict) or proposal.get("op") != "add":
            continue
        key = proposal.get("card_id")
        category = proposal.get("category")
        source = by_read.get(key) if isinstance(key, str) else None
        card = source.get("card") if source else None
        if card is not None:
            choices = card.get("allowed") or [bound.CATEGORY[card["basis"]]]
            if category not in choices or proposal.get("location", card["origin"]) != card["origin"]:
                continue
            accepted.append(dict(proposal, location=card["origin"], evidence_handle=key))
        elif isinstance(category, str) and category not in bound.previous.TOOL_CATEGORIES:
            accepted.append(proposal)
    return trail.update_draft(draft, {"edits": accepted}, by_read, additions_only=True)


def prepare():
    parent = REFERENCE / "PROTOCOL.json"
    comparator = REFERENCE / "pilot/RESULTS.json"
    protocol = trail.read(parent)
    assert not (OUT / "pilot/STARTED.json").exists()
    protocol["pins"].update({str(p.resolve()): trail.sha(p) for p in (Path(__file__), parent, comparator)})
    protocol.update(expand_if="Both error counts below 22.14% version and joint score at least as high.",
                    previous_best=str(comparator))
    pilot = set(protocol["pilot"])
    count = Counter()
    for row in trail.read(base.SOURCE / "COHORT.json"):
        if row["case"] in pilot:
            context, reads, _ = inputs(row)
            count.update(c["basis"] for c in context["tool_evidence_cards"] if c.get("allowed"))
    assert count["delegation_not_executed"] and count["argument_rejected"]
    protocol["pilot_bound_alternatives"] = count
    trail.save(OUT / "PROTOCOL.json", protocol)
    print("Prepared existing 24 rows and category links:", dict(count), flush=True)


def score(target, sealed, frozen):
    bound.original_score(target, sealed, frozen)
    if target.name == "pilot":
        p = target / "RESULTS.json"
        report = trail.read(p)
        previous = trail.read(REFERENCE / "pilot/RESULTS.json")
        counts = previous["error_counts"]["new"]
        joint = previous["metrics"]["new"]["location_category_joint"]
        report["previous_best"] = {"error_counts": counts, "joint": joint}
        report["expand"] = (all(report["error_counts"]["new"][k] < counts[k] for k in counts)
                            and report["metrics"]["new"]["location_category_joint"] >= joint)
        trail.save(p, report)
        print("Expansion against 22.14% version:", report["expand"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        base.OUT = OUT
        base.inputs = inputs
        base.checked_edits = edit
        base.score = score
        base.INSTRUCTIONS += "\n" + bound.INSTRUCTIONS + "\n" + RULES
        base.execute()
