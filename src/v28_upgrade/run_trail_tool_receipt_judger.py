"""Replay the fixed TRAIL pilot with tool-call origin and receipt checks."""

import argparse
from pathlib import Path
import re

import run_trail_grounded_relabel as base


OUT = base.OUT.with_name("trail_gaia_tool_receipt_judger_20261116")
PRIOR = base.OUT
original_inputs = base.inputs
original_edits = base.checked_edits
TOOL_CATEGORIES = {"Formatting Errors", "Tool Selection Errors", "Tool Definition Issues"}
CALL = re.compile(r"tool_calls:\s*\nfunction:\s*\narguments:\s*\n(?P<args>.*?)\nname:\s*\n(?P<name>[^\n]+)", re.S)
TOOL_NAME = re.compile(r"(?:^|\n)tool\.name:\s*\n([^\n]+)")
EMPTY_PARAMETERS = re.compile(r"(?:^|\n)tool\.parameters:\s*\n(?:\{\}|None)?\s*$")
PARSER_REJECTION = re.compile(
    r"unexpected keyword argument|missing .*required .*argument|JSONDecodeError|"
    r"failed to parse|invalid JSON|SyntaxError|IndentationError|invalid argument(?:s)?(?:\b|:)", re.I)
DEFINITION_REJECTION = re.compile(
    r"invalid (?:tool |function )?schema|tool definition|unrecognized tool|"
    r"unknown (?:function|tool)|no such tool|tool .*not (?:registered|available)", re.I)
ORIGIN_RULE = """For a tool failure, use the originating assistant tool call and the matching tool
receipt. An old error quoted in a later model input, a summary, a single path string, or a successful
print-only execution cannot justify this decision.
- Formatting Errors: named tool fits the subgoal, but its emitted argument keys, values or code
  violate the actual syntax or declared interface. Require a parser/execution rejection tied to the
  originating call, or a direct contradiction between emitted arguments and the matching tool declaration.
  File-not-found in a valid path field and odd punctuation in a valid search string alone do not qualify.
- Tool Selection Errors: argument parsing succeeds, but the selected named tool cannot serve the
  stated subgoal. Cite both the requested subgoal and the declared capability or result that excludes it.
- Tool Definition Issues: the published tool schema is broken, or a valid call matching that schema
  fails because the implementation disagrees. Cite the declaration and the concrete registry/schema mismatch.
When an assistant sends the offending tool call, use that span as the original error location. A nested tool
span or a later copy may serve as evidence, not a substitute location. Do not change a label simply because
the old label lacks evidence. If the competing category has insufficient evidence, keep the original.
For adds or relabels in these three categories, add fields "tool_basis" (argument_rejected,
wrong_tool, or schema_mismatch), "receipt_handle", "receipt_quote" (exact), and for wrong_tool
"goal_handle", "goal_quote" (exact). Use the Reader handles. The add's evidence_handle must
point to the originating span. A valid parse followed by an irrelevant result suggests retrieval quality
or tool choice, depending on whether the tool itself was appropriate for the goal."""


def origin_witnesses(events):
    by_parent = {}
    for e in events:
        if e["structure"].get("kind") == "TOOL":
            by_parent.setdefault(e["structure"].get("parent"), []).append(e)
    for event in events:
        if event["structure"].get("kind") != "LLM":
            continue
        text = event["content"]
        start = text.rfind("\noutput.value:")
        call = CALL.search(text, start) if start >= 0 else None
        if not call:
            continue
        tools = [e for e in by_parent.get(event["structure"].get("parent"), ())
                 if e["internal_step"] > event["internal_step"]
                 and (m := TOOL_NAME.search(e["content"]))
                 and m[1].strip() == call["name"].strip()]
        if len(tools) != 1:
            continue
        tool = tools[0]
        body = tool["content"]
        output_at = body.find("\noutput.value:")
        rejection = PARSER_REJECTION.search(body, output_at) if output_at >= 0 else None
        no_arguments = EMPTY_PARAMETERS.search(body)
        args = call["args"].strip()
        if not rejection and not (no_arguments and args and args not in ("{}", "None", "null")):
            continue
        start_tool = max(0, (rejection or no_arguments).start() - 650)
        yield event, start, tool, start_tool


def inputs(row):
    context, reads, paths = original_inputs(row)
    events = base.trail.read(paths[0])
    retained = list(reads)
    added = []
    for event, start, tool, start_tool in origin_witnesses(events):
        if len(added) == 4:
            break
        removable = sum("paired_with" not in r for r in retained)
        occupied = len(added) + len(retained) + 2
        if occupied - removable > base.trail.READ_SLOTS:
            break
        while len(added) + len(retained) + 2 > base.trail.READ_SLOTS:
            retained.pop(next(i for i in range(len(retained)-1, -1, -1) if "paired_with" not in retained[i]))
        pair = []
        for source, offset in ((event, start), (tool, start_tool)):
            pair.append({"id": f"q{200+len(added)+len(pair)}", "span": source["span_id"],
                         "quote": source["content"][offset:offset+1500], "offset": offset,
                         "mode": "diagnostic", "comparison": "tool_call_receipt"})
        first, second = pair
        first.update(paired_with=second["id"], origin=True, tool_basis="argument_rejected")
        second.update(paired_with=first["id"], origin=False, tool_basis="argument_rejected")
        added.extend(pair)
    final = added + retained
    keep = {r["id"] for r in final}
    final = [r for r in final if r.get("paired_with", r["id"]) in keep]
    assert len(final) <= base.trail.READ_SLOTS
    context["reader_evidence"] = [{("evidence_handle" if key == "id" else key): value for key, value in r.items()
                                  if key in ("id", "span", "quote", "comparison", "paired_with", "origin", "tool_basis",
                                             "execution_priority")} for r in final]
    return context, final, paths


def exact(by_read, handle, quote):
    return (isinstance(handle, str) and handle in by_read and isinstance(quote, str)
            and 10 <= len(quote.strip()) <= 360 and quote in by_read[handle]["quote"])


def checked(raw, draft, by_read):
    eligible = []
    for edit in base.trail.entries(raw, "edits"):
        if not isinstance(edit, dict):
            continue
        category = edit.get("category")
        if not isinstance(category, str):
            continue
        if edit.get("op") == "relabel" and category not in TOOL_CATEGORIES:
            continue
        if category in TOOL_CATEGORIES:
            h, q = edit.get("receipt_handle"), edit.get("receipt_quote")
            if not exact(by_read, h, q):
                continue
            receipt = by_read[h]
            source_key = edit.get("evidence_handle")
            source = by_read.get(source_key) if isinstance(source_key, str) else None
            if source is None or source.get("origin") is False:
                continue
            if h != source_key and source.get("paired_with") != h:
                continue
            if category == "Formatting Errors":
                if (edit.get("tool_basis") != "argument_rejected"
                        or not (PARSER_REJECTION.search(q) or
                                (source.get("origin") and re.search(r"tool\.parameters:\s*(?:\{\}|None)?\s*$", q)))):
                    continue
            elif category == "Tool Selection Errors":
                if (edit.get("tool_basis") != "wrong_tool" or PARSER_REJECTION.search(q)
                        or not exact(by_read, edit.get("goal_handle"), edit.get("goal_quote"))):
                    continue
            elif edit.get("tool_basis") != "schema_mismatch" or not DEFINITION_REJECTION.search(q):
                continue
        eligible.append(edit)
    return original_edits({"edits": eligible}, draft, by_read)


def prepare():
    # Copy the previous cohort and budget exactly. Only the editor changes.
    assert not (OUT / "pilot/STARTED.json").exists()
    parent = PRIOR / "PROTOCOL.json"
    protocol = base.trail.read(parent)
    pins = protocol["pins"]
    pins.update({str(p.resolve()): base.trail.sha(p) for p in (Path(__file__), parent)})
    chosen = set(protocol["pilot"])
    flags = []
    for row in base.trail.read(base.SOURCE / "COHORT.json"):
        if row["case"] in chosen:
            _, reads, _ = inputs(row)
            if any(r.get("origin") for r in reads):
                flags.append(row["case"])
    base.trail.save(OUT / "PROTOCOL.json", dict(protocol, tool_origin_cases=flags,
                     reference="Original matched frozen baseline. Prior relabel pilot is a secondary comparator."))
    print("Same 24 traces; caller/receipt pairs on", len(flags), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    options = parser.parse_args()
    if options.stage == "prepare":
        prepare()
    else:
        base.OUT = OUT
        base.inputs = inputs
        base.checked_edits = checked
        base.INSTRUCTIONS += "\n" + ORIGIN_RULE
        base.execute()
