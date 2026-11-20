"""Recover a complete candidate verdict when exactly one structural brace is missing."""

import json

def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Repeated field")
        result[name] = value
    return result


def parse(content, offered, is_open):
    """A single missing closing brace can put the control fields inside the options map."""
    if not isinstance(content, str):
        return {}, "no_content"
    try:
        value = json.loads(content)
        return (value, "valid") if isinstance(value, dict) else ({}, "wrong_container")
    except json.JSONDecodeError as exc:
        if content[exc.pos:].strip() or exc.msg != "Expecting ',' delimiter" or not content.rstrip().endswith("}"):
            return {}, "other_syntax"
    try:
        value = json.loads(content.rstrip() + "}", object_pairs_hook=unique_fields)
    except (TypeError, ValueError):
        return {}, "ambiguous_syntax"
    if not isinstance(value, dict) or set(value) != {"options"} or not isinstance(value["options"], dict):
        return {}, "other_envelope"
    nested = value["options"]
    control = {"best_offered", "outside", "prefer_outside"} if is_open else {"best_offered"}
    if set(nested) != set(offered) | control or not all(isinstance(nested[k], dict) for k in offered):
        return {}, "other_envelope"
    selected = nested["best_offered"]
    if selected is not None and (not isinstance(selected, str) or selected not in offered):
        return {}, "other_envelope"
    if is_open and (type(nested["prefer_outside"]) is not bool or
                    (nested["outside"] is not None and not isinstance(nested["outside"], dict))):
        return {}, "other_envelope"
    return dict(options={k: nested[k] for k in offered}, **{k: nested[k] for k in control}), "restored"

