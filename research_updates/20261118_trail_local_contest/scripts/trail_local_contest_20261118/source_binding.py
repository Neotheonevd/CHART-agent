"""Resolve a displayed span ID only when its quoted literal identifies one visible source window."""

from copy import deepcopy
import json


def bind(raw, request):
    if not isinstance(raw,dict) or not isinstance(raw.get("additions"),list):
        return raw, []
    fixed = deepcopy(raw)
    payload = json.loads(request["messages"][1]["content"])
    observations = payload["observations"]
    terminal = [payload["submitted_answer"]] if payload["submitted_answer"] else []
    accepted = []
    for index, edit in enumerate(fixed["additions"][:2]):
        if not isinstance(edit,dict):
            continue
        for field,literal,available in (("source","quote",observations),("witness","witness_quote",observations+terminal)):
            given, quote = edit.get(field),edit.get(literal)
            if not isinstance(given,str) or not isinstance(quote,str) or not 8 <= len(quote.strip()) <= 240:
                continue
            if any(v["handle"] == given for v in available):
                continue
            matches = [v for v in available if v["span"] == given and quote in v["quote"]]
            if len(matches) == 1:
                edit[field] = matches[0]["handle"]
                accepted.append(dict(ordinal=index,field=field,span=given,handle=edit[field]))
    return fixed, accepted
