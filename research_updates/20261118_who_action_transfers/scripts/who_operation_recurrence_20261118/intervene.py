"""Sever one observed return while keeping both inputs; a matched edit preserves its identity."""
from copy import deepcopy

import recurrence_entry as root


def edge_ids(paths):
    return {(root.policy.key(a),root.policy.key(b),e["common_top"])
            for p in paths for a,b,e in zip(p.ops,p.ops[1:],p.edges)}


def perturb(public, earlier, mode):
    result = deepcopy(public)
    text = result["history"][earlier.observed]["content"]
    left,right = earlier.returned["start"],earlier.returned["end"]
    value = text[left:right]
    if mode == "sever":
        replacement = ("Unrelated diagnostic" if earlier.kind == "exception" else
                       "https://counterfactual.invalid/"+root.policy.receipts.tr.digest(value)[:20])
        text = text[:left]+replacement+text[right:]
    elif earlier.kind == "exception":
        text = text.replace("Traceback (most recent call last):","Diagnostic follows.\nTraceback (most recent call last):",1)
    elif earlier.kind == "search":
        # Change only a result title; leave both original URLs and the issued query alone.
        line = text.rfind('\n',0,left)
        text = text[:line]+" (archived)"+text[line:]
    else:
        text += "\nEnd of display."
    assert text != result["history"][earlier.observed]["content"]
    result["history"][earlier.observed]["content"] = text
    return result


def check(public, routes):
    seen, records = set(), []
    for path in routes:
        for a,b,edge in zip(path.ops,path.ops[1:],path.edges):
            key = root.policy.key(a),root.policy.key(b),edge["common_top"]
            if key in seen:
                continue
            seen.add(key)
            for mode in ("sever","control"):
                changed = perturb(public,a,mode)
                for op in (a,b):
                    for ref in (op.action,op.argument_ref):
                        text = changed["history"][ref["step"]]["content"][ref["start"]:ref["end"]]
                        assert root.policy.receipts.tr.digest(text) == ref["sha256"]
                active = key in edge_ids(root.policy.paths(changed)[1])
                assert active == (mode == "control"),(a.step,b.step,mode)
            records.append(dict(kind=a.kind,from_step=a.step,to_step=b.step,origin_action=a.action["sha256"],
                                retry_action=b.action["sha256"],shared_top=edge["common_top"],
                                same_actions=True,sever_removed=True,control_preserved=True))
    return records
