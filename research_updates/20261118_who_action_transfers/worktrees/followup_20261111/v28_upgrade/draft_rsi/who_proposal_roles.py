"""Nominate a third coordinate only from metadata and statements in already admitted model replies."""

import re

from . import who_task_family_memory as text


STEP = re.compile(r"\b(?:steps?|turns?|events?)\s*(?:no\.?\s*|#\s*)?(\d{1,4})(?:\s*[/–-]\s*(\d{1,4}))?", re.I)
CLAUSE = re.compile(r"[;.!?](?:\s|$)|\b(?:whereas|while|but then|then at|rather than|instead of)\b",re.I)
BLAME = re.compile(r"\b(?:wrong(?:ly|ful(?:ly)?)?|incorrect\w*|erroneous\w*|mistak\w*|fabricat\w*|misidentif\w*|"
                   r"miscalculat\w*|unsupported|unverified|fail(?:ed|ing|s)?\s+to|without\s+(?:check|verif|validat)\w*|"
                   r"independently\s+(?:commit|select|decid|conclud)\w*|prematur\w*|introduced|decisive)\b",re.I)
RELAY = re.compile(r"\b(?:merely\s+(?:relay|repeat|execut|propagat)\w*|not\s+(?:the\s+)?(?:cause|origin|source|mistake)|"
                   r"correctly\s+(?:execut|comput|repeat)\w*|innocent|no\s+independent\s+(?:error|choice))\b",re.I)
MODES=("reference83","dual_diagnosis","one_diagnosis","no_action_check","role_first","hypothesis_first","nearest_same_actor")


def passages(reason):
    """Separate explicit coordinate claims from ranges and clauses with multiple possible subjects."""
    source=reason if isinstance(reason,str) else ""
    result={}
    start=0
    for boundary in [*CLAUSE.finditer(source),None]:
        end=boundary.start() if boundary else len(source)
        clause=source[start:end].strip()
        found=list(STEP.finditer(clause))
        refs={int(item[i]) for item in found for i in (1,2) if item[i]}
        if refs:
            affirmative=len(refs)==1 and not any(item[2] for item in found) and bool(BLAME.search(clause)) and not RELAY.search(clause)
            for i in refs:
                result.setdefault(i,[]).append((clause,affirmative))
        if boundary:
            start=boundary.end()
    return result


def report_positive(trace,step,entries):
    best=None
    for paragraph,affirmative in entries:
        if not affirmative:
            continue
        rows=text.ranked(trace,[text.query_cell(paragraph)],trace.fixed,allowed={step})
        if rows and (best is None or text.order(rows[0])<text.order(best)):
            best=rows[0]
    return best


def raw_roles(proposal):
    if not isinstance(proposal,dict):
        return {}
    return {role:i for role in ("consumer_step","pivot") if type(i:=proposal.get(role)) is int}


def build(trace,seed,proposal,base):
    if not seed:
        return []
    proposal=proposal or {}
    from_seed=passages(seed.get("reason"))
    hypothesis=passages(proposal.get("hypothesis"))
    roles=raw_roles(proposal)
    old={seed["step"]}
    if base:
        old.add(base["step"])
    if type(proposal.get("alternative_step")) is int:
        old.add(proposal["alternative_step"])
    targets=(set(roles.values())|hypothesis.keys()|from_seed.keys()) - old
    fresh=[]
    for step in sorted(targets):
        if step not in trace.cards:
            continue
        seed_claim=from_seed.get(step,[])
        probe_claim=hypothesis.get(step,[])
        seed_positive=any(flag for _,flag in seed_claim)
        probe_positive=any(flag for _,flag in probe_claim)
        anchor=report_positive(trace,step,[*probe_claim,*seed_claim])
        if anchor:
            match=anchor.proof
            supported=match["distinct"]>=2 or bool(match["distinct"] and (match["typed"] or match["phrase"]))
            unit=anchor.current
        else:
            supported=False
            unit=next(iter(trace.units.get(step,())),None)
        fresh.append(dict(decision=trace.coord(step),roles=sorted(k for k,v in roles.items() if v==step),
            in_seed=bool(seed_claim),in_probe=bool(probe_claim),seed_positive=seed_positive,probe_positive=probe_positive,
            grounded=supported,strength=anchor.proof["score"] if anchor else 0,
            cite=trace.cite(unit) if unit else None))
    return fresh


def choose(mode,items,trace,base,seed):
    if mode=="reference83":
        return None
    if mode not in MODES:
        raise ValueError("Unknown third-coordinate condition")
    pool=[v for v in items if v["cite"]]
    if mode=="dual_diagnosis":
        pool=[v for v in pool if v["seed_positive"] and v["probe_positive"] and v["grounded"]]
    elif mode in ("one_diagnosis","no_action_check","nearest_same_actor"):
        pool=[v for v in pool if v["probe_positive"] and (v["in_seed"] or v["roles"]) and
              (mode=="no_action_check" or v["grounded"])]
    elif mode=="role_first":
        pool=[v for v in pool if v["roles"]]
    elif mode=="hypothesis_first":
        pool=[v for v in pool if v["in_probe"]]
    if not pool:
        return None
    rank=lambda v:(int(v["seed_positive"])+int(v["probe_positive"]),int(v["grounded"]),int(bool(v["roles"])),v["strength"])
    ordered=sorted(pool,key=lambda v:(rank(v),-v["decision"]["step"]),reverse=True)
    if mode in ("dual_diagnosis","one_diagnosis","no_action_check","nearest_same_actor") and len(ordered)>1 and rank(ordered[0])==rank(ordered[1]):
        return None
    winner=ordered[0]
    if mode!="nearest_same_actor":
        return winner
    step=winner["decision"]["step"]
    excluded={step,seed["step"]} | ({base["step"]} if base else set())
    nearby=[i for i in trace.units if i not in excluded and trace.coord(i)["agent"]==winner["decision"]["agent"]]
    if not nearby:
        return None
    neighbor=min(nearby,key=lambda i:(abs(i-step),i))
    return dict(decision=trace.coord(neighbor),cite=trace.cite(trace.units[neighbor][0]))
