"""Compete the first evidenced request with the first retry that could see its result."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import re

from . import browser_responsibility as browser, operation_receipts as receipts, transfer_retrieval


ARMS = ("full", "without_feedback", "without_input_conflict", "without_origin_diagnosis",
        "identical_only", "always_origin", "always_retry")
TOPICAL = {"search": re.compile(r"\b(?:search\w*|quer(?:y|ies)|lookups?|retriev\w*)\b",re.I),
           "browser_clicked":re.compile(r"\b(?:web\w*|clicke?d?|page|site|links?|navigat\w*)\b",re.I),
           "browser_typed":re.compile(r"\b(?:typ(?:e|ed|ing)|search\w*|quer(?:y|ies)|web\w*|inputs?)\b",re.I),
           "exception":re.compile(r"\b(?:error|exception|import\w*|code|execut\w*|file|undefined|dependenc\w*)\b",re.I)}
TASK_ID = re.compile(r"(?<!\w)\d+(?:[./-]\d+)+(?!\w)|\b(?=\w*\d)(?=\w*[a-zA-Z])[\w-]{4,}\b")
SITE = re.compile(r"\bsite:([\w.-]+)\b",re.I)


def key(op):
    return op.kind, op.step, op.action["start"], op.argument_ref["start"]


def normal(text):
    return ' '.join(text.split()).casefold()


def consecutive(history, earlier, later):
    if earlier.kind != later.kind or earlier.observed >= later.step:
        return False
    if earlier.kind.startswith("browser_"):
        allowed = {receipts.tr.THOUGHT, "Orchestrator (-> WebSurfer)"}
        return all(receipts.tr.speaker(e) in allowed for e in history[earlier.observed+1:later.step])
    return later.step == earlier.observed+1


def match(history, question, earlier, later):
    if not consecutive(history, earlier, later) or earlier.results[0] != later.results[0]:
        return None
    same = normal(earlier.argument) == normal(later.argument)
    if earlier.kind == "exception":
        same = earlier.argument == later.argument
    shared = set(earlier.results) & set(later.results)
    if not same:
        if earlier.kind != "search" or len(shared) < 2:
            return None
        texts = [question, earlier.argument, later.argument]
        anchors = set.intersection(*[{m[0].casefold() for m in TASK_ID.finditer(t)} for t in texts])
        words = set.intersection(*[set(transfer_retrieval.words(t)) for t in texts])
        if not anchors and len(words) < 2:
            return None
    return dict(same_argument=same, identical=same and earlier.results == later.results,
                shared_count=len(shared), common_top=receipts.tr.digest(earlier.results[0]),
                shared_results=sorted(receipts.tr.digest(u) for u in shared))


@dataclass
class Path:
    ops: tuple
    edges: tuple

    def export(self):
        return dict(operations=[o.public() for o in self.ops], edges=list(self.edges))


def paths(public):
    history, question = public["history"], public["question"]
    ops = receipts.collect(history)
    groups = [list(g) for _, g in groupby(ops, key=lambda o:o.step)]
    incoming = defaultdict(list)
    all_paths = []
    for left, right in zip(groups,groups[1:]):
        for later in right:
            for earlier in left:
                evidence = match(history, question, earlier, later)
                if not evidence:
                    continue
                prefixes = incoming[key(earlier)]
                # If two different paths feed the same call, only the immediate edge is unambiguous.
                prefix = prefixes[0] if len(prefixes) == 1 else Path((earlier,), ())
                route = Path(prefix.ops+(later,), prefix.edges+(evidence,))
                incoming[key(later)].append(route)
                all_paths.append(route)
    # Repeated prefixes do not cast additional votes for a verdict.
    prefixes = {tuple(key(o) for o in p.ops[:-1]) for p in all_paths if len(p.ops) > 2}
    return ops, [p for p in all_paths if tuple(key(o) for o in p.ops) not in prefixes]


def intent_conflict(question, path):
    if path.ops[0].kind not in ("search", "browser_typed"):
        return None
    task = browser.slots(question)
    inputs = [browser.slots(o.argument) for o in path.ops]
    for slot, (wanted, span) in task.items():
        if slot == "host":
            sites = [SITE.findall(o.argument) for o in path.ops]
            values = [browser.clean_host(v[0]) if len(v) == 1 else None for v in sites]
        else:
            values = [e.get(slot,(None,None))[0] for e in inputs]
        if values[0] and values[0] != wanted and all(v == values[0] for v in values):
            return dict(slot=slot, task_span=list(span), task_sha256=receipts.tr.digest(question[slice(*span)]))
    return None


def addresses(path, current):
    return bool(current and any(current["step"] in (o.step, o.observed) for o in path.ops))


def verdict(public, seed, path, arm):
    if arm not in ARMS:
        raise ValueError("Unknown causal comparison")
    start, retry = path.ops[:2]
    rationale = (seed or {}).get("reason", "")
    constraint = intent_conflict(public["question"],path)
    initial = bool(seed and seed.get("step") == start.step and seed.get("agent") == start.actor and TOPICAL[start.kind].search(rationale))
    # An exception, or a negative progress report, must be observed before the next identical operation.
    prior = bool(start.feedback and start.feedback["step"] < retry.step and path.edges[0]["same_argument"]
                 and browser.REPEAT.search(rationale) and TOPICAL[start.kind].search(rationale))
    note = dict(input_conflict=constraint, seed_origin=initial, explicit_feedback=prior)
    if arm == "identical_only" and not all(e["identical"] for e in path.edges):
        return None,note
    if arm == "always_origin":
        return start,note
    if arm == "always_retry":
        return retry,note
    first_supported = bool(constraint and arm != "without_input_conflict" or initial and arm != "without_origin_diagnosis")
    later_supported = prior and arm != "without_feedback"
    if first_supported == later_supported:
        return None,note
    return (start if first_supported else retry),note


def choose(public, seed, current, routes, arm="full"):
    proposals = {}
    evidence = []
    for i, path in enumerate(routes):
        if not addresses(path,current):
            continue
        proposed, note = verdict(public,seed,path,arm)
        evidence.append(dict(path=i, proposed=proposed.step if proposed else None, **note))
        if proposed:
            proposals[proposed.actor, proposed.step] = proposed
    if len(proposals) != 1:
        return None,evidence
    return next(iter(proposals.values())),evidence
