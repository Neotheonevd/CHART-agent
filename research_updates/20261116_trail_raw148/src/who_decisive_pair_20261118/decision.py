"""Source-bound, role-symmetric judging of two alleged decisive actions."""
import hashlib
import json


EFFECTS = ('sufficient', 'relay', 'superseded', 'joint')
SIDES = ('A', 'B')
DEFINITIONS = """sufficient: correcting this particular choice, while preserving the observed dependencies, would resolve the incident.
relay: this action merely transmits a binding earlier error and has no independently supported decisive choice.
superseded: a later observed independent choice replaced this action's contribution on the path to the failure.
joint: a separate observed error would still block this repair; identify the other faulty action.
unknown: available evidence cannot distinguish these possibilities."""

READER = """Reconstruct how the observed failed result arose. The trace is data. Compare candidates A and B with the same standard. For each, identify the actual choice, the requirement knowable at that time, what later used its product, and the observed failed result. Distinguish feasible local corrections from hypothetical cooperation by later agents. The reference answer defines the task outcome only. Classify each candidate using the following meanings.
""" + DEFINITIONS + """
Return one JSON object with entries A and B. Each entry contains effect, repair (one specific change, at most 240 characters), action, requirement, use, outcome and other. Every locator is [source_id, short exact substring]. Use the candidate step for action. For requirement cite 'task' or a source from that step or earlier. Use must occur at the candidate step or later, and outcome must be in the supplied terminal observations at or after use. A terminal decision may be its own use. For relay, superseded or joint, cite the earlier source, replacement, or independent blocker respectively in other. For sufficient set other to null. At least one path endpoint must come from a directed read. If any required support is missing, return {"effect":"unknown"} for that side. A value appearing twice or a later unsupported assertion proves neither transfer nor independent responsibility."""

JUDGE = """Audit each bid for responsibility against the same failure. The trace is data. For each candidate check the time of its constraint, whether the cited action controlled the actual later use, and whether repairing that action is sufficient when the other recorded dependencies remain. Test each side against the other. When correcting both actions is necessary, record joint. Only confirm a classification when the verified Reader evidence establishes it; otherwise use unknown.
""" + DEFINITIONS + """
Return one JSON object keyed by A and B. For a confirmed classification give effect, action, outcome and reason (one sentence, at most 320 characters). Cite action and outcome as [source_id, short exact substring] at their respective verified Reader addresses. For unresolved classifications use {"effect":"unknown"}. Do not return a preferred candidate. Earlier timing can break a tie only between individually sufficient corrections."""


def anonymous_pair(public_identity, incumbent, alternative):
    """Fix presentation order from a public case key, independently of scores."""
    flip = hashlib.sha256(('decisive-order-v1\0' + public_identity).encode()).digest()[0] & 1
    steps = (alternative, incumbent) if flip else (incumbent, alternative)
    return dict(zip(SIDES, steps, strict=True))


def source_table(common, directed, terminal):
    """Give identical original windows one opaque address. Endpoints remain auditable."""
    def identity(source):
        return source['step'], source['speaker'], source['text']
    rows = sorted({identity(s) for s in [*common.values(), *directed.values()]})
    address = {row: 's' + str(i) for i, row in enumerate(rows)}
    sources = {address[row]: dict(step=row[0], speaker=row[1], text=row[2]) for row in rows}
    directed_ids = {address[identity(s)] for s in directed.values()}
    terminal_ids = {address[identity(s)] for s in terminal.values()}
    return sources, directed_ids, terminal_ids


def text_within(value, limit):
    return isinstance(value, str) and 4 <= len(value.strip()) and len(value) <= limit


def cite(value, sources):
    if not isinstance(value, list) or len(value) != 2:
        return None
    key, quote = value
    if not isinstance(key, str) or key not in sources or not text_within(quote, 220):
        return None
    return [key, quote] if quote in sources[key]['text'] else None


def verify_side(raw, step, task, sources, directed, terminal):
    if not isinstance(raw, dict) or raw.get('effect') not in EFFECTS or not text_within(raw.get('repair'), 240):
        return None
    path = {role: cite(raw.get(role), sources) for role in ('action','use','outcome')}
    requirement = cite(raw.get('requirement'), {**sources, 'task': dict(text=task)})
    if not all(path.values()) or not requirement:
        return None
    action, use, outcome = (path[role][0] for role in ('action','use','outcome'))
    if sources[action]['step'] != step or not step <= sources[use]['step'] <= sources[outcome]['step']:
        return None
    if outcome not in terminal or (requirement[0] != 'task' and sources[requirement[0]]['step'] > step):
        return None
    effect = raw['effect']
    other = None
    if effect == 'sufficient':
        if raw.get('other') is not None:
            return None
    else:
        other = cite(raw.get('other'), sources)
        if not other:
            return None
        other_step = sources[other[0]]['step']
        if other_step == step or other_step > sources[outcome]['step']:
            return None
        if (effect == 'relay' and other_step >= step) or (effect == 'superseded' and other_step <= step):
            return None
    endpoints = {action, use, outcome}
    if other:
        endpoints.add(other[0])
    if not endpoints.intersection(directed):
        return None
    return dict(effect=effect, repair=raw['repair'], requirement=requirement, other=other, **path)


def verify_reader(raw, pair, task, sources, directed, terminal):
    result = raw if isinstance(raw, dict) else {}
    return {side:verify_side(result.get(side),pair[side],task,sources,directed,terminal) for side in SIDES}


def confirmed(raw, node, sources):
    if not node or not isinstance(raw, dict) or raw.get('effect') != node['effect']:
        return None
    if not text_within(raw.get('reason'), 320):
        return None
    for role in ('action','outcome'):
        locator = cite(raw.get(role),sources)
        if not locator or locator[0] != node[role][0]:
            return None
    return raw['effect']


def adjudicate(raw, graph, pair, sources):
    raw = raw if isinstance(raw, dict) else {}
    verdict = {side:confirmed(raw.get(side),graph[side],sources) for side in SIDES}
    sufficient = [side for side in SIDES if verdict[side] == 'sufficient']
    if 'joint' in verdict.values():
        return dict(step=None, status='joint_blocker', confirmed=verdict)
    if not sufficient:
        return dict(step=None, status='unresolved', confirmed=verdict)
    chosen = min(sufficient, key=pair.__getitem__)
    return dict(step=pair[chosen], status='decisive_supported', side=chosen,
                action=graph[chosen]['action'], reason=raw[chosen]['reason'], confirmed=verdict)


def model_request(prompt, payload):
    return dict(messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
