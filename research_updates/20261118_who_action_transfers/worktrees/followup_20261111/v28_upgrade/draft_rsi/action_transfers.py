"""Locate a blamed action on a recorded decision, delivery and response."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re

from .outcome_review import LITERAL
from .responsibility_location import QUOTE, lead


LEDGER = "Updated Ledger:"
THOUGHT = "Orchestrator (thought)"
ADDRESS = re.compile(r"Orchestrator \(-> ([^()\n]+)\)")
PROGRAM = re.compile(r"^ *\x60{3}(?:python(?:3)?|bash|sh)\s*\n(.+?)^ *\x60{3}[ \t]*$", re.I | re.M | re.S)
RESULT = re.compile(r"^\s*exitcode:\s*(-?\d+)\s*\([^\n]*\)\s*\n\s*Code output:[ \t]*\n?", re.I)
SEND = re.compile(r"\b(?:instruct(?:s|ed|ing)?|ask(?:s|ed|ing)?|direct(?:s|ed|ing)?|told|tell(?:s|ing)?|"
                  r"assign(?:s|ed|ing)?|delegat(?:e|es|ed|ing)|request(?:s|ed|ing))\b", re.I)
THINK = re.compile(r"\b(?:assum(?:e|es|ed|ing)|conclud(?:e|es|ed|ing)|decid(?:e|es|ed|ing)|"
                   r"select(?:s|ed|ing)?|chose|choosing|believ(?:e|es|ed|ing)|judg(?:e|es|ed|ing)|"
                   r"interpret(?:s|ed|ing)?|accept(?:s|ed|ing)?|plan(?:s|ned|ning)?|misidentifi(?:ed|es))\b", re.I)
STOP = re.compile(r"\b(?:terminat(?:e|es|ed|ing|ion)|prematur\w*\s+(?:end|stop|conclud)|"
                  r"(?:mark(?:ed|ing)?|declar(?:ed|ing)?|deem(?:ed|ing)?)\b.{0,55}?\b(?:satisfied|complete))", re.I)
NUMBER = re.compile(r"(?<![\w.])(?:\d{2,}(?:,\d{3})*(?:\.\d+)?|\d\.\d+)(?:%|\b)(?![\w.]\d)")
COUNTERFACTUAL = re.compile(r"\b(?:instead of|rather than|should have|should instead|correct answer (?:was|is))\b", re.I)


def speaker(event):
    return event.get("name") or event.get("role") or ""


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Ambiguous ledger field")
        result[key] = value
    return result


def member(text, start, name):
    """Return the physical UTF-8-decoded text offsets of a known JSON member value."""
    decoder = json.JSONDecoder()
    cursor = text.index("{", start) + 1
    while True:
        cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
        if text[cursor] == "}":
            raise KeyError(name)
        key, cursor = decoder.raw_decode(text, cursor)
        cursor = text.index(":", cursor) + 1
        cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
        value, end = decoder.raw_decode(text, cursor)
        if key == name:
            return value, cursor, end
        cursor = end
        cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
        if text[cursor] != ",":
            raise KeyError(name)
        cursor += 1


@dataclass(frozen=True)
class Transfer:
    kind: str
    source: int
    delivery: int
    notice: int | None
    reply: int | None
    author: str
    recipient: str
    span: tuple
    payload: str

    def covers(self, index):
        return index in (self.source, self.delivery, self.notice, self.reply)

    def shape(self):
        return dict(kind=self.kind, source=self.source, delivery=self.delivery, notice=self.notice,
                    reply=self.reply, payload_sha256=digest(self.payload))


def planner_transfer(history, i):
    raw = history[i]["content"]
    if speaker(history[i]) != THOUGHT or not raw.startswith(LEDGER):
        return None
    # Validate the entire object, including repeated keys, before accepting field offsets.
    try:
        parsed = json.loads(raw[len(LEDGER):], object_pairs_hook=unique_object)
        satisfied = parsed["is_request_satisfied"]["answer"]
        if type(satisfied) is not bool:
            return None
        if satisfied:
            if (i + 2 >= len(history) or speaker(history[i+1]) != THOUGHT
                    or history[i+1]["content"].strip() != "Request satisfied."
                    or speaker(history[i+2]) != "Orchestrator (termination condition)"):
                return None
            _, start, _ = member(raw, len(LEDGER), "is_request_satisfied")
            value, left, right = member(raw, start, "reason")
            if not isinstance(value, str) or not value.strip():
                return None
            return Transfer("completion", i, i+2, i+1, None, "Orchestrator", "", (left, right), value)
        dest = parsed["next_speaker"]["answer"]
        field, start, _ = member(raw, len(LEDGER), "instruction_or_question")
        value, left, right = member(raw, start, "answer")
        if (not isinstance(dest, str) or not isinstance(value, str) or not value.strip()
                or not isinstance(field, dict) or i+1 >= len(history)):
            return None
        dispatch = history[i+1]
        match = ADDRESS.fullmatch(speaker(dispatch))
        if not match or match[1] != dest or dispatch["content"].strip() != value.strip():
            return None
        following = i+2
        notice = None
        if (following < len(history) and speaker(history[following]) == THOUGHT
                and history[following]["content"].strip().rstrip(".") == "Next speaker " + dest):
            notice = following
            following += 1
        reply = following if following < len(history) and speaker(history[following]) == dest else None
        return Transfer("delegation", i, i+1, notice, reply, "Orchestrator", dest, (left, right), value.strip())
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def transfers(history):
    result = []
    for i, event in enumerate(history):
        chain = planner_transfer(history, i)
        if chain:
            result.append(chain)
        if i+1 >= len(history) or speaker(history[i+1]) != "Computer_terminal" or speaker(event) == "Computer_terminal":
            continue
        code = list(PROGRAM.finditer(event["content"]))
        output = RESULT.match(history[i+1]["content"])
        if len(code) == 1 and output:
            observed = history[i+1]["content"][output.end():].strip()
            result.append(Transfer("execution", i, i+1, None, i+1, speaker(event), "Computer_terminal",
                                   code[0].span(1), observed))
    return result


def diagnostic(reason):
    claim = COUNTERFACTUAL.split(lead(reason), maxsplit=1)[0]
    # Later descriptions of the consequence should not turn a planning error into a dispatch.
    action = re.split(r"\b(?:which (?:then|led|caused)|as a result|consequently|leading to)\b", claim, maxsplit=1, flags=re.I)[0]
    return claim, action


def coordinator_phase(action):
    verbs = [(m.start(), stage) for pattern, stage in ((SEND, "dispatch"), (THINK, "decision"))
             if (m := pattern.search(action))]
    return min(verbs)[1] if verbs else None


def keys(claim, question):
    values = {m.group(m.lastindex).strip() for m in QUOTE.finditer(claim)}
    values.update(m.group().rstrip(".,:!?)]}") for m in LITERAL.finditer(claim))
    values.update(m.group() for m in NUMBER.finditer(claim))
    return [v for v in sorted(values) if v and (len(v) >= 4 or v.isdigit()) and not occurs(question, v)]


def occurs(text, value):
    return re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I) is not None


def endpoint(chain, actor, phase, stopping):
    if chain.kind == "completion":
        return chain.source if actor == chain.author and stopping else None
    if actor == chain.recipient:
        return chain.reply
    if actor != chain.author:
        return None
    if chain.kind == "execution" or phase == "decision":
        return chain.source
    return chain.delivery if phase == "dispatch" else None


def state_witness(history, chain, values):
    if chain.kind == "completion" or chain.reply is None:
        return []
    if chain.kind == "execution":
        start, end = chain.span
        before = history[chain.source]["content"][start:end]
        after = chain.payload
    else:
        before = chain.payload
        after = history[chain.reply]["content"]
    return [v for v in values if occurs(before, v) and occurs(after, v)]


def citation(history, step, chain, matches):
    text = history[step]["content"]
    left, right = chain.span if step == chain.source else (0, len(text))
    while left < right and text[left].isspace():
        left += 1
    if left == right:
        return None
    for value in sorted(matches, key=lambda x: (-len(x), x)):
        m = re.search(re.escape(value), text[left:right], re.I)
        if m:
            left = max(left, left + m.start() - 32)
            break
    return dict(start=left, end=min(left+220, right), kind="recorded_transfer")


def evidence(history, question, seed, chain_list):
    claim, action = diagnostic(seed["reason"])
    phase, stopping = coordinator_phase(action), STOP.search(action) is not None
    values = keys(claim, question)
    local, cross = [], []
    for chain in chain_list:
        target = endpoint(chain, seed["agent"], phase, stopping)
        if target is None or not history[target]["content"].strip():
            continue
        shared = state_witness(history, chain, values)
        nearby = chain.covers(seed["step"])
        if not shared and not nearby:
            continue
        ref = citation(history, target, chain, shared)
        if ref is None:
            continue
        info = dict(step=target, action=ref, chain=chain.shape(), value_sha256=sorted(map(digest, shared)))
        if nearby:
            local.append(info)
        if shared:
            cross.append(info)
    return dict(local=local, cross=cross, phase=phase, stopping=stopping)


def select(proof, arm):
    if arm not in ("full", "local_only", "state_only", "control"):
        raise ValueError("Unknown transfer arm")
    witnesses = []
    if arm in ("full", "local_only"):
        witnesses.extend(proof["local"])
    if arm in ("full", "state_only"):
        witnesses.extend(proof["cross"])
    if len({w["step"] for w in witnesses}) != 1:
        return None
    return next((w for w in witnesses if w["value_sha256"]), witnesses[0])
