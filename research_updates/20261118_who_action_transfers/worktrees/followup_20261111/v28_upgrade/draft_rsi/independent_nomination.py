"""Register independent nominations, their evidence, and the rule for challenging a seed."""
import re

from .outcome_review import COMMON, anchors


ARMS = ("full", "without_new_candidate", "without_action_evidence", "without_corroboration")
HEADER = re.compile(r"^\s*[*`_ ]*(?:agent name|step number)\s*:", re.I)
REASON = re.compile(r"^\s*[*`_ ]*reason(?: for (?:mistake|error))?\s*:[*\s]*", re.I)
QUOTED = re.compile(r'`([^`\n]{4,220})`|“([^”\n]{4,220})”|"([^"\n]{4,220})"')
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def rationale(text):
    lines = [REASON.sub("", line) for line in text.splitlines() if not HEADER.match(line)]
    return "\n".join(lines).strip()


def register(parsed, cards):
    if not parsed:
        return None
    raw = parsed.get("predicted_step")
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9]{1,9}", raw):
        return None
    step = int(raw)
    if step not in cards or parsed.get("predicted_agent") != cards[step]["recorded_speaker"]:
        return None
    return {"step": step, "agent": cards[step]["recorded_speaker"]}


def meaningful(text):
    words = {word.lower() for word in WORD.findall(text)}
    if len({word for word in words if len(word) >= 4 and word not in COMMON}) >= 2:
        return True
    return any(kind == "literal" for kind, _ in anchors(text))


def witness(event, explanation, search_term=None):
    """Return original-event offsets. Quoted strings and contiguous word matches keep their source."""
    cited = [match.group(match.lastindex) for match in QUOTED.finditer(explanation)]
    if search_term:
        cited.append(search_term)
    options = []
    for text in cited:
        if 4 <= len(text) <= 220 and text in event and meaningful(text):
            start = event.index(text)
            options.append((0, -len(text), start, start+len(text), "quoted"))
    written = anchors(event)
    for key in anchors(explanation).keys() & written.keys():
        start, end = written[key]
        if 4 <= end-start <= 220:
            options.append((1 if key[0] == "literal" else 2, start-end, start, end, key[0]))
    if not options:
        return None
    _, _, start, end, kind = min(options)
    return {"start": start, "end": end, "kind": kind}


def selection(arm, seed, nomination, proposal, other, primary_witness, support_witness):
    """Both original-text nominations are independent of the seed; the conditional proposal is not."""
    if arm not in ARMS:
        raise ValueError("Unknown nomination arm")
    if nomination is None or nomination == seed:
        return "retain"
    from_proposal = nomination == proposal
    from_other = nomination == other
    if arm == "without_new_candidate" and not from_proposal:
        return "retain"
    if arm != "without_corroboration" and not (from_proposal or from_other):
        return "retain"
    if primary_witness:
        return "primary_witness"
    if (from_proposal or from_other) and support_witness:
        return "support_witness"
    return "registered_event" if arm == "without_action_evidence" else "retain"
