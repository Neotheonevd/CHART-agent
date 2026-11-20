"""Select a final review using only source evidence available before the review."""
import hashlib
import re


ARMS = (
    "terminal_routed", "without_terminal", "without_local_review",
    "facts_only", "direct_only", "separate_only",
)
TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
LITERAL = re.compile(
    r"https?://[^\s<>\"']+|"
    r"(?<![\w.])[\w-]+\.(?:csv|json|xlsx|pdf|txt|html?|py)(?!\w)|"
    r"(?<!\w)(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{4,}(?!\w)|"
    r"(?<!\w)(?:[$£€]\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?%|\d+\.\d+)(?!\w)",
    re.IGNORECASE,
)
COMMON = frozenset("""
    about after again also answer below based because before could data details different
    does each final first following found from given have here information into just last
    make more need next only other output provided question response result should some
    specified step task than that their them then there these they this those thus using
    want were what when where which will with would your
""".split())


def anchors(text):
    """Verbatim identifiers or contiguous four-token phrases with two content words."""
    hits = {}
    for match in LITERAL.finditer(text):
        value = match.group().rstrip(".,;:!?)]}")
        if value:
            hits.setdefault(("literal", value), (match.start(), match.start() + len(value)))
    words = list(TOKEN.finditer(text))
    for four in zip(words, words[1:], words[2:], words[3:]):
        tokens = tuple(w.group().casefold() for w in four)
        if len({w for w in tokens if len(w) >= 4 and w not in COMMON and w.isalpha()}) >= 2:
            hits.setdefault(("phrase", " ".join(tokens)), (four[0].start(), four[-1].end()))
    return hits


def route_evidence(pair, receipt, sources, terminal):
    """Return the witnessed edge and an optional terminal continuation without grading its truth."""
    evidence = {"edge": None, "terminal": None}
    if not receipt or receipt.get("direction") != "alternative":
        return evidence
    relation = receipt.get("relation")
    if relation not in ("changed_input", "own_decision"):
        return evidence
    producer_id, consumer_id = receipt.get("producer"), receipt.get("consumer")
    if producer_id not in sources or consumer_id not in sources:
        return evidence
    producer, consumer = sources[producer_id], sources[consumer_id]
    changed = producer if relation == "changed_input" else consumer
    if changed["step"] != pair["alternative"] or producer["step"] >= consumer["step"]:
        return evidence
    if not set(receipt.get("directed", ())).intersection((producer_id, consumer_id)):
        return evidence
    quotes = (receipt.get("producer_quote"), receipt.get("consumer_quote"))
    if any(not isinstance(q, str) or not 4 <= len(q.strip()) <= 220 or q not in s["text"]
           for q, s in zip(quotes, (producer, consumer))):
        return evidence
    evidence["edge"] = {
        "relation": relation, "producer": producer_id, "consumer": consumer_id,
        "producer_step": producer["step"], "consumer_step": consumer["step"],
        "producer_quote_sha256": hashlib.sha256(quotes[0].encode()).hexdigest(),
        "consumer_quote_sha256": hashlib.sha256(quotes[1].encode()).hexdigest(),
    }
    quote = quotes[1]
    terminals = sorted(terminal.items(), key=lambda item: (item[1]["step"], item[0]))
    path_steps = {producer["step"], consumer["step"]} | {
        item["step"] for _, item in terminals if item["step"] >= consumer["step"]
    }
    for handle, item in terminals:
        if item != sources.get(handle):
            raise ValueError("Terminal window differs from the observed source")
        if item["step"] == consumer["step"] and item["speaker"] == consumer["speaker"] and quote in item["text"]:
            offset = item["text"].index(quote)
            evidence["terminal"] = dict(kind="observed_terminal_use", handle=handle, step=item["step"],
                                        quote_offsets=[0, len(quote)], terminal_offsets=[offset, offset + len(quote)])
            return evidence
    # Later recurrence measures continuity of observed text. It does not prove a causal edge.
    query = anchors(quote)
    if not query:
        return evidence
    observed_steps = {key: set() for key in query}
    for item in sources.values():
        for key in query.keys() & anchors(item["text"]).keys():
            observed_steps[key].add(item["step"])
    for handle, item in terminals:
        if item["step"] <= consumer["step"]:
            continue
        seen = anchors(item["text"])
        shared = [k for k in query.keys() & seen.keys() if observed_steps[k] <= path_steps]
        if not shared:
            continue
        key = min(shared, key=lambda k: (k[0] != "literal", query[k][0], k))
        evidence["terminal"] = dict(kind="repeated_" + key[0], handle=handle, step=item["step"],
                                    anchor_sha256=hashlib.sha256(key[1].encode()).hexdigest(),
                                    quote_offsets=list(query[key]), terminal_offsets=list(seen[key]))
        break
    return evidence


def review_head(arm, evidence):
    """Choose one of three review contracts before its response is available."""
    if arm == "terminal_routed":
        return "direct" if evidence["terminal"] else "facts"
    if arm == "without_terminal":
        return "direct" if evidence["edge"] else "facts"
    if arm == "without_local_review":
        return "separate" if evidence["terminal"] else "facts"
    if arm in ("facts_only", "direct_only", "separate_only"):
        return arm.removesuffix("_only")
    raise ValueError("Unknown review arm")
