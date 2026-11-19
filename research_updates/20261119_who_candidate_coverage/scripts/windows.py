"""Reuse overlap in the original proposal excerpts for previously absent trace evidence."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import re


MODES = ("parent", "fold", "chronological", "linked")
WIDTH = 360
TOKEN = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*", re.UNICODE)
COMMON = set("about after agent before could data error failure first from given have into last "
             "message more must need only original other output please question response should "
             "step task that their them then there these they this tool user what when which with "
             "would your assistant answer information".split())


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def cost(request):
    # The original Who transport reserves the size of this exact JSON plus a constant output allowance.
    return len(json.dumps(request["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def terms(text):
    return {t for m in TOKEN.finditer(text) if (t := m.group().casefold()) not in COMMON
            and (len(t) >= 3 or any(c.isdigit() for c in t))}


def intervals(parts):
    merged = []
    for left, right in sorted(parts):
        if left == right:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def gaps(length, covered):
    at = 0
    for left, right in intervals(covered):
        if at < left:
            yield at, left
        at = right
    if at < length:
        yield at, length


def character_ranges(event, text):
    spans = []
    for excerpt in event["excerpts"]:
        quote = excerpt["text"]
        if excerpt["id"] == f"{event['step']}a" and text.startswith(quote):
            left = 0
        elif excerpt["id"] == f"{event['step']}b" and text.endswith(quote):
            left = len(text) - len(quote)
        elif m := re.fullmatch(str(event["step"])+r"x(\d+)", excerpt["id"]):
            left = int(m.group(1))
            if text[left:left+len(quote)] != quote:
                raise ValueError("Retrieved excerpt has no source at the recorded offset")
        else:
            left = text.find(quote)
            if left < 0 or text.find(quote, left + 1) >= 0:
                raise ValueError("Ambiguous or missing original excerpt")
        spans.append((left, left + len(quote)))
    return spans


def visible(payload, history):
    covered = [[] for _ in history]
    for e in payload["original_events"]:
        covered[e["step"]].extend(character_ranges(e, history[e["step"]]["content"]))
    for item in payload["terminal_observations"].values():
        text = history[item["step"]]["content"]
        left = text.find(item["text"])
        if left < 0:
            raise ValueError("Terminal observation is missing from the source")
        covered[item["step"]].append((left, left + len(item["text"])))
    for item in payload.get("additional_original_windows", []):
        left, text = item["offset"], item["text"]
        if history[item["step"]]["content"][left:left + len(text)] != text:
            raise ValueError("Additional observation moved in the original trace")
        covered[item["step"]].append((left, left + len(text)))
    return [intervals(s) for s in covered]


def fold(payload, history):
    repeated = 0
    for event in payload["original_events"]:
        body = history[event["step"]]["content"]
        spans = character_ranges(event, body)
        union = intervals(spans)
        duplicate = sum(b-a for a,b in spans) - sum(b-a for a,b in union)
        if duplicate > 0:
            assert len(union) == 1
            left, right = union[0]
            event["excerpts"] = [dict(id=event["excerpts"][0]["id"], text=body[left:right])]
            repeated += duplicate
    return repeated


def units(payload, history, covered, mode):
    catalog = {v["step"] for v in payload["step_catalog"]}
    query = terms(payload["task"])
    endpoint = terms(" ".join(v["text"] for v in payload["terminal_observations"].values()))
    texts = [terms(e["content"]) for e in history]
    frequency = Counter(w for words in texts for w in words)
    def weight(words):
        return sum(math.log1p(len(history)/(1+frequency[w])) for w in sorted(words))
    per_event = {}
    for step in sorted(catalog):
        text = history[step]["content"]
        chunks = []
        for start,end in gaps(len(text), covered[step]):
            for left in range(start, end, WIDTH):
                right = min(end, left+WIDTH)
                if not text[left:right].strip():
                    continue
                score = 0.
                if mode == "linked":
                    words = terms(text[left:right])
                    q, e = words & query, words & endpoint
                    shared = {w for w in words if 2 <= frequency[w] <= max(2, len(history)//3)}
                    # A passage joining the task and the observed outcome ranks above a generic match to either.
                    score = 2*min(weight(q),weight(e))+weight(q|e)+0.25*weight(shared)
                chunks.append((-score,left,right))
        if chunks:
            per_event[step] = sorted(chunks)
    recently_seen = {step: bool(covered[step]) for step in per_event}
    return sorted((rank, recently_seen[step], priority, step, left, right)
                  for step,chunks in per_event.items() for rank,(priority,left,right) in enumerate(chunks))


def extend(request, history, mode):
    if mode not in MODES:
        raise ValueError(mode)
    original_size = cost(request)
    payload = json.loads(request["messages"][-1]["content"])
    assert payload["reference_task_answer"] == ""
    original_visible = visible(payload, history)
    meta = dict(before_bytes=original_size, duplicate_chars=0, added=[], before_visible_steps=sum(map(bool,original_visible)))
    if mode == "parent":
        meta.update(after_bytes=original_size, after_visible_steps=meta["before_visible_steps"])
        return request, meta
    repeated = fold(payload, history)
    meta["duplicate_chars"] = repeated
    new_visible = visible(payload, history)
    if original_visible != new_visible:
        raise ValueError("Folding lost or relocated original evidence")
    result = deepcopy(request)
    def render():
        result["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False)
        return cost(result)
    remaining = original_size-render()
    if remaining < 0:
        raise ValueError("A folded request grew")
    if mode != "fold" and remaining > 100:
        events = {e["step"]:e for e in payload["original_events"]}
        for _, _, _, step, left, right in units(payload, history, new_visible, mode):
            item = events.get(step)
            fresh_event = item is None
            if fresh_event:
                e = history[step]
                item = dict(step=step, speaker=e.get("name") or e.get("role"), excerpts=[])
                events[step] = item
                payload["original_events"].append(item)
                payload["original_events"].sort(key=lambda x:x["step"])
            body = history[step]["content"]
            snippet = dict(id=f"{step}x{left}",text=body[left:right])
            item["excerpts"].append(snippet)
            size = render()
            if size > original_size:
                # Preserve a usable prefix when a complete unit will not fit, including JSON escaping.
                low, high = 0, right-left
                while low < high:
                    mid = (low+high+1)//2
                    snippet["text"] = body[left:left+mid]
                    if render() <= original_size:
                        low = mid
                    else:
                        high = mid-1
                length = low
                if length < min(48,right-left):
                    item["excerpts"].pop()
                    if fresh_event:
                        payload["original_events"].remove(item)
                        del events[step]
                    continue
                right = left+length
                snippet["text"] = body[left:right]
                size = render()
            meta["added"].append(dict(step=step,left=left,right=right,
                text_sha256=digest_bytes(body[left:right].encode())))
            new_visible[step].append((left,right))
            if original_size-size < 82:
                break
    meta.update(after_bytes=render(), after_visible_steps=sum(map(bool,new_visible)))
    assert meta["after_bytes"] <= original_size
    return result, meta
