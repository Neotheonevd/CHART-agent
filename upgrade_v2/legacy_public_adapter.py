"""Read frozen CoREx source windows without importing runners or score files.

The result is development material selected by the OLD upstream pipeline, not
an independent benchmark or a complete original execution environment.
Reference answers, candidate explanations and scores are intentionally absent.
"""
import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_REQUESTS = Path(r"C:/Users/Lenovo/Desktop/CODA-ReID/research/corex/end_to_end_ablations_20261013_continuation1/reference_requests.json")


def public_case(record):
    request = record["request"]
    messages = [m for m in request["messages"] if m.get("role") == "user"]
    if len(messages) != 1:
        raise ValueError("Expected one frozen user payload")
    payload = json.loads(messages[0]["content"])
    windows = []
    seen = set()
    for card in payload.get("event_cards", []):
        if type(card.get("step")) is not int or card["step"] < 0:
            raise ValueError("Invalid original source step")
        spans = card.get("source_windows", [])
        if not isinstance(spans, list):
            raise ValueError("Source windows must be a list")
        for index, span in enumerate(spans):
            if isinstance(span, str):
                content, offset = span, 0
            elif isinstance(span, dict):
                content = span.get("content", span.get("text", ""))
                offset = span.get("offset", 0)
            else:
                raise ValueError("Invalid window")
            if not isinstance(content, str) or not content:
                continue
            if type(offset) is not int or offset < 0:
                raise ValueError("Invalid source offset")
            key = (card["step"], offset, content)
            if key in seen:
                continue
            seen.add(key)
            windows.append({"id": f"S{len(windows)}", "step": card["step"],
                            "agent": card.get("recorded_speaker") or card.get("agent") or "unknown",
                            "text": content})
    if not windows:
        raise ValueError("No public source windows")
    identity = hashlib.sha256(str(record["case"]).encode("utf-8")).hexdigest()[:16]
    return {
        "case_id": f"legacy-development-{identity}",
        "task": payload.get("task", ""),
        "source_windows": windows,
        "metadata": {
            "evidence_origin": "frozen_old_upstream_selected_windows",
            "development_only": True,
            "reference_answer_included": False,
            "hidden_attribution_labels_included": False,
            "cached_candidate_explanations_included": False,
            "full_trace_available": False,
            "direct_comparison_to_old_76_73_valid": False
        }
    }


def load_cases(path=DEFAULT_REQUESTS):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    return [public_case(record) for record in data["requests"]], hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases, source_hash = load_cases(args.requests)
    if not 0 <= args.index < len(cases):
        parser.error("Case index out of range")
    selected = cases[args.index]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "public_development_input_only", "paid_calls": 0,
                      "case_count": len(cases), "source_sha256": source_hash,
                      "selected_case_id": selected["case_id"],
                      "window_count": len(selected["source_windows"]),
                      "source_characters": sum(len(w["text"]) for w in selected["source_windows"]),
                      "output": str(args.output.resolve()) if args.output else None}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
