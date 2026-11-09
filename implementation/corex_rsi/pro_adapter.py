"""Use label-free official Who&When Pro renderings; preserve native strings."""
import json
import re
import sys
from pathlib import Path

from .data import Case, Event


def read_taxonomy(path):
    result, code = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if re.fullmatch(r"[A-Z]+\.\d+:", line):
            code = line[:-1]
            result[code] = ""
        elif code:
            result[code] += line + "\n"
    result={key:value.strip() for key,value in result.items()}
    return result


def pro_public(path, taxonomy):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(raw) != {"benchmark", "blocks", "framework", "official_message", "step_format_hint", "step_index", "task"}:
        raise ValueError("Expected a label-free official public rendering")
    events = []
    for i, block in enumerate(raw["blocks"]):
        text = block["text"]
        match = re.search(r"^Step [^\n]+? \| Agent: ([^\n]+)", text)
        agent = match.group(1).strip() if match else "Context"
        agent = re.sub(r" \((?:planning|tool|analysis)\)$", "", agent)
        coordinate = str(block["coord"]) if block["coord"] is not None else None
        events.append(Event(i, agent, "assistant" if match else "context", text, coordinate))
    return Case(Path(path).stem, raw["task"]["query"], tuple(events), None, True,
                read_taxonomy(taxonomy), "whowhen_pro/" + raw["framework"])


def score_pro(case, decision, labels_path, harness_path):
    """Called only AFTER predictions for a whole study have been frozen."""
    sys.path.insert(0, str(harness_path))
    from whowhen_eval.score import score
    from whowhen_eval.leaderboard import SINGLE_AGENT_FRAMEWORKS
    label = json.loads(Path(labels_path).read_text(encoding="utf-8"))[case.case_id]
    prediction = None
    if decision is not None:
        event = case.events[decision["step"]]
        prediction = {"agent_name": decision["agent"], "step_coord": event.native_step,
                      "error_mode": decision.get("error_mode")}
    result = score(prediction, label["ground_truth"], label["framework"])
    single_agent = label["framework"] in SINGLE_AGENT_FRAMEWORKS
    return {"agent_correct": result["agent"], "step_correct": result["step"],
            "mode_correct": result["mode"], "joint_correct": result["agent"] and result["step"],
            "all_correct": all(result.values()), "who_applicable": not single_agent,
            "native_prediction": prediction, "framework": label["framework"], "denominator": 1,
            "metric_note": "Per-case official scorer; framework macro aggregation is required for a benchmark score."}
