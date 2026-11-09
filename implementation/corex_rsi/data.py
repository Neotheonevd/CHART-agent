from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Event:
    step: int
    agent: str
    role: str
    content: str
    native_step: str | None = None


@dataclass(frozen=True)
class Case:
    case_id: str
    task: str
    events: tuple[Event, ...]
    reference_answer: str | None = None
    observed_failure: bool = True
    error_taxonomy: dict | None = None
    benchmark: str = "whowhen"

    @classmethod
    def from_public(cls, value):
        allowed = {"case_id", "task", "events", "reference_answer", "observed_failure", "error_taxonomy", "benchmark"}
        if not isinstance(value, dict) or not set(value) <= allowed:
            raise ValueError("Public case contains unsupported fields")
        events = tuple(Event(**row) for row in value["events"])
        if not events or [e.step for e in events] != list(range(len(events))):
            raise ValueError("Events must retain contiguous original zero-based steps")
        if any(not isinstance(e.content, str) or not e.agent for e in events):
            raise ValueError("Invalid source event")
        return cls(value["case_id"], value["task"], events,
                   value.get("reference_answer"), value.get("observed_failure", True),
                   value.get("error_taxonomy"), value.get("benchmark", "whowhen"))

    @property
    def hash(self):
        return digest(asdict(self))

    def index(self):
        return [{"step": e.step, "agent": e.agent, "role": e.role,
                 "characters": len(e.content), "preview": e.content[:160]} for e in self.events]

    def public_context(self):
        return {"case_id": self.case_id, "task": self.task,
                "reference_task_answer": self.reference_answer,
                "observed_failure": self.observed_failure, "source_index": self.index(),
                "indexing": "internal zero-based event indices for citations; native coordinates preserved separately",
                "native_coordinates": {str(e.step): e.native_step for e in self.events if e.native_step is not None},
                "benchmark": self.benchmark, "error_taxonomy": self.error_taxonomy}

    def verify(self, citation):
        if isinstance(citation, dict) and set(citation) == {"source", "quote"}:
            text = {"task": self.task, "task_answer": self.reference_answer}.get(citation["source"])
            quote = citation["quote"]
            return isinstance(text, str) and isinstance(quote, str) and 0 < len(quote) <= 1200 and quote in text
        if not isinstance(citation, dict) or set(citation) != {"step", "quote"}:
            return False
        step, quote = citation["step"], citation["quote"]
        return (type(step) is int and 0 <= step < len(self.events) and
                isinstance(quote, str) and 0 < len(quote) <= 1200 and
                quote in self.events[step].content)


def whowhen_public(path: Path, reference_visible=True):
    """Whitelist full original history; no old candidates or attribution gold."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    public = {"case_id": Path(path).stem, "task": raw["question"],
              "reference_answer": str(raw["ground_truth"]) if reference_visible else None,
              "observed_failure": not bool(raw.get("is_correct", False)),
              "events": [{"step": i, "agent": h.get("name") or h.get("role") or "unknown",
                          "role": h.get("role", "unknown"), "content": h["content"]}
                         for i, h in enumerate(raw["history"])]}
    return Case.from_public(public)


def score_whowhen(path: Path, decision):
    """Scorer-only entry point, called after the diagnostic session terminates."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    agent, step = raw["mistake_agent"], int(raw["mistake_step"])
    valid = isinstance(decision, dict) and type(decision.get("step")) is int
    a = valid and decision.get("agent") == agent
    s = valid and decision["step"] == step
    return {"valid_decision": bool(valid), "agent_correct": bool(a),
            "step_correct": bool(s), "joint_correct": bool(a and s),
            "denominator": 1, "indexing": "original zero-based steps"}
