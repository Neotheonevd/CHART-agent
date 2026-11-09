"""Local, deterministic telecom recovery. No dialogue simulator or model call.

Only public diagnostics and exposed tool schemas reach the policy. Official
assertions stay inside the evaluator; the outcome is developmental feedback.
This is controlled state recovery, not a natural agent-failure attribution task.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

from .data import Case, Event, canonical, digest


class Tau2Recovery:
    evaluation_scope = "tau2_controlled_state_recovery_not_full_dialogue"
    requires_attribution = False
    DIAGNOSTICS = ("check_status_bar", "check_network_status", "check_network_mode_preference",
                   "check_sim_status", "check_data_restriction_status", "check_apn_settings")

    def __init__(self, root, task_id, *, max_replays=100, actors=("user",), max_changes=3):
        root = Path(root).resolve()
        os.environ["TAU2_DATA_DIR"] = str(root / "data")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        sys.path.insert(0, str(root / "src"))
        from loguru import logger
        logger.remove()
        from tau2.data_model.tasks import Task
        from tau2.domains.telecom.environment import get_environment
        source = root / "data" / "tau2" / "domains" / "telecom" / "tasks.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        raw = next(row for row in rows if row["id"] == task_id)
        self._task = Task.model_validate(raw)
        self._base = get_environment()
        ini = self._task.initial_state
        self._base.set_state(initialization_data=ini.initialization_data if ini else None,
                             initialization_actions=ini.initialization_actions if ini else None,
                             message_history=(ini.message_history or []) if ini else [], strict=True)
        self.task_id, self.max_replays = task_id, max_replays
        self.actors, self.max_changes = tuple(actors), max_changes
        public_instructions = raw.get("user_scenario", {}).get("instructions", {})
        self.public_instructions = {k: public_instructions[k] for k in ("reason_for_call", "known_info", "task_instructions") if k in public_instructions}
        self.stats = {"replays": 0, "mutating_tool_calls": 0, "diagnostic_tool_calls": 0, "assertion_evaluations": 0}
        self._allowed = {}
        self._readonly = {}
        exposed = [("user", tool) for tool in self._base.get_user_tools()] if "user" in actors else []
        if "assistant" in actors:
            exposed.extend(("assistant", tool) for tool in self._base.get_tools())
        for actor, tool in exposed:
            if self._base._is_mutating_tool(tool.name):
                self._allowed[(actor, tool.name)] = tool
            else:
                self._readonly[(actor, tool.name)] = tool
        # This development slice exposes device-side repairs only. No candidate
        # patches, successful subsets or previous benchmark results are loaded.
        self._initial = self._run([])
        self.provenance = {"task_id": task_id, "task_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                           "environment_source_sha256": hashlib.sha256((root / "src/tau2/domains/telecom/environment.py").read_bytes()).hexdigest(),
                           "scope": self.evaluation_scope, "exposed_actors": list(actors), "max_changes": max_changes,
                           "hidden_assertions": "evaluator only; only scalar outcomes exposed as development feedback"}

    def replay_specification(self):
        return {"kind": "replay", "changes": [{"requestor": "exposed actor", "name": "exposed tool name", "arguments": {}}],
                "max_changes": self.max_changes, "tools": [{"requestor": actor, "name": name, "description": tool.short_desc,
                    "parameters": tool.params.model_json_schema()} for (actor, name), tool in sorted(self._allowed.items())],
                "read_only_tools": [{"requestor": actor, "name": name, "description": tool.short_desc,
                    "parameters": tool.params.model_json_schema()} for (actor, name), tool in sorted(self._readonly.items())],
                "semantics": "Fresh initial state on EVERY replay; apply ordered tools, then public diagnostics and fixed task assertions. Toggles are not idempotent."}

    def _validate_diagnostic(self, name, arguments, requestor):
        tool = self._readonly.get((requestor, name))
        if not tool or not isinstance(arguments, dict) or not set(arguments) <= set(tool.params.model_fields):
            raise ValueError("Diagnostic tool outside exposed read-only scope")
        tool.params.model_validate(arguments)

    def _diagnostic_observation(self, env, name, arguments, requestor, state):
        self.stats["diagnostic_tool_calls"] += 1
        return {"kind": "diagnose", "name": name, "arguments": copy.deepcopy(arguments), "requestor": requestor,
                "text": str(env.make_tool_call(name, requestor=requestor, **arguments)),
                "state": state}

    def diagnose(self, name, arguments, requestor="user"):
        self._validate_diagnostic(name, arguments, requestor)
        return self._diagnostic_observation(copy.deepcopy(self._base), name, arguments, requestor,
                                            "fresh initial snapshot")

    def diagnose_after(self, changes, name, arguments, requestor="user"):
        self._validate_diagnostic(name, arguments, requestor)
        normalized = self._normalize_changes(changes)
        return self._run(normalized, post_query=(name, arguments, requestor))

    def case(self, case_id=None):
        case_id = case_id or "tau2-" + digest({"task": self.task_id, "actors": self.actors})[:16]
        task = "Resolve the user's stated telecom problem using exposed tools; satisfy the public requirements below and verify the result. "
        task += "This is controlled recovery from an official task initial state; no failed agent action was observed, so do not invent an attribution."
        task += "\nPublic user requirements and supplied facts: " + canonical(self.public_instructions)
        events = [Event(0, "Task", "user", task)]
        events += [Event(i + 1, "DeviceDiagnostics", "tool", name + ": " + text)
                   for i, (name, text) in enumerate(self._initial["public_diagnostics"].items())]
        return Case(case_id, task, tuple(events), None, not self._initial["success"])

    def execute(self, changes=()):
        if changes == ():
            return copy.deepcopy(self._initial)
        return self._run(self._normalize_changes(changes))

    def _normalize_changes(self, changes):
        if not isinstance(changes, list) or len(changes) > self.max_changes:
            raise ValueError("Ordered intervention budget exceeded")
        normalized=[]
        for raw_change in changes:
            if not isinstance(raw_change,dict):
                raise ValueError("Tool action must be an object")
            change=copy.deepcopy(raw_change)
            if 'requestor' not in change and isinstance(change.get('name'),str):
                actors={actor for actor,name in list(self._allowed)+list(self._readonly) if name==change['name']}
                if len(actors)==1:change['requestor']=next(iter(actors))
            if 'arguments' not in change:
                tool=self._allowed.get((change.get('requestor'),change.get('name'))) or self._readonly.get((change.get('requestor'),change.get('name')))
                if tool and not any(field.is_required() for field in tool.params.model_fields.values()):
                    change['arguments']={}
            if not isinstance(change, dict) or set(change) != {"requestor", "name", "arguments"}:
                raise ValueError("Device intervention schema mismatch")
            key=(change["requestor"],change["name"])
            tool = self._allowed.get(key) or self._readonly.get(key)
            if not tool or not isinstance(change["arguments"], dict):
                raise ValueError("Device tool outside exposed scope")
            if not set(change["arguments"]) <= set(tool.params.model_fields):
                raise ValueError("Unknown device tool argument")
            tool.params.model_validate(change["arguments"])
            normalized.append(change)
        return normalized

    def _run(self, changes, post_query=None):
        if self.stats["replays"] >= self.max_replays:
            raise RuntimeError("Local replay budget exhausted")
        self.stats["replays"] += 1
        env = copy.deepcopy(self._base)
        results, errors = [], []
        for change in changes:
            mutating=(change["requestor"],change["name"]) in self._allowed
            self.stats["mutating_tool_calls" if mutating else "diagnostic_tool_calls"] += 1
            try:
                result = env.make_tool_call(change["name"], requestor=change["requestor"], **change["arguments"])
                env.sync_tools()
                results.append({"name": change["name"], "requestor":change["requestor"],"mutating":mutating,"result": str(result)})
            except Exception as exc:
                errors.append({"name": change["name"], "error_type": type(exc).__name__,"mutating":mutating})
                break
        if post_query is not None:
            if errors:
                raise ValueError("Replay stopped before the intervention completed")
            try:
                return self._diagnostic_observation(env, *post_query, "after replayed intervention")
            except Exception as exc:
                raise ValueError(f"Read-only observation failed: {type(exc).__name__}") from exc
        diagnostics = {}
        for name in self.DIAGNOSTICS:
            self.stats["diagnostic_tool_calls"] += 1
            try:
                diagnostics[name] = str(env.make_tool_call(name, requestor="user"))
            except Exception as exc:
                diagnostics[name] = "ERROR:" + type(exc).__name__
        assertions = self._task.evaluation_criteria.env_assertions or []
        if not assertions:
            raise ValueError("Task has no fixed environment assertion")
        values = [bool(env.run_env_assertion(a, raise_assertion_error=False)) for a in assertions]
        self.stats["assertion_evaluations"] += len(values)
        return {"interventions_executed": copy.deepcopy(changes[:len(results)]), "tool_results": results,
                "public_diagnostics": diagnostics, "errors": errors,
                "absolute_error": len(values) - sum(values) + len(errors),
                "success": all(values) and not errors, "evaluation": self.evaluation_scope}
