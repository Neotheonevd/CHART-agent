"""Materialize source-bound graph edits around the legacy Judger.

Source binding verifies what was observed. The legacy Judger still decides
what those observations imply about responsibility.
"""
from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class Source:
    step: int
    offset: int
    quote: str


def content(history, step):
    if type(step) is int and 0 <= step < len(history):
        return history[step].get("content") or ""
    return ""


def bind(history, windows, handle, quote=None):
    """Resolve a cited substring against both the registered window and original event."""
    if not isinstance(handle, str) or handle not in windows:
        return None
    window = windows[handle]
    step, text = window["step"], window["text"]
    quote = text if quote is None else quote
    if not isinstance(quote, str) or not quote.strip() or quote not in text:
        return None
    offset = content(history, step).find(text)
    if offset < 0:
        return None
    return Source(step, offset + text.index(quote), quote)


def evidence_graph(history, proposal, packet):
    """Build a bounded local graph from a proposal and the legacy verified receipt."""
    windows = packet["source_windows"]
    pair = packet["candidate_steps"]
    incumbent, alternative = pair["incumbent"], pair["alternative"]
    stages = [k for k in windows if k.startswith("t") and k[1:].isdigit()]
    terminal_sources = [src for key in stages if (src := bind(history, windows, key))]
    candidates = {side: {"event": step, "status": "hypothesis"} for side, step in pair.items()}
    graph = {"candidate_steps": candidates, "terminal_observations": [asdict(src) for src in terminal_sources],
             "dispute": {}, "nodes": sorted(set(pair.values()) | {src.step for src in terminal_sources}),
             "edges": [], "gaps": [], "edits": []}
    if proposal.get("alternative_step") == alternative:
        graph["dispute"] = {k: proposal[k] for k in ("kind", "hypothesis", "consumer_step", "pivot", "search_term")
                            if k in proposal}
        graph["edits"].append({"op": "propose", "candidate": alternative,
                               "status": "hypothesis", "competing_with": incumbent})
    else:
        graph["gaps"].append("proposal_not_aligned")
    receipt = packet.get("reader_receipt") or {}
    if not receipt:
        graph["gaps"].append("no_independently_bound_use")
        return graph
    roles = ("producer", "consumer", "boundary") if receipt.get("relation") == "bypassed_input" else (
        "producer", "consumer")
    sources = {role: bind(history, windows, receipt.get(role), receipt[f"{role}_quote"])
               if isinstance(receipt.get(f"{role}_quote"), str) else None for role in roles}
    if (not all(sources.values()) or sources["producer"].step >= sources["consumer"].step
            or sources["producer"].step != receipt.get("producer_step")
            or sources["consumer"].step != receipt.get("consumer_step")
            or not set(receipt.get("directed") or ()).intersection(receipt.get(role) for role in roles)
            or ("boundary" in sources and not sources["producer"].step < sources["boundary"].step
                <= sources["consumer"].step)):
        graph["gaps"].append("reader_edge_unbound")
        return graph
    edge = {"from": sources["producer"].step, "to": sources["consumer"].step,
            "relation": receipt["relation"], "status": "source_bound_reader_finding",
            "state": receipt.get("state"), "finding": receipt.get("finding"),
            "sources": {role: asdict(ref) for role, ref in sources.items()}}
    graph["edges"].append(edge)
    graph["nodes"] = sorted(set(graph["nodes"]) | {value.step for value in sources.values()})
    graph["edits"].append({"op": "attach_reader_edge", "from": edge["from"], "to": edge["to"],
                           "relation": edge["relation"]})
    handoff = receipt.get("handoff") or {}
    boundary = {role: bind(history, windows, handoff.get(f"{role}_span"), handoff[f"{role}_quote"])
                if isinstance(handoff.get(f"{role}_quote"), str) else None
                for role in ("prior", "choice", "basis")}
    if (all(boundary.values()) and boundary["prior"].step == incumbent
            and boundary["choice"].step == alternative and boundary["basis"].step == edge["to"]
            and handoff.get("status") in ("preserved", "neutral_proposal", "reselected", "overwritten")):
        edge["handoff"] = {"status": handoff["status"],
                           "sources": {role: asdict(ref) for role, ref in boundary.items()}}
        graph["edits"].append({"op": "attach_handoff", "status": handoff["status"]})
    elif receipt.get("relation") == "own_decision":
        graph["gaps"].append("downstream_action_observed_prior_role_unresolved")
    # A single edge is a state transfer, not proof that either step explains the terminal failure.
    return graph


def record_verdict(graph, verdict, decision, native_status, failure_test=None):
    """Append a verdict; an earlier event or bound source is never deleted."""
    final_step = decision["step"]
    candidates = graph["candidate_steps"]
    incumbent = candidates["incumbent"]["event"]
    phase = "switch" if native_status == "committed" and final_step != incumbent else "retain"
    if failure_test is not None:
        graph["failure_test"] = failure_test
        graph["edits"].append({"op": "test_failure_field", "status": failure_test["status"]})
    verdict_state = verdict.get("incumbent_status", verdict.get("selected"))
    graph["edits"].append({"op": phase, "active_event": final_step, "native_status": native_status,
                           "judgment": verdict_state, "reason": verdict.get("reason")})
    graph["active_event"] = final_step
    return graph


def check_failure_field(history, windows, public_task, field):
    """Bind the requirement and actual output without verifying the model's causal claim."""
    if not isinstance(field, dict):
        return {"status": "unavailable"}
    requirement = field.get("requirement")
    quote = field.get("observed_quote")
    observation = bind(history, windows, field.get("observed_span"), quote) if isinstance(quote, str) else None
    fault = field.get("fault")
    role = field.get("incumbent_role")
    if (not isinstance(requirement, str) or not requirement.strip() or requirement not in public_task
            or not observation or not isinstance(fault, str) or not fault.strip()
            or role not in ("fault_remains", "valid_input", "separate_defect", "unclear")):
        return {"status": "unbound"}
    return {"status": "source_bound_proposition", "requirement": requirement, "observed": asdict(observation),
            "fault": fault, "incumbent_role": role}


def device_receipts(messages):
    """Join successful native tool results to the same actor's earlier call ID."""
    calls = {}
    used = set()
    for step, event in enumerate(messages):
        role = event["role"]
        if role in ("user", "assistant"):
            for call in event.get("tool_calls") or ():
                key = call["id"]
                calls[key] = (step, role, call) if key not in calls else None
        elif role == "tool" and not event.get("error"):
            key = event.get("id")
            issued = calls.get(key)
            if issued and key not in used and issued[1] == event.get("requestor"):
                used.add(key)
                yield issued[0], step, issued[2], event.get("content") or ""


def telecom_graph(messages):
    """A phone-side APN repair projection fed only by native receipts."""
    nodes, edits = {}, []
    pending = None
    last_movement = None
    retest = None

    def observe(node, state, requested, observed, quote):
        edits.append({"node": node, "prior": nodes.get(node, {}).get("state"), "state": state,
                      "request_step": requested, "receipt_step": observed, "quote": quote})
        nodes[node] = {"state": state, "receipt_step": observed}

    for req, step, call, text in device_receipts(messages):
        name, args = call["name"], call.get("arguments") or {}
        first = text.partition("\n")[0].strip()
        if name == "reset_apn_settings" and first == "APN settings will reset at reboot.":
            pending = step
            observe("apn_reset", "pending", req, step, first)
        elif name == "reboot_device" and pending is not None and first == "Resetting APN settings...":
            pending = None
            last_movement = step
            observe("apn_reset", "executed", req, step, first)
            if "mmsc" in nodes:
                observe("mmsc", "stale_after_apn_reset", req, step, first)
        elif name == "check_apn_settings":
            match = re.search(r"^MMSC URL \(for picture messages\):[ \t]*([^\r\n]+)", text, re.M)
            if match:
                value = match.group(1).strip()
                if value.lower() == "not set" or value.startswith(("https://", "http://")):
                    observe("mmsc", "missing" if value.lower() == "not set" else "configured",
                            req, step, match.group(0))
        elif name == "check_app_permissions" and args.get("app_name") == "messaging":
            prefix = "App 'messaging' has permission for:"
            if first.startswith(prefix):
                permissions = {p.strip() for p in first[len(prefix):].rstrip(".").split(",")}
                observe("sms_permission", "granted" if "sms" in permissions else "missing", req, step, first)
        elif (name == "grant_app_permission" and args.get("app_name") == "messaging"
              and args.get("permission") == "sms"
              and first == "Success. Permission 'sms' granted to app 'messaging'."):
            last_movement = step
            observe("sms_permission", "granted", req, step, first)
        elif name == "check_network_status":
            match = re.search(r"^Data Roaming Enabled: (Yes|No)\s*$", text, re.M)
            if match:
                observe("device_roaming", "enabled" if match[1] == "Yes" else "disabled",
                        req, step, match.group(0).rstrip())
        elif name == "toggle_roaming" and first in ("Data Roaming is now ON.", "Data Roaming is now OFF."):
            last_movement = step
            observe("device_roaming", "enabled" if first.endswith("ON.") else "disabled", req, step, first)
        elif name == "can_send_mms" and first in (
                "Your messaging app can send MMS messages.", "Your messaging app cannot send MMS messages."):
            retest = step, "passed" if " cannot " not in first else "failed"
            observe("mms_goal", retest[1], req, step, first)

    recent_test = retest and (last_movement is None or retest[0] > last_movement)
    if recent_test and retest[1] == "passed" and (pending is None or retest[0] > pending):
        decision = "stop"
    elif pending is not None:
        decision = "reboot"
    elif last_movement is not None and not recent_test:
        decision = "retest_mms"
    else:
        decision = "review_residual" if recent_test else "leave_to_legacy"
    return {"nodes": nodes, "edits": edits, "goal_retest_current": bool(recent_test), "decision": decision,
            "open_conditions": [key for key, item in nodes.items()
                                if key != "mms_goal" and item["state"] in
                                ("pending", "missing", "disabled", "stale_after_apn_reset")]}
