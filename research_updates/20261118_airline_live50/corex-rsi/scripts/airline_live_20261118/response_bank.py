"""Share only identical consecutive provider inputs within one native task and trial."""

from collections import Counter
from copy import deepcopy
import json

from agent_policy import MODEL, native


CALL_CAP = {"agent": 64, "user": 64, "judge": 2}
TOKEN_CAP = 1_500_000
MAX_OUTPUT = 2048


def request_for(model, messages, tools, tool_choice, options):
    role = options["audit_role"]
    if (model != MODEL or role not in CALL_CAP or options.get("temperature", 0) != 0
            or options.get("num_retries", 0) not in (None, 0)
            or set(options) - {"audit_role", "temperature", "seed", "num_retries"}):
        raise ValueError("Unregistered provider options")
    req = {"messages": native.wire_messages(messages), "audit_role": role}
    if tools:
        req["tools"] = [deepcopy(t.openai_schema) for t in tools]
    if tool_choice is not None:
        req["tool_choice"] = tool_choice
    if role == "judge":
        req["response_format"] = {"type": "json_object"}
    return req


class IncompleteReceipt(Exception):
    """An existing request cannot safely be redelivered."""


class MatchedCap(Exception):
    pass


class Bank:
    def __init__(self, task_folder, live, preceding=()):
        self.folder = task_folder / "bank"
        self.live = live
        self.prepare = native.HTTPDiagnosisProvider(native.HTTPConfig(
            response_mode="native_message", max_output_tokens=MAX_OUTPUT)).prepare
        self.chain = "initial"
        self.sequence = []
        self.roles = Counter()
        self.tokens = 0
        for call in preceding:
            expected_slot = native.digest([self.chain, call["role"], call["body"]])
            if expected_slot != call["slot"]:
                raise IncompleteReceipt("Invalid sealed conversation chain")
            self.chain = native.digest([expected_slot, call["response"]])
            self.roles[call["role"]] += 1
            self.tokens += call["tokens"]
            self.sequence.append(call)

    def generate(self, model, messages, tools=None, tool_choice=None, **options):
        req = request_for(model, messages, tools, tool_choice, options)
        body, reserve = self.prepare(req)
        role = req["audit_role"]
        if self.roles[role] >= CALL_CAP[role] or self.tokens + reserve > TOKEN_CAP:
            raise MatchedCap(role)
        body_sha = native.digest(body)
        slot_key = native.digest([self.chain, role, body_sha])
        slot = self.folder / slot_key
        if not slot.exists():
            if not self.live:
                raise IncompleteReceipt("Missing frozen provider return")
            slot.mkdir(parents=True, exist_ok=False)
            bridge = native.NativeBridge(slot, max_calls=1, max_total_tokens=TOKEN_CAP - self.tokens,
                                         max_output_tokens=MAX_OUTPUT)
            bridge.generate(model, messages, tools=tools, tool_choice=tool_choice, **options)

        part = slot / "calls" / ("call_0001_" + role)
        if not (part / "NATIVE_MESSAGE.json").is_file():
            raise IncompleteReceipt(f"Incomplete existing slot {slot_key}")
        ledger = native.load(slot / "api.json")
        receipt, = ledger["receipts"]
        if (receipt["status"] != "COMPLETE" or ledger["unknown_reserved_tokens"] or
                receipt["request_hash"] != body_sha or receipt["reserved_tokens"] != reserve or
                receipt["audit_role"] != role or native.load(part / "REQUEST.json") != req):
            raise IncompleteReceipt("Provider request or status mismatch")
        wire = slot / receipt["wire_response_file"]
        envelope = json.loads(wire.read_bytes())
        raw = envelope["choices"][0]["message"]
        saved = native.load(part / "NATIVE_MESSAGE.json")
        if (native.sha(wire) != receipt["response_sha256"] or native.digest(raw) != receipt["parsed_response_hash"]
                or raw != native.load(part / "RESULT.json") or saved["raw_data"]["message"] != raw
                or receipt["usage"]["total_tokens"] != envelope["usage"]["total_tokens"]
                or saved["usage"] != receipt["usage"]):
            raise IncompleteReceipt("Provider response or usage mismatch")
        # Verify the native decoder's actionable fields as well as its copy of the wire message.
        parsed_calls = [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"]))
                        for c in raw.get("tool_calls") or []]
        if (saved["content"] != raw.get("content") or
                [(c["id"], c["name"], c["arguments"]) for c in saved["tool_calls"] or []] != parsed_calls):
            raise IncompleteReceipt("Actionable response differs from original provider message")
        self.chain = native.digest([slot_key, receipt["response_sha256"]])
        self.roles[role] += 1
        self.tokens += receipt["usage"]["total_tokens"]
        self.sequence.append({"slot": slot_key, "role": role, "body": body_sha,
                              "response": receipt["response_sha256"], "tokens": receipt["usage"]["total_tokens"]})
        return native.N.messages.AssistantMessage.model_validate(saved)
