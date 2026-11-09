"""Opt-in OpenAI-compatible Chat Completions transport; default dry run.

DeepSeek protocol references verified 2026-11-03:
https://api-docs.deepseek.com/api/create-chat-completion/
https://api-docs.deepseek.com/guides/json_mode/
No automatic retry. Keys are read only for explicitly enabled real calls and
are never added to request receipts. UNKNOWN outcomes retain reserved budget.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

try:
    from .corex_runtime import canonical, digest
except ImportError:
    from corex_runtime import canonical, digest


class DryRunOnly(RuntimeError):
    pass


class UnknownResult(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class HTTPConfig:
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    api_key_env: str = "DEEPSEEK_API_KEY"
    dry_run: bool = True
    max_calls: int = 0
    max_total_tokens: int = 0
    max_output_tokens: int = 1024
    timeout_seconds: int = 45
    deepseek_thinking_disabled: bool = True
    journal_path: str | None = None


class HTTPDiagnosisProvider:
    kind = "openai_compatible_http"

    def __init__(self, config: HTTPConfig = HTTPConfig()):
        self.config = config
        parsed = urllib.parse.urlsplit(config.base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Use a credential-free HTTPS API base URL")
        if type(config.max_output_tokens) is not int or config.max_output_tokens <= 0:
            raise ValueError("Positive max_output_tokens required")
        if type(config.timeout_seconds) is not int or config.timeout_seconds <= 0:
            raise ValueError("Positive integer timeout_seconds required")
        if not config.dry_run and (type(config.max_calls) is not int or config.max_calls <= 0 or
                                   type(config.max_total_tokens) is not int or config.max_total_tokens <= 0):
            raise ValueError("Real calls require explicit positive call and total-token budgets")
        self.calls = 0
        self.used_tokens = 0
        self.unknown_reserved_tokens = 0
        self.receipts: list[dict] = []
        self.blocked_unknown = False
        self.journal_path = Path(config.journal_path) if config.journal_path else None
        if not config.dry_run:
            if self.journal_path is None:
                raise ValueError("Real calls require a new durable journal_path")
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive new journal: reusing a run directory must never silently
            # reset call counters or duplicate a previous paid request.
            with self.journal_path.open("x", encoding="utf-8") as stream:
                json.dump(self.accounting(), stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())

    def _persist(self):
        if self.journal_path is None or self.config.dry_run:
            return
        temporary = self.journal_path.with_name(self.journal_path.name + ".pending")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.accounting(), stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.journal_path)

    def prepare(self, request: dict) -> tuple[dict, int]:
        messages = request["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("Provide nonempty chat messages")
        for message in messages:
            if set(message) != {"role", "content"} or message["role"] not in {"system", "user", "assistant"}:
                raise ValueError("Only plain text chat messages are allowed")
            if not isinstance(message["content"], str):
                raise ValueError("Message content must be text")
        if not any('json' in message['content'].lower() for message in messages):
            raise ValueError('JSON output protocol requires json in the prompt; request was not sent')
        body = {"model": self.config.model, "messages": messages, "max_tokens": self.config.max_output_tokens,
                "temperature": 0, "stream": False, "response_format": {"type": "json_object"}}
        if self.config.deepseek_thinking_disabled:
            body["thinking"] = {"type": "disabled"}
        # Conservative byte-level input reservation plus framing allowance.
        # This is a budgeting estimate, not the provider's tokenizer guarantee.
        reservation = len(canonical(messages).encode("utf-8")) + 256 + self.config.max_output_tokens
        return body, reservation

    def generate(self, request: dict) -> dict:
        body, reservation = self.prepare(request)
        receipt = {"request_hash": digest(body), "session_request_hash": request.get("request_hash"),
                   "model": self.config.model, "reserved_tokens": reservation,
                   "dry_run": self.config.dry_run, "automatic_retry": False}
        if self.config.dry_run:
            receipt["status"] = "DRY_RUN_NOT_SENT"
            self.receipts.append(receipt)
            raise DryRunOnly("Dry run prepared a request; no network request was sent")
        if self.blocked_unknown:
            raise UnknownResult("Prior UNKNOWN request blocks new calls; no automatic retry")
        if self.calls >= self.config.max_calls:
            raise BudgetExceeded("Call budget exhausted")
        if self.used_tokens + self.unknown_reserved_tokens + reservation > self.config.max_total_tokens:
            raise BudgetExceeded("Insufficient total-token reservation")
        key = os.environ.get(self.config.api_key_env)
        if not key:
            raise ValueError("Configured API-key environment variable is missing")
        self.calls += 1
        self.unknown_reserved_tokens += reservation
        receipt.update(call_index=self.calls, status="IN_FLIGHT", started_unix=time.time())
        self.receipts.append(receipt)
        # Persist reservation before dispatch; a crash leaves IN_FLIGHT, never
        # an apparently unspent budget. Existing journals cannot be auto-resumed.
        self._persist()
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        outbound = urllib.request.Request(endpoint, data=canonical(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")
        try:
            with urllib.request.urlopen(outbound, timeout=self.config.timeout_seconds) as response:
                raw = response.read()
            receipt["response_sha256"] = __import__("hashlib").sha256(raw).hexdigest()
            parsed = json.loads(raw.decode("utf-8"))
            usage = parsed.get("usage", {})
            total = usage.get("total_tokens")
            if type(total) is not int or total < 0:
                raise ValueError("Missing or invalid usage; retain reservation")
            self.unknown_reserved_tokens -= reservation
            self.used_tokens += total
            receipt.update(status="COMPLETE", usage={k: usage[k] for k in
                           ("prompt_tokens", "completion_tokens", "total_tokens") if k in usage},
                           finished_unix=time.time())
            if total > reservation or self.used_tokens > self.config.max_total_tokens:
                self.blocked_unknown = True
                receipt["budget_overrun"] = True
                raise BudgetExceeded("Provider usage exceeded reserved budget; subsequent calls blocked")
            content = parsed["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Blank model JSON output; complete request is not retried")
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("Model JSON must be an object")
            receipt["parsed_response_hash"] = digest(result)
            return result
        except Exception as exc:
            if isinstance(exc,urllib.error.HTTPError):
                receipt['http_status']=exc.code
            if isinstance(exc,urllib.error.URLError):
                reason=exc.reason
                receipt['transport_reason_type']=type(reason).__name__
                code=getattr(reason,'errno',None)
                if type(code) is int:receipt['transport_errno']=code
            if receipt["status"] == "IN_FLIGHT":
                receipt.update(status="UNKNOWN", error_type=type(exc).__name__, finished_unix=time.time())
                self.blocked_unknown = True
                # No exception text: it could contain endpoint/provider secrets.
                raise UnknownResult("Model request outcome UNKNOWN; reservation retained and retries blocked") from None
            receipt["output_valid"] = False
            receipt["error_type"] = type(exc).__name__
            raise
        finally:
            self._persist()

    def accounting(self) -> dict:
        return {"calls": self.calls, "used_tokens": self.used_tokens,
                "unknown_reserved_tokens": self.unknown_reserved_tokens,
                "blocked_unknown": self.blocked_unknown, "receipts": self.receipts}
