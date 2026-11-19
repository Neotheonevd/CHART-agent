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

def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def digest(value):
    return __import__('hashlib').sha256(canonical(value).encode('utf-8')).hexdigest()


class DryRunOnly(RuntimeError):
    pass


class UnknownResult(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def response_metadata(parsed, *, credential=None):
    """Keep documented receipt metadata without inferring absent provider data.

    Returned model labels/fingerprints are observations, not proof that a model
    alias maps to the same weights over time. Token details are not an invoice.
    See https://api-docs.deepseek.com/api/create-chat-completion/ .
    """
    if not isinstance(parsed, dict):
        return {'response_metadata_missing': True}
    metadata = {}
    for source, target in [('id', 'response_id'), ('model', 'response_model'),
                           ('system_fingerprint', 'system_fingerprint')]:
        value = parsed.get(source)
        if (isinstance(value, str) and 0 < len(value) <= 256 and
                not (credential and credential in value)):
            metadata[target] = value
    metadata['response_model_missing'] = 'response_model' not in metadata
    if type(parsed.get('created')) is int and parsed['created'] >= 0:
        metadata['response_created_unix'] = parsed['created']
    choices = parsed.get('choices')
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get('finish_reason')
        if isinstance(reason, str) and len(reason) <= 64 and not (credential and credential in reason):
            metadata['finish_reason'] = reason
    return metadata


def token_usage_details(usage):
    """Preserve numeric token breakdowns; missing cache fields stay missing."""
    selected, issues = {}, []
    fields = ('prompt_tokens', 'completion_tokens', 'total_tokens',
              'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens')
    for field in fields:
        if field not in usage:
            continue
        value = usage[field]
        if type(value) is int and value >= 0:
            selected[field] = value
        else:
            issues.append('invalid_' + field)
    for parent, allowed in [('prompt_tokens_details', ('cached_tokens',)),
                            ('completion_tokens_details', ('reasoning_tokens',))]:
        if parent not in usage:
            continue
        details = usage[parent]
        if not isinstance(details, dict):
            issues.append('invalid_' + parent)
            continue
        kept = {}
        for field in allowed:
            if field not in details:
                continue
            value = details[field]
            if type(value) is int and value >= 0:
                kept[field] = value
            else:
                issues.append('invalid_' + parent + '.' + field)
        selected[parent] = kept
    if all(k in selected for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')):
        if selected['prompt_tokens'] + selected['completion_tokens'] != selected['total_tokens']:
            issues.append('token_total_mismatch')
    if all(k in selected for k in ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens', 'prompt_tokens')):
        if selected['prompt_cache_hit_tokens'] + selected['prompt_cache_miss_tokens'] != selected['prompt_tokens']:
            issues.append('cache_token_total_mismatch')
    cached = selected.get('prompt_tokens_details', {}).get('cached_tokens')
    if cached is not None and 'prompt_cache_hit_tokens' in selected and cached != selected['prompt_cache_hit_tokens']:
        issues.append('cached_token_alias_mismatch')
    return selected, issues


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
    response_mode: str = 'native_message'
    retain_response_body: bool = False
    omit_temperature: bool = False


class HTTPDiagnosisProvider:
    kind = "openai_compatible_http"

    def __init__(self, config: HTTPConfig = HTTPConfig()):
        self.config = config
        if config.response_mode not in {'json_object','plain_text','native_message'}:
            raise ValueError('Unsupported response mode')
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
        self.rejected_unmetered_reserved_tokens = 0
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
        if self.config.response_mode=='native_message':
            return self.prepare_native(request)
        messages = request["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("Provide nonempty chat messages")
        for message in messages:
            if set(message) != {"role", "content"} or message["role"] not in {"system", "user", "assistant"}:
                raise ValueError("Only plain text chat messages are allowed")
            if not isinstance(message["content"], str):
                raise ValueError("Message content must be text")
        if self.config.response_mode == 'json_object' and not any('json' in message['content'].lower() for message in messages):
            raise ValueError('JSON output protocol requires json in the prompt; request was not sent')
        body = {"model": self.config.model, "messages": messages, "max_tokens": self.config.max_output_tokens,
                "stream": False}
        if self.config.response_mode == 'json_object':
            body.update(temperature=0,response_format={"type":"json_object"})
        if self.config.omit_temperature:
            body.pop('temperature',None)
        if self.config.deepseek_thinking_disabled:
            body["thinking"] = {"type": "disabled"}
        # Conservative byte-level input reservation plus framing allowance.
        # This is a budgeting estimate, not the provider's tokenizer guarantee.
        reservation = len(canonical(messages).encode("utf-8")) + 256 + self.config.max_output_tokens
        return body, reservation

    def prepare_native(self,request):
        if set(request)-{'messages','tools','tool_choice','audit_role','response_format'}:raise ValueError('Unknown native request field')
        messages=request.get('messages')
        if not isinstance(messages,list) or not messages:raise ValueError('Nonempty native history required')
        pending=set();seen=set()
        for message in messages:
            if not isinstance(message,dict) or message.get('role') not in ('system','user','assistant','tool'):raise ValueError('Invalid native message')
            role=message['role'];content=message.get('content')
            if role=='tool':
                if set(message)!={'role','content','tool_call_id'} or not isinstance(content,str):raise ValueError('Invalid tool response')
                if message['tool_call_id'] not in pending:raise ValueError('Unmatched/duplicate tool result')
                pending.remove(message['tool_call_id']);continue
            if pending:raise ValueError('Missing tool response before next participant')
            if role in ('system','user'):
                if set(message)!={'role','content'} or not isinstance(content,str):raise ValueError('Invalid text message')
            else:
                if set(message)-{'role','content','tool_calls'}:raise ValueError('Unknown assistant field')
                calls=message.get('tool_calls') or []
                if not isinstance(calls,list) or (not calls and (not isinstance(content,str) or not content.strip())):raise ValueError('Empty assistant message')
                if content is not None and not isinstance(content,str):raise ValueError('Invalid assistant content')
                for call in calls:
                    if not isinstance(call,dict) or set(call)!={'id','type','function'} or call['type']!='function':raise ValueError('Invalid function call')
                    key=call['id'];fn=call['function']
                    if not isinstance(key,str) or not key or key in pending:raise ValueError('Duplicate/invalid call ID')
                    if not isinstance(fn,dict) or set(fn)!={'name','arguments'} or not isinstance(fn['name'],str) or not isinstance(fn['arguments'],str):raise ValueError('Invalid function fields')
                    if not isinstance(json.loads(fn['arguments']),dict):raise ValueError('Arguments must be JSON object')
                    pending.add(key);seen.add(key)
        if pending:raise ValueError('Unresolved tool calls at request boundary')
        tools=request.get('tools') or []
        if not isinstance(tools,list):raise ValueError('Invalid tool schema list')
        names=set()
        for tool in tools:
            if not isinstance(tool,dict) or tool.get('type')!='function' or not isinstance(tool.get('function'),dict):raise ValueError('Only local function schemas permitted')
            name=tool['function'].get('name')
            if not isinstance(name,str) or not name or name in names:raise ValueError('Duplicate tool name')
            names.add(name)
        body=dict(model=self.config.model,messages=messages,max_tokens=self.config.max_output_tokens,stream=False,
            temperature=0,thinking={'type':'disabled'})
        if tools:body.update(tools=tools,tool_choice=request.get('tool_choice') or 'auto')
        if request.get('response_format') is not None:
            if tools or request['response_format']!={'type':'json_object'}:raise ValueError('JSON format is reserved for the tool-free evaluator')
            body['response_format']=request['response_format']
        if self.config.omit_temperature:body.pop('temperature',None)
        # Native schemas can be larger than the policy. Include them in the
        # conservative reservation; never budget only the message text.
        reservation=len(canonical(body).encode('utf-8'))+256+self.config.max_output_tokens
        return body,reservation

    def generate(self, request: dict) -> dict:
        body, reservation = self.prepare(request)
        receipt = {"request_hash": digest(body), "session_request_hash": request.get("request_hash"),
                   "model": self.config.model, "requested_model": self.config.model,
                   "reserved_tokens": reservation,
                   "dry_run": self.config.dry_run, "automatic_retry": False,
                   "response_mode": self.config.response_mode}
        if request.get('audit_role') is not None:receipt['audit_role']=request['audit_role']
        if self.config.dry_run:
            receipt["status"] = "DRY_RUN_NOT_SENT"
            self.receipts.append(receipt)
            raise DryRunOnly("Dry run prepared a request; no network request was sent")
        if self.blocked_unknown:
            raise UnknownResult("Prior UNKNOWN request blocks new calls; no automatic retry")
        if self.calls >= self.config.max_calls:
            raise BudgetExceeded("Call budget exhausted")
        if self.used_tokens + self.unknown_reserved_tokens + self.rejected_unmetered_reserved_tokens + reservation > self.config.max_total_tokens:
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
                status = getattr(response, 'status', None)
                if type(status) is int:
                    receipt['http_status'] = status
                raw = response.read()
            receipt["response_sha256"] = __import__("hashlib").sha256(raw).hexdigest()
            if self.config.retain_response_body and self.journal_path is not None:
                if key.encode('utf-8') in raw:
                    receipt['wire_response_not_retained']='credential echoed by server'
                else:
                    path=self.journal_path.with_name('WIRE_RESPONSE_'+str(self.calls)+'.json')
                    with path.open('xb') as stream:
                        stream.write(raw);stream.flush();os.fsync(stream.fileno())
                    receipt['wire_response_file']=path.name
            parsed = json.loads(raw.decode("utf-8"))
            receipt.update(response_metadata(parsed, credential=key))
            usage = parsed.get("usage", {})
            total = usage.get("total_tokens")
            if type(total) is not int or total < 0:
                raise ValueError("Missing or invalid usage; retain reservation")
            self.unknown_reserved_tokens -= reservation
            self.used_tokens += total
            details, usage_issues = token_usage_details(usage)
            receipt.update(status="COMPLETE", usage=details, usage_detail_issues=usage_issues,
                           finished_unix=time.time())
            if total > reservation or self.used_tokens > self.config.max_total_tokens:
                self.blocked_unknown = True
                receipt["budget_overrun"] = True
                raise BudgetExceeded("Provider usage exceeded reserved budget; subsequent calls blocked")
            if self.config.response_mode=='native_message':
                if receipt.get('wire_response_not_retained')=='credential echoed by server':
                    raise ValueError('Credential echoed; do not expose response')
                result=parsed['choices'][0]['message']
                if not isinstance(result,dict) or result.get('role')!='assistant':raise ValueError('Invalid native model response')
                if not (isinstance(result.get('content'),str) and result['content'].strip()) and not result.get('tool_calls'):
                    raise ValueError('Blank native response')
                receipt['parsed_response_hash']=digest(result)
                return result
            content = parsed["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Blank model JSON output; complete request is not retried")
            result = {'text':content.strip()} if self.config.response_mode == 'plain_text' else json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("Model JSON must be an object")
            receipt["parsed_response_hash"] = digest(result)
            return result
        except Exception as exc:
            if isinstance(exc,urllib.error.HTTPError):
                receipt['http_status']=exc.code
                # A completed explicit input-limit rejection is distinct from
                # an uncertain dispatched inference. Never fabricate usage or
                # declare it free: retain its reservation as unmetered budget.
                # Authentication, rate-limit, server errors and unreadable
                # response bodies still take the conservative UNKNOWN route.
                try:
                    error_bytes=exc.read(1000000)
                    safe_error=key.encode('utf-8') not in error_bytes
                    error_body=json.loads(error_bytes.decode('utf-8'))
                    error_obj=error_body.get('error',{})
                    error_message=error_obj.get('message','') if isinstance(error_obj,dict) else ''
                    lowered=error_message.lower() if isinstance(error_message,str) else ''
                    known_limit=(exc.code==400 and 'context' in lowered and any(s in lowered for s in ('exceed','maximum','too long','length')))
                    known_limit=known_limit or (exc.code==413 and isinstance(error_body,dict))
                    if known_limit and safe_error and receipt['status']=='IN_FLIGHT':
                        receipt.update(status='REJECTED_INPUT_LIMIT',finished_unix=time.time(),usage=None,
                            error_type='HTTPError',rejection_sha256=__import__('hashlib').sha256(error_bytes).hexdigest(),
                            billing_status='unreported; reservation retained, not asserted zero cost')
                        self.unknown_reserved_tokens-=reservation
                        self.rejected_unmetered_reserved_tokens+=reservation
                        if self.journal_path is not None:
                            error_path=self.journal_path.with_name('REJECTED_RESPONSE_'+str(self.calls)+'.json')
                            with error_path.open('xb') as stream:stream.write(error_bytes);stream.flush();os.fsync(stream.fileno())
                            receipt['rejection_file']=error_path.name
                        raise ValueError('Known input-limit rejection; no retry')
                except ValueError:
                    if receipt['status']=='REJECTED_INPUT_LIMIT':raise
                except Exception:
                    pass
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
                "rejected_unmetered_reserved_tokens": self.rejected_unmetered_reserved_tokens,
                "blocked_unknown": self.blocked_unknown, "receipts": self.receipts}
