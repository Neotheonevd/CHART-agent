"""Adapt an audited DeepSeek provider to a durable, replayable sequence of per-case wire slots."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .who_model_io import NATIVE, PLAIN, UnresolvedExchange, canonical, digest


class ActiveSlot(Exception):
    pass


@contextmanager
def locked(folder):
    """The operating system releases the lock after process death. Never infer ownership from a path."""
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.seek(0,os.SEEK_END)==0:
                handle.write(b"0");handle.flush()
            handle.seek(0)
            take=lambda:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            release=lambda:msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            take=lambda:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=lambda:fcntl.flock(handle,fcntl.LOCK_UN)
        try:
            take()
        except OSError as exc:
            raise ActiveSlot("Another worker owns this case or request slot") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
            release()


def bind_file(path, value):
    """Called under the slot lock. A surviving binding cannot be repurposed for a changed request."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != value:
            raise UnresolvedExchange("Existing run or slot has a different binding")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as pending:
        temp=Path(pending.name)
        try:
            pending.write(canonical(value).encode("utf8"));pending.flush();os.fsync(pending.fileno())
        except BaseException:
            pending.close();temp.unlink(missing_ok=True);raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


class AuditedExchange:
    def __init__(self, folder, library, api_key_env="DEEPSEEK_API_KEY", timeout=45):
        self.folder=Path(folder)
        self.library=library
        self.key_env=api_key_env
        self.timeout=timeout
        self.reused=0
        self.submitted=0

    def bind(self, metadata):
        with locked(self.folder):
            bind_file(self.folder/"CASE.json",metadata)

    def existing(self, journal, req):
        ledger=json.loads(journal.read_text(encoding="utf8"))
        if ledger.get("unknown_reserved_tokens") or ledger.get("blocked_unknown"):
            raise UnresolvedExchange("Previous transaction needs provider reconciliation")
        rows=ledger.get("receipts")
        if ledger.get("calls")==0 and rows==[] and ledger.get("used_tokens")==0:
            # The provider persisted no in-flight reservation and the previous process released its lock.
            if any(journal.parent.glob("WIRE_RESPONSE_*.json")):
                raise UnresolvedExchange("Unused journal conflicts with an existing provider return")
            return None
        if ledger.get("calls")!=1 or not isinstance(rows,list) or len(rows)!=1:
            raise UnresolvedExchange("Expected a single wire receipt")
        row=rows[0]
        if (row.get("status")!="COMPLETE" or row.get("request_hash")!=req.key or row.get("reserved_tokens")!=req.reserve
                or row.get("http_status")!=200 or row.get("dry_run") is not False or row.get("automatic_retry") is not False
                or row.get("budget_overrun") or not row.get("wire_response_file")):
            raise UnresolvedExchange("Existing provider receipt is incomplete or incompatible")
        file=(journal.parent/row["wire_response_file"]).resolve()
        if not file.is_relative_to(journal.parent.resolve()):
            raise UnresolvedExchange("Response path leaves its request journal")
        raw=file.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row.get("response_sha256"):
            raise UnresolvedExchange("Provider return differs from its receipt")
        wire=json.loads(raw)
        if (not wire.get("id") or wire["id"]!=row.get("response_id") or wire.get("model")!=row.get("response_model")
                or wire.get("model")!=req.body["model"] or wire.get("system_fingerprint")!=row.get("system_fingerprint")):
            raise UnresolvedExchange("Response identity differs from its receipt")
        total=wire.get("usage",{}).get("total_tokens")
        if type(total) is not int or not 0<=total<=req.reserve or total!=ledger["used_tokens"] or total!=row.get("usage",{}).get("total_tokens"):
            raise UnresolvedExchange("Usage differs from the saved reservation or receipt")
        return raw

    def __call__(self, ordinal, req):
        slot=self.folder/f"slot_{ordinal:02d}"
        request={"messages":req.body["messages"]}
        with locked(slot):
            bind_file(slot/"BINDING.json",dict(stage=req.stage,key=req.key,reserve=req.reserve))
            bind_file(slot/"REQUEST.json",request)
            # An interrupted preparation may leave a directory without a journal. An actual dispatch always
            # starts with an on-disk IN_FLIGHT reservation, which is never automatically retried.
            attempts=sorted(p for p in slot.glob("attempt_*") if p.is_dir())
            completed=[]
            for attempt in attempts:
                journal=attempt/"api.json"
                if journal.exists():
                    raw=self.existing(journal,req)
                    if raw is not None:
                        completed.append(raw)
                elif any(attempt.iterdir()):
                    raise UnresolvedExchange("Unjournaled files in a prior dispatch directory")
            if completed:
                if len(completed)!=1:
                    raise UnresolvedExchange("More than one physical response for one durable slot")
                self.reused+=1
                return completed[0]
            attempt=slot/f"attempt_{len(attempts):04d}"
            attempt.mkdir(exist_ok=False)
            journal=attempt/"api.json"
            config=self.library.HTTPConfig(model=req.body["model"],api_key_env=self.key_env,dry_run=False,
                    max_calls=1,max_total_tokens=req.reserve,max_output_tokens=req.body["max_tokens"],
                    timeout_seconds=self.timeout,journal_path=str(journal),retain_response_body=True,
                    response_mode="plain_text" if req.stage in PLAIN else "json_object",omit_temperature=req.stage not in NATIVE)
            provider=self.library.HTTPDiagnosisProvider(config)
            actual,reserve=provider.prepare(request)
            if actual!=req.body or reserve!=req.reserve or digest(actual)!=req.key:
                raise ValueError("Audited provider would send a different request")
            try:
                provider.generate(request)
            except Exception:
                # Completed, billed but invalid model content still belongs to the policy (including truncated seeds).
                # An unknown outcome or a pre-dispatch configuration error propagates without a second attempt.
                raw=self.existing(journal,req)
                if raw is None:
                    raise
            else:
                raw=self.existing(journal,req)
            if raw is None:
                raise UnresolvedExchange("Provider returned without a completed receipt")
            self.submitted+=1
            return raw
