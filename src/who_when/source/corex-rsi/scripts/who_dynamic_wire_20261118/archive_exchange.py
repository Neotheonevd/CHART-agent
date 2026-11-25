"""Find an original provider return only by its complete wire request. No per-case prediction input."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import retained_entry as engine

b,io=engine.b,engine.io


class MissingRequest(Exception):
    def __init__(self,request):
        self.key=request.key
        self.stage=request.stage
        super().__init__(f"No uniquely observed archived return for {request.stage} {request.key}")


class Sources:
    def __init__(self):
        records=b.B.Archive()
        journals={Path(row["journal"]) for row in records.seeds.values()}
        for _,(folder,arm) in b.B.CONTROLS.items():
            for (_,variant,_),rec in records.slots[folder].items():
                if variant==arm:
                    journals.add(Path(rec["origin"])/"api.json")
        for root in b.nom.SOURCE.values():
            for row in b.load(root/"COHORT.json"):
                folder=root/row["case"]
                cached=folder/"CACHE.json"
                journals.add(Path(b.load(cached)["source"]) if cached.exists() else folder/"api.json")
        self.index=defaultdict(dict)
        self.cache={}
        self.journal_count=len(journals)
        for f in sorted(journals):
            if not f.resolve().is_relative_to(b.B.ARCHIVE.resolve()/"runs"):
                raise ValueError("Wire source leaves the named research archive")
            ledger=b.load(f)
            if ledger.get("calls")!=1 or ledger.get("unknown_reserved_tokens") or len(ledger.get("receipts",[]))!=1:
                raise ValueError("Incomplete source ledger")
            rec,=ledger["receipts"]
            if (rec["status"]!="COMPLETE" or rec.get("budget_overrun") or rec.get("dry_run") or rec.get("automatic_retry")
                    or rec.get("http_status")!=200 or ledger["used_tokens"]!=rec["usage"]["total_tokens"]):
                raise ValueError("Ineligible source receipt")
            self.index[rec["request_hash"]][rec["response_sha256"]]=(f.parent,rec)

    def body(self,req):
        candidates=self.index.get(req.key,{})
        if len(candidates)!=1:
            raise MissingRequest(req)
        if req.key not in self.cache:
            wire_sha,(origin,receipt)=next(iter(candidates.items()))
            original=io.Request.build(req.stage,b.load(origin/"REQUEST.json"))
            if (original.body!=req.body or original.reserve!=receipt["reserved_tokens"] or req.reserve!=original.reserve
                    or original.key!=receipt["request_hash"]):
                raise ValueError("Archived request reconstruction differs")
            path=(origin/receipt["wire_response_file"]).resolve()
            if not path.is_relative_to(origin.resolve()):
                raise ValueError("Response path leaves its request directory")
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=wire_sha:
                raise ValueError("Archived wire bytes differ")
            wire=json.loads(raw)
            if (not wire.get("id") or wire["id"]!=receipt["response_id"] or wire["model"]!=receipt["response_model"]
                    or wire["model"]!=req.body["model"] or wire.get("system_fingerprint")!=receipt.get("system_fingerprint")
                    or wire["usage"]!=receipt["usage"]):
                raise ValueError("Archived provider metadata differs")
            self.cache[req.key]=raw
        return self.cache[req.key]

    def __call__(self,ordinal,req):
        return self.body(req)
