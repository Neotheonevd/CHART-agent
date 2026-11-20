"""Reserve both calls and tokens across cases before a physical exchange."""
from contextlib import contextmanager
import hashlib
import json
import sqlite3

from . import who_model_io as io


class CohortLedger:
    def __init__(self,path,calls,tokens,binding):
        if type(calls) is not int or type(tokens) is not int or min(calls,tokens)<0:
            raise ValueError("Nonnegative integer cohort limits are required")
        self.calls,self.tokens=calls,tokens
        self.db=sqlite3.connect(path,isolation_level=None,timeout=15)
        self.db.row_factory=sqlite3.Row
        with self.transaction():
            self.db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)")
            self.db.execute("""CREATE TABLE IF NOT EXISTS slots(
                case_key TEXT NOT NULL, ordinal INTEGER NOT NULL, stage TEXT NOT NULL, key TEXT NOT NULL,
                reserve INTEGER NOT NULL, status TEXT NOT NULL, tokens INTEGER, raw BLOB, checksum TEXT,
                PRIMARY KEY(case_key,ordinal), UNIQUE(case_key,stage))""")
            signature=io.canonical(dict(calls=calls,tokens=tokens,binding=binding))
            self.db.execute("INSERT OR IGNORE INTO config VALUES (1,?)",(signature,))
            if self.db.execute("SELECT value FROM config").fetchone()[0]!=signature:
                raise ValueError("Different cohort, algorithm, or resource cap for this ledger")

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    def close(self):
        self.db.close()

    def totals(self):
        row=self.db.execute("""SELECT COUNT(*), COALESCE(SUM(tokens),0),
            COALESCE(SUM(CASE WHEN status IN ('reserved','unknown') THEN reserve ELSE 0 END),0),
            COALESCE(SUM(CASE WHEN status IN ('unknown','overrun') THEN 1 ELSE 0 END),0) FROM slots""").fetchone()
        return dict(calls=row[0],tokens=row[1],reserved=row[2],blocked=row[3])

    def inspect(self,case,ordinal,req):
        slot=self.db.execute("SELECT stage,key,reserve,status,tokens,checksum FROM slots WHERE case_key=? AND ordinal=?",
                             (case,ordinal)).fetchone()
        if slot:
            if (slot["key"],slot["stage"],slot["reserve"])!=(req.key,req.stage,req.reserve):
                raise io.UnresolvedExchange("A case slot is bound to a different request")
            if slot["status"]!="complete":
                raise io.UnresolvedExchange("An earlier dispatch has no verified completion")
            return "cached"
        siblings=self.db.execute("SELECT stage,status,tokens FROM slots WHERE case_key=? ORDER BY ordinal",(case,)).fetchall()
        if (len(siblings)!=ordinal or (ordinal==0)!=(req.stage=="seed") or any(s["stage"]==req.stage for s in siblings)
                or any(s["status"]!="complete" for s in siblings)):
            raise io.UnresolvedExchange("A case cannot skip or repurpose a slot")
        if ordinal>io.POST_CALLS or (ordinal and sum(s["tokens"] for s in siblings[1:])+req.reserve>io.POST_TOKENS):
            return "case_cap"
        totals=self.totals()
        if totals["blocked"]:
            raise io.UnresolvedExchange("Cohort has an unknown charge or an overrun")
        if totals["calls"]>=self.calls:
            return "call_cap"
        if totals["tokens"]+totals["reserved"]+req.reserve>self.tokens:
            return "token_cap"
        return "new"

    def accept(self,case,ordinal,req,raw):
        try:
            wire=json.loads(raw)
            used=wire["usage"]["total_tokens"]
            valid=(type(used) is int and used>=0 and wire["model"]==req.body["model"]
                   and isinstance(wire["id"],str) and wire["id"].strip()
                   and isinstance(wire["choices"][0]["message"]["content"],str))
            if not valid or not isinstance(raw,bytes):
                raise ValueError("Invalid response")
        except (KeyError,ValueError,TypeError,IndexError) as exc:
            raise io.UnresolvedExchange("Unverifiable provider envelope") from exc
        status="overrun" if used>req.reserve else "complete"
        with self.transaction():
            changed=self.db.execute("""UPDATE slots SET status=?,tokens=?,raw=?,checksum=? WHERE case_key=? AND ordinal=?
                AND key=? AND stage=? AND reserve=? AND status IN ('reserved','unknown')""",
                (status,used,raw,hashlib.sha256(raw).hexdigest(),case,ordinal,req.key,req.stage,req.reserve)).rowcount
            if changed!=1:
                raise io.UnresolvedExchange("No matching open reservation to settle")
        if status=="overrun":
            raise io.UnresolvedExchange("Reported provider usage exceeded its reservation")

    def request(self,case,ordinal,req,exchange):
        with self.transaction():
            disposition=self.inspect(case,ordinal,req)
            if disposition=="cached":
                slot=self.db.execute("SELECT raw,checksum FROM slots WHERE case_key=? AND ordinal=?",(case,ordinal)).fetchone()
                if hashlib.sha256(slot["raw"]).hexdigest()!=slot["checksum"]:
                    raise io.UnresolvedExchange("Stored response differs from its ledger")
                return slot["raw"]
            if disposition!="new":
                raise io.BudgetStop(disposition)
            self.db.execute("INSERT INTO slots(case_key,ordinal,stage,key,reserve,status) VALUES(?,?,?,?,?,'reserved')",
                            (case,ordinal,req.stage,req.key,req.reserve))
        try:
            raw=exchange(ordinal,req)
            self.accept(case,ordinal,req,raw)
            return raw
        except BaseException as exc:
            with self.transaction():
                self.db.execute("UPDATE slots SET status='unknown' WHERE case_key=? AND ordinal=? AND status='reserved'",(case,ordinal))
            if isinstance(exc,io.BudgetStop):
                raise io.UnresolvedExchange("Dispatch stopped after the cohort reservation was opened") from exc
            raise


class Timeline:
    """Replay the admitted prefix in scheduling order even when later physical receipts already exist."""
    def __init__(self,physical):
        self.physical=physical
        self.calls,self.tokens=physical.calls,physical.tokens
        self.by_case={}
        self.count=0
        self.used=0

    def inspect(self,case,ordinal,req):
        path=self.by_case.get(case,[])
        if ordinal<len(path):
            if (path[ordinal][0],path[ordinal][1])!=(req.stage,req.key):
                raise io.UnresolvedExchange("Scheduling replay diverged at a completed case slot")
            return "cached"
        if ordinal!=len(path) or (not ordinal)!=(req.stage=="seed") or any(stage==req.stage for stage,_,_ in path):
            raise io.UnresolvedExchange("Scheduling replay requested an inconsistent case prefix")
        if ordinal>io.POST_CALLS or (ordinal and sum(v[2] for v in path[1:])+req.reserve>io.POST_TOKENS):
            return "case_cap"
        if self.count>=self.calls:
            return "call_cap"
        return "token_cap" if self.used+req.reserve>self.tokens else "new"

    def request(self,case,ordinal,req,exchange):
        state=self.inspect(case,ordinal,req)
        if state not in ("new","cached"):
            raise io.BudgetStop(state)
        raw=self.physical.request(case,ordinal,req,exchange)
        if state=="new":
            used=json.loads(raw)["usage"]["total_tokens"]
            self.by_case.setdefault(case,[]).append((req.stage,req.key,used))
            self.count+=1
            self.used+=used
        return raw

    def totals(self):
        return dict(calls=self.count,tokens=self.used,reserved=0,blocked=0)


class FundedSession(io.Session):
    def __init__(self,ledger,case,exchange):
        self.ledger,self.case=ledger,case
        self.denied=[]
        super().__init__(lambda n,req:ledger.request(case,n,req,exchange))

    def admits(self,req):
        if not super().admits(req):
            return False
        status=self.ledger.inspect(self.case,len(self.accepted),req)
        if status in ("new","cached"):
            return True
        item=dict(stage=req.stage,request=req.key,reserve=req.reserve,reason=status)
        if not self.denied or self.denied[-1]!=item:
            self.denied.append(item)
        return False

    def ask(self,req):
        try:
            return super().ask(req)
        except io.BudgetStop:
            # A concurrent reservation can consume the last available cap before dispatch.
            # The transaction and the physical exchange were not started for this slot.
            self.failed=None
            raise
