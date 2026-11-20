"""Couple equivalent native SDK calls within the same task/draw and enforce each arm's original budget."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from retail_evidence import digest


def setup_db(out):
    with sqlite3.connect(out/"usage.sqlite",timeout=45) as cx:
        cx.execute("pragma journal_mode=WAL")
        cx.execute("create table if not exists calls (scenario text, arm text, task text, ordinal integer, body text, slot text, tokens integer, nanos integer, complete integer, primary key(scenario,arm,task,ordinal))")
        cx.execute("create index if not exists by_arm on calls(scenario,arm)")
        cx.execute("create table if not exists uncertain(body text primary key)")


def admit(out, identity, body, slot, reserve, upper, caps):
    with sqlite3.connect(out/"usage.sqlite",timeout=45) as cx:
        cx.execute("begin immediate")
        old=cx.execute("select body,slot from calls where scenario=? and arm=? and task=? and ordinal=?",identity).fetchone()
        if old is not None:
            assert old==(body,slot)
            return
        n,t,m=cx.execute("select count(*),coalesce(sum(tokens),0),coalesce(sum(nanos),0) from calls where scenario=? and arm=?",identity[:2]).fetchone()
        if n+1>caps["calls"] or t+reserve>caps["tokens"] or m+upper>caps["nanos"]:
            raise RuntimeError("Frozen per-arm aggregate budget exhausted")
        cx.execute("insert into calls values(?,?,?,?,?,?,?,?,0)",(*identity,body,slot,reserve,upper))


class Bank:
    def __init__(self,root,scenario,arm,task,provider,live_module,charge,caps,storage,replay):
        self.root,self.scenario,self.arm,self.task=root,scenario,arm,task
        self.provider,self.live,self.charge,self.caps=provider,live_module,charge,caps
        self.storage,self.replay=storage,replay
        self.records=[]
        self.chain="root"

    def __call__(self,**options):
        import litellm
        role=self.live.ROLE.get()
        receipt=self.live.CURRENT.get()["receipts"][-1]
        encoded=json.dumps(options,sort_keys=True,ensure_ascii=False,default=str).encode("utf8")
        h=sha256(encoded).hexdigest()
        assert receipt["status"]=="IN_FLIGHT" and receipt["request_sha256"]==h and receipt["role"]==role
        assert options["num_retries"]==0 and options["model"]=="deepseek/deepseek-flash" and options["temperature"]==0
        assert options["api_base"]=="https://api.deepseek.com" and options["extra_body"]=={"thinking":{"type":"disabled"}}
        key=digest([self.chain,role,h])
        directory=self.root/self.scenario/"cases"/self.task/"bank"/key
        dest=directory/"response.json"
        marker=directory/"DISPATCH.json"
        spec=dict(role=role,request_hash=h,parent=self.chain)
        ident=(self.scenario,self.arm,self.task,len(self.records))
        if not self.replay:
            reserve=len(encoded)+options["max_tokens"]+1024
            admit(self.root,ident,h,key,reserve,len(encoded)*300+(options["max_tokens"]+1024)*1200,self.caps)
        if not dest.is_file():
            if self.replay:
                raise RuntimeError("Offline replay reached an uncaptured provider call")
            directory.mkdir(parents=True,exist_ok=True)
            with sqlite3.connect(self.root/"usage.sqlite",timeout=45) as cx:
                if cx.execute("select 1 from uncertain where body=?",(h,)).fetchone():
                    raise RuntimeError("Earlier unresolved dispatch for this exact request")
            with marker.open("x",encoding="utf8") as f:
                json.dump(spec,f)
            fields=("messages","model","tools","tool_choice","max_tokens","temperature","num_retries","timeout","api_base","extra_body","response_format","seed")
            self.storage.save(directory/"request.json",dict(**spec,provider_fields={k:options[k] for k in fields if k in options}))
            try:
                response=self.provider(**options,max_retries=0).model_dump(mode="json")
                assert response["model"]=="deepseek-flash" and response["id"] and response["usage"]["total_tokens"]>0
                self.storage.save(dest,{k:response[k] for k in ("id","model","created","object","choices","usage","system_fingerprint") if k in response})
            except BaseException as exc:
                with sqlite3.connect(self.root/"usage.sqlite",timeout=45) as cx:
                    cx.execute("insert or ignore into uncertain values(?)",(h,))
                self.storage.save(directory/"UNKNOWN.json",dict(exception=type(exc).__name__,request=h))
                raise
        assert self.storage.read(marker)==spec
        original=self.storage.read(directory/"request.json")
        assert original["request_hash"]==h and original["role"]==role and all(options[k]==v for k,v in original["provider_fields"].items())
        result=self.storage.read(dest)
        assert result["id"] and result["model"]=="deepseek-flash"
        usage=result["usage"]
        tokens=usage["total_tokens"]
        assert tokens==usage["prompt_tokens"]+usage["completion_tokens"]
        if not self.replay:
            with sqlite3.connect(self.root/"usage.sqlite",timeout=45) as cx:
                cx.execute("update calls set tokens=?,nanos=?,complete=1 where scenario=? and arm=? and task=? and ordinal=?",(tokens,self.charge(usage),*ident))
        raw_sha=self.storage.sha(dest)
        self.records.append(dict(role=role,request=h,slot=key,parent=self.chain,response=raw_sha,
             id_sha=sha256(result["id"].encode()).hexdigest(),prompt=usage["prompt_tokens"],completion=usage["completion_tokens"],tokens=tokens))
        self.chain=digest([key,raw_sha])
        return litellm.ModelResponse(**result)
