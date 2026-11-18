"""Controlled changes to replies at three boundaries. Synthetic outcomes are never scored."""
import hashlib
import json

import wire_study as s


def fixture(content, *, tokens=11):
    text=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False)
    return s.e.core.canonical(dict(id="offline-fixture-only",model="deepseek-flash",usage={"total_tokens":tokens},
        choices=[{"message":{"content":text},"finish_reason":"stop"}])).encode("utf8")


class Journey:
    def __init__(self, source, stage=None, change=None):
        self.source=source
        self.target=stage
        self.change=change
        self.steps={}
        self.diverted=False

    def __call__(self,ordinal,req):
        from archive_exchange import MissingRequest
        synthetic=False
        if req.stage==self.target:
            self.diverted=True
            raw=fixture(self.change)
            synthetic=True
        else:
            try:
                raw=self.source.body(req)
            except MissingRequest:
                if not self.diverted:
                    raise
                fallback={"before":{"alternative_step":None},"judge":{"a":None},
                          "after":{"selected":"unresolved"},"indexed":"","original":""}
                raw=fixture(fallback[req.stage])
                synthetic=True
        wire=json.loads(raw)
        content=wire["choices"][0]["message"]["content"]
        try:
            val=json.loads(content)
        except ValueError:
            val=None
        payload=json.loads(req.body["messages"][-1]["content"]) if req.stage in s.io.NATIVE else None
        self.steps[req.stage]=dict(key=req.key,payload=payload,val=val,synthetic=synthetic)
        return raw


def assess(row,public,folder,source,base,stage,replacement):
    changed=Journey(source,stage,replacement)
    s.one(row,public,folder,changed)
    old,new=base.steps,changed.steps
    assert new[stage]["synthetic"] and old[stage]["key"]==new[stage]["key"]
    if stage=="seed":
        assert ("before" in old)!=("before" in new)
        field="presence_of_candidate_review"
    elif stage=="before":
        assert old["judge"]["payload"]["candidate_steps"]["alternative"]!=replacement["alternative_step"]
        for dest in ("judge","after"):
            assert new[dest]["payload"]["candidate_steps"]["alternative"]==replacement["alternative_step"]
            assert new[dest]["key"]!=old[dest]["key"]
        field="alternative_in_reader_and_final_review"
    else:
        assert old["after"]["payload"]["reader_receipt"] and new["after"]["payload"]["reader_receipt"] is None
        assert old["after"]["key"]!=new["after"]["key"]
        field="validated_receipt_in_final_review"
    return dict(case=row["case"],changed_stage=stage,observed_effect=field,
        baseline={k:x["key"] for k,x in old.items()},intervention={k:x["key"] for k,x in new.items()},
        synthetic_stages=[k for k,x in new.items() if x["synthetic"]])


def run(rows,folder,source):
    key=lambda r:hashlib.sha256(("dynamic-wire-probe-v1/"+r["case"]).encode()).hexdigest()
    receipts={k:[] for k in ("seed","before","judge")}
    inspected=0
    for row in sorted(rows,key=key):
        if all(len(x)>=12 for x in receipts.values()):
            break
        inspected+=1
        public=s.public_case(row)
        path=folder/row["case"]
        base=Journey(source)
        s.one(row,public,path/"original",base)
        details=base.steps
        seed=details["seed"]["val"]
        if not isinstance(seed,dict) or type(seed.get("step")) is not int or not 0<=seed["step"]<len(public["history"]):
            continue
        cards=s.b.registry(public)
        if len(receipts["seed"])<12:
            gating=s.e.compact.context(public["history"],seed)
            for i,c in sorted(cards.items()):
                changed=dict(step=i,agent=c["recorded_speaker"],reason="Recheck the specified observed event.")
                if s.e.compact.context(public["history"],changed)!=gating:
                    receipts["seed"].append(assess(row,public,path/"seed",source,base,"seed",changed))
                    break
        if "after" not in details:
            continue
        if len(receipts["before"])<12:
            pair=details["judge"]["payload"]["candidate_steps"]
            candidates=sorted(set(cards)-set(pair.values()))
            if candidates:
                i=candidates[0]
                obj=dict(alternative_step=i,kind="independent",consumer_step=i,pivot=i,
                         search_term="review",hypothesis="The candidate event independently changes the task decision.")
                receipts["before"].append(assess(row,public,path/"before",source,base,"before",obj))
        if len(receipts["judge"])<12 and details["after"]["payload"]["reader_receipt"]:
            receipts["judge"].append(assess(row,public,path/"judge",source,base,"judge",{"a":None}))
    assert all(receipts.values())
    return dict(source="synthetic interventions after an exact archived prefix",counts={k:len(v) for k,v in receipts.items()},
                inspected=inspected,scored_for_accuracy=False,cases=receipts)
