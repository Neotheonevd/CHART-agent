"""Recognize repeated tool use from complete visible inputs and actual observed outcomes."""
from collections import defaultdict
from hashlib import sha256
import re

MODES=("full","without_observed_outcome","without_agent_scope","first_occurrence","add_only","require_three","control")
INPUT=re.compile(r"(?:^|\n)input\.value:\n(?P<args>.*?)\n(?:output\.value|tool\.name):\n",re.S)
OUTPUT=re.compile(r"(?:^|\n)output\.value:\n(?P<value>.*?)(?=\ntool\.(?:name|description|parameters):\n)",re.S)
VIEW=re.compile(r"(?:^|\n)Address:[ \t]*(?P<addr>[^\r\n]+)\nViewport position:[ \t]*(?P<position>Showing page \d+ of \d+\.)\s*\n")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def agent(span, lookup):
    seen=set()
    while span in lookup and span not in seen:
        seen.add(span)
        item=lookup[span]
        if item["structure"]["kind"]=="AGENT":
            return span
        span=item["structure"]["parent"]
    return None


def capture(catalogue):
    table={v["span"]:v for v in catalogue}
    if len(table)!=len(catalogue):
        raise ValueError("Duplicate span ID")
    rows=[]
    for idx,item in enumerate(catalogue):
        if item["structure"]["kind"]!="TOOL" or item["name"]=="FinalAnswerTool":
            continue
        scope=agent(item["structure"]["parent"],table)
        if scope is None:
            continue
        inputs={};states={}
        for window in item["evidence"]:
            text=window["text"]
            m=INPUT.search(text)
            if m:
                inputs[m["args"]]=(window["id"],m["args"])
            emission=text.find("output.value:\n")
            if emission<0:
                continue
            emitted=text[emission+len("output.value:\n"):]
            # Restrict state extraction to the emitted field, never a tool description.
            emitted=emitted.split("\ntool.name:\n",1)[0]
            v=VIEW.search(emitted)
            if v:
                signature=("viewport",v["addr"].strip(),v["position"])
                states[signature]=(window["id"],v.group().strip())
            complete=OUTPUT.search(text)
            if complete and len(complete["value"].strip())>=16:
                value=complete["value"].strip()
                states[("complete_output",digest(value))]=(window["id"],value[:200])
        if len(inputs)!=1:
            continue
        arg,(handle,literal)=next(iter(inputs.items()))
        rows.append(dict(index=idx,span=item["span"],agent=scope,name=item["name"],args_hash=digest(arg),
                         input=(handle,literal[:180]),states=states))
    return rows


def select(rows,mode):
    if mode not in MODES:
        raise ValueError("Unknown recurrence condition")
    if mode=="control":
        return None
    groups=defaultdict(list)
    for row in rows:
        scope="*" if mode=="without_agent_scope" else row["agent"]
        states=[("input_only",)] if mode=="without_observed_outcome" else row["states"]
        for key in states:
            groups[(scope,row["name"],row["args_hash"],key)].append(row)
    eligible=[(g,v) for g,v in groups.items() if len(v)>=(3 if mode=="require_three" else 2)]
    if not eligible:
        return None
    # Apply the benchmark's last-instance rule. Prefer complete observed returns to
    # cursors when the same terminal action has independent evidence for both.
    key,events=max(eligible,key=lambda x:(x[1][-1]["index"],x[0][3][0]=="complete_output",len(x[1]),repr(x[0])))
    picked=events[0] if mode=="first_occurrence" else events[-1]
    evidence=[dict(span=e["span"],input_handle=e["input"][0],input_sha256=e["args_hash"],
                   output_handle=(e["states"][key[3]][0] if mode!="without_observed_outcome" else None)) for e in events]
    where,quote = picked["input"] if mode=="without_observed_outcome" else picked["states"][key[3]]
    return dict(location=picked["span"],evidence=quote,handle=where,matched=evidence,
                state=key[3][0],state_hash=digest(repr(key[3])),tool=picked["name"])


def apply(base, selected, mode):
    if not selected:
        return base
    rows=list(base["errors"])
    target=selected["location"]
    previous={v["span"] for v in selected["matched"]}-{target}
    if mode!="add_only":
        rows=[r for r in rows if not(r["category"]=="Resource Abuse" and r["location"] in previous)]
    if not any(r["category"]=="Resource Abuse" and r["location"]==target for r in rows):
        message=("The same tool received the same arguments more than once." if mode=="without_observed_outcome" else
                 "The recorded tool calls used identical arguments and returned the same observed output or browser position.")
        rows.append(dict(category="Resource Abuse",location=target,evidence=selected["evidence"],description=message,impact="MEDIUM"))
    return {**base,"errors":rows}
