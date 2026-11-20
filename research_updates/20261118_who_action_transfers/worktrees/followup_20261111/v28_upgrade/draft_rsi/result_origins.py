"""Compare the origin of a consumed value with its calculation, execution and downstream use."""
import ast
from collections import Counter
import csv
from io import StringIO
import re

from . import arithmetic_evidence as arithmetic
from . import artifact_evidence as artifact
from . import material_provenance as material


tr = material.tr
ARMS = ("full","arithmetic_only","artifact_only","credit_calculation","credit_first_attempt",
        "without_consumption","without_diagnosis","parent","frozen76")
ATOM = re.compile(r"(?<![\w.])(?:\d{1,2}:\d{2}(?:\s*[ap]m)?|(?:[$£€]\s*)?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)"
                  r"(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*%|\s+percent\b)?)(?!\w|\.\d)", re.I)
MARKER = re.compile(r"^(?:terminate[.!]?|task complete[d]?[.!]?|request satisfied[.!]?)$",re.I)
PYTHON = re.compile(r"\x60{3}python(?:3)?[ \t]*\r?\n\Z",re.I)
REJECT = re.compile(r"\b(?:incorrect(?:ly)?|wrong|retract(?:ed)?|reject(?:ed)?|instead of|not|erroneous)"
                    r"(?:\s+(?:value|answer|result|figure|of|was|is|as|being)){0,4}\s*[:=]?\s*$",re.I)


def normalized(raw):
    text = raw.strip().casefold()
    if ":" in text:
        return "time", "".join(text.split())
    unit = "percent" if "%" in text or "percent" in text else "number"
    clean = re.sub(r"[$£€%\s]|percent", "", text)
    value = arithmetic.number(clean)
    return (unit, value) if value is not None else None


def references(text, key):
    for m in ATOM.finditer(text):
        if normalized(m[0]) == key and not REJECT.search(text[max(0,m.start()-60):m.start()]):
            yield m.span()


def window(history, step, span):
    begin, end = span
    text = history[step]["content"]
    assert 0 <= begin < end <= len(text)
    return dict(step=step,span=[begin,end],sha256=tr.digest(text[begin:end]))


def conclusion(history, start):
    for i in range(len(history)-1,start,-1):
        txt=material.noncode(history[i]["content"]).strip()
        if txt and tr.speaker(history[i])!="Computer_terminal" and not MARKER.fullmatch(txt):
            return i
    return None


def admission(history, step):
    text=history[step]["content"]
    mark=material.affirmed(material.SUBSTITUTE,text)
    return window(history,step,mark.span()) if mark else None


def consumers(history, output, key):
    found=[]
    for i in range(output+1,len(history)):
        if tr.speaker(history[i])=="Computer_terminal":
            continue
        text=material.noncode(history[i]["content"])
        hit=next(references(text,key),None)
        if hit:
            found.append(window(history,i,hit))
    return found


def arithmetic_roots(history, question, transfer, row):
    roots=[]
    origin=None
    for span,values,index in row["roots"]:
        if arithmetic.ordered(question,values):
            continue
        step=transfer.source
        begin=transfer.span[0]
        source=window(history,step,(begin+span[0],begin+span[1]))
        location=source
        # A calculator who transcribed the supplied observations has an upstream competitor.
        for i in range(step):
            pos=arithmetic.ordered(material.noncode(history[i]["content"]),values)
            if pos:
                location=window(history,i,pos)
                break
        if tr.speaker(history[location["step"]])=="Computer_terminal":
            continue
        if origin is not None and origin["step"]!=location["step"]:
            return None, []
        origin=location
        roots.append(dict(source=source, supplied_at=location,altered_coordinate=index,
                          values_sha256=tr.digest(repr(values)),kind="numeric_vector"))
    return origin,roots


def file_roots(history, roots, failed):
    origins={o.step for o in roots}
    if len(origins)!=1:
        return None,[],None
    refs=[]
    competing=[]
    for o in sorted(roots,key=lambda x:(x.step,x.span,x.field)):
        root=window(history,o.step,o.span)
        item=dict(source=root,kind=o.kind,field_sha256=tr.digest(o.field))
        if o.file:
            if not (o.reader and o.writer):
                continue
            item.update(artifact_sha256=tr.digest(o.file),writer=window(history,o.writer[0],o.writer[1:]),
                        reader=window(history,o.reader[0],o.reader[1:]))
            previous=failed.get((o.step,o.file))
            if previous:
                competing.append(previous)
        elif o.kind!="literal_csv":
            continue
        refs.append(item)
    if not refs:
        return None,[],None
    rival=competing[0] if competing and len({r["step"] for r in competing})==1 else None
    return refs[0]["source"],refs,rival


def supplied_column(history, question, root):
    ref=root["source"]
    raw=history[ref["step"]]["content"][slice(*ref["span"])]
    if raw.strip() in question:
        return True
    try:
        node=ast.parse(raw,mode="eval").body
        if root["kind"]=="literal_csv" and isinstance(node,ast.Constant) and type(node.value) is str:
            if node.value.strip() in question:
                return True
            rows=list(csv.DictReader(StringIO(node.value.strip())))
            key=next((k for k in (rows[0] if rows else ()) if tr.digest(k)==root["field_sha256"]),None)
            if key is None:
                return False
            values=[r[key] for r in rows]
        elif root["kind"]=="literal_column":
            col=node.left if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult) else node
            values=material.scalar_values(col)
        else:
            return False
        if not values or not all(isinstance(v,str) for v in values):
            return False
        if all(arithmetic.number(v) is not None for v in values):
            return bool(arithmetic.ordered(question,values))
        return len(set(values))>=2 and all(tr.occurs(question,v) for v in values)
    except (ValueError, SyntaxError, IndexError, csv.Error):
        return False


def trace(public, seed):
    h,question=public["history"],public["question"]
    counts=Counter()
    catalog, pending, predecessors = {},{},{}
    rows=[]
    for c in tr.transfers(h):
        if c.kind!="execution":
            continue
        source=h[c.source]["content"]
        code=source[slice(*c.span)]
        terminal=h[c.reply]["content"]
        status=tr.RESULT.match(terminal)
        offset=status.end()+len(terminal[status.end():])-len(terminal[status.end():].lstrip())
        success=status[1]=="0"
        if success:
            counts["recorded_successes"]+=1
        if not PYTHON.search(source[:c.span[0]]):
            if catalog:
                catalog.clear()
            pending.clear()
            continue
        tree=artifact.python_tree(code)
        if tree is None:
            if any(k in code for k in artifact.WRITES):
                catalog.clear()
                pending.clear()
            continue
        program=artifact.TableProgram(code,c.source,c.span[0],catalog,success)
        linked=artifact.inspect(program,tree,c.payload)
        for item in program.io:
            event,path,*extra=item
            counts[event]+=1
            if event=="invalidated":
                if path is None:
                    pending.clear()
                else:
                    pending.pop(path,None)
            elif event=="attempted_write" and not success:
                # The failed source can explain the intent, but cannot certify the later data.
                if admission(h,c.source):
                    pending[path]=(c.author,window(h,c.source,extra[0]))
            elif event=="attempted_write" and success:
                prior=pending.pop(path,None)
                if prior and prior[0]==c.author:
                    predecessors[c.source,path]=prior[1]
        if not success or not c.payload:
            continue
        numeric=arithmetic.verify(code,c.payload)
        counts["verified_arithmetic_values"]+=len(numeric)
        counts["linked_table_values"]+=len(linked)
        last=conclusion(h,c.reply)
        for kind,out in [("arithmetic",v) for v in numeric]+[("artifact",v) for v in linked]:
            key=normalized(out["value"])
            if key is None or next(references(question,key),None):
                continue
            if key[0]=="number" and key[1]==int(key[1]) and abs(key[1])<10:
                continue
            if kind=="arithmetic":
                owner,roots=arithmetic_roots(h,question,c,out)
                left,right=out["print_span"]
                cmd=window(h,c.source,(c.span[0]+left,c.span[0]+right))
                rival=None
            else:
                owner,roots,rival=file_roots(h,out["roots"],predecessors)
                cmd=window(h,c.source,out["print_span"])
            if not owner or not roots:
                continue
            # Inlined data fully supplied by the task are legitimate observations.
            if kind=="artifact" and all(supplied_column(h,question,root) for root in roots):
                continue
            users=consumers(h,c.reply,key)
            l,r=out["value_span"]
            observed=window(h,c.reply,(offset+l,offset+r))
            assert tr.digest(out["value"])==observed["sha256"]
            rows.append(dict(kind=kind,owner=owner,owner_agent=tr.speaker(h[owner["step"]]),
                 admitted=admission(h,owner["step"]),calculator=cmd,calculator_agent=c.author,output=observed,
                 consumers=users,final_step=last,survives=any(r["step"]==last for r in users),
                 roots=roots,earlier_attempt=rival,value_sha256=tr.digest(repr(key))))
    reason=tr.diagnostic(seed.get("reason",""))[0]
    return dict(diagnosed=bool(material.affirmed(material.SUBSTITUTE,reason)),
                simulated_task=bool(material.affirmed(material.REQUEST_SIM,question)),counts=dict(counts),paths=rows)


def choose(proof, history, current, arm):
    if arm not in ARMS:
        raise ValueError("Unknown result-origin policy")
    if arm in ("parent","frozen76") or not current or proof["simulated_task"]:
        return None
    if not proof["diagnosed"] and arm!="without_diagnosis":
        return None
    candidates=[]
    for row in proof["paths"]:
        if not row["admitted"] or (not row["survives"] and arm!="without_consumption"):
            continue
        if arm in ("arithmetic_only","artifact_only") and not arm.startswith(row["kind"]):
            continue
        target=row["owner"]
        if arm=="credit_calculation":
            target=row["calculator"]
        elif arm=="credit_first_attempt" and row["earlier_attempt"]:
            target=row["earlier_attempt"]
        step=target["step"]
        agent=tr.speaker(history[step])
        linked={row["owner"]["step"],row["output"]["step"],row["calculator"]["step"],
                *(c["step"] for c in row["consumers"])}
        if row["earlier_attempt"]:
            linked.add(row["earlier_attempt"]["step"])
        if agent!=current["agent"] and current["step"] not in linked:
            continue
        l,r=target["span"]
        candidates.append(dict(agent=agent,step=step,kind="observed_"+row["kind"]+"_origin",
                               action=material.citation(history[step]["content"],l,r),evidence=target))
    if len({(v["agent"],v["step"]) for v in candidates})==1:
        return candidates[0]
    return None
