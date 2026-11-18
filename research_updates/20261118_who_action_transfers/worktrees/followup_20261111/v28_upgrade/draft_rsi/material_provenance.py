"""Inspect inert Python source to locate constructed data that reached a recorded output."""
import ast
from collections import defaultdict
from dataclasses import dataclass
import re

from . import action_transfers as tr
from .browser_responsibility import citation


SUBSTITUTE=re.compile(r"\b(?:mock(?:ed)?|dummy|simulat(?:e|ed|ing|ion)|fabricat\w*|hard[- ]?cod\w*|hypothetic\w*|"
    r"placeholder|made[- ]up|fictiti\w*|invent(?:ed|ing)|synthetic|sample data(?:set)?|example (?:data|values)|"
    r"for (?:illustration|demonstration)|assum(?:ed|ing) (?:that |the )?(?:values|numbers|data))\b",re.I)
REQUEST_SIM=re.compile(r"\b(?:please |can you |could you )?(?:simulate|create (?:a )?synthetic|generate (?:dummy|synthetic)|use (?:dummy|mock|hypothetical))\b",re.I)
NEGATED=re.compile(r"\b(?:not|never|avoid|avoiding|without|instead of|rather than)\s+(?:using\s+)?(?:any\s+)?$",re.I)
RETRACT=re.compile(r"\b(?:incorrect|mistaken|wrong|discarded|retracted|not|instead of)\s*[:=,]?\s*$",re.I)
VALUE=re.compile(r"(?<![\w.])(?:[$£€]\s*)?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,})(?:%|(?=$|[^\w]))")
PRINTED = {"print","display"}
PURE = {"sum","len","min","max","round","sorted","list","dict","set","tuple","int","float","str","abs","zip","range",
        "enumerate","reversed","map","filter","format","any","all","Counter","DataFrame","Series","array","mean","median",
        "groupby","sort_values","value_counts","idxmax","idxmin","nlargest","nsmallest","head","tail","tolist","to_dict",
        "items","keys","values","get","split","strip","lower","upper","join","count","most_common","apply","astype","quantile"}
READ = {"open","read","readlines","load","loads","loadtxt","read_csv","read_excel","read_html","read_json","read_parquet",
        "urlopen","urlretrieve","fetch","get_text","imread","findall","select","select_one","find_element","get_data"}
EXTERNAL,UNKNOWN="external","unknown"
ARMS=("full","without_source_check","without_outcome_check","without_diagnostic","control")


def affirmed(pattern,text):
    return next((m for m in pattern.finditer(text) if not NEGATED.search(text[max(0,m.start()-32):m.start()])),None)


def fname(node):
    if isinstance(node,ast.Name):
        return node.id
    if isinstance(node,ast.Attribute):
        return node.attr
    return ""


def static_data(node):
    if isinstance(node,ast.Constant):
        return isinstance(node.value,(str,int,float,bool,type(None)))
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        return static_data(node.operand)
    if isinstance(node,(ast.List,ast.Tuple,ast.Set)):
        return all(static_data(c) for c in node.elts)
    if isinstance(node,ast.Dict):
        return all(k is not None and static_data(k) and static_data(v) for k,v in zip(node.keys,node.values))
    return False


def scalar_values(node):
    return [str(n.value).strip() for n in ast.walk(node) if isinstance(n,ast.Constant) and
            type(n.value) in (str,int,float) and str(n.value).strip()]


def source_span(source, node):
    lines=source.splitlines(keepends=True)
    def pos(line,byte):
        return sum(len(v) for v in lines[:line-1])+len(lines[line-1].encode("utf-8")[:byte].decode("utf-8"))
    return pos(node.lineno,node.col_offset),pos(node.end_lineno,node.end_col_offset)


@dataclass(frozen=True)
class Root:
    span: tuple
    signature: str
    literals: tuple


class Slice:
    """Track only displayed top-level assignments and calls with known data-flow meaning."""
    def __init__(self,source):
        self.source=source
        self.env={}
        self.roots={}
        self.outputs=[]
        self.total_prints=0

    def inspect(self,node):
        if node is None:
            return set()
        if isinstance(node,(ast.List,ast.Dict,ast.Tuple,ast.Set)) and static_data(node):
            vals=scalar_values(node)
            if len(set(vals))>=2 and any(re.search(r"\d",v) or len(v)>=4 for v in vals):
                key=tr.digest(ast.dump(node,include_attributes=False))
                # A repeated assignment at another location is a different original source event.
                span=source_span(self.source,node)
                root=(key,span[0])
                self.roots[root]=Root(span,key,tuple(vals))
                return {root}
            return set()
        if isinstance(node,ast.Name):
            return set(self.env.get(node.id,{UNKNOWN}))
        if isinstance(node,ast.Constant):
            return set()
        if isinstance(node,ast.Call):
            name=fname(node.func)
            if name in READ or (name in {"get","post","request"} and isinstance(node.func,ast.Attribute)
                    and fname(node.func.value) in {"requests","httpx","session","client"}):
                return {EXTERNAL}
            if name not in PURE:
                return {UNKNOWN}
            parts=[*node.args,*(k.value for k in node.keywords)]
            if isinstance(node.func,ast.Attribute) and fname(node.func.value) not in {"pd","pandas","np","numpy","statistics","collections"}:
                parts.append(node.func.value)
            return self.combine(parts)
        if isinstance(node,ast.Attribute):
            return self.inspect(node.value)
        if isinstance(node,(ast.ListComp,ast.SetComp,ast.GeneratorExp,ast.DictComp)):
            env=self.env.copy()
            deps=set()
            try:
                for gen in node.generators:
                    value=self.inspect(gen.iter)
                    self.assign(gen.target,value)
                    deps.update(value|self.combine(gen.ifs))
                final=[node.key,node.value] if isinstance(node,ast.DictComp) else [node.elt]
                return deps|self.combine(final)
            finally:
                self.env=env
        if isinstance(node,(ast.Subscript,ast.Slice,ast.BinOp,ast.UnaryOp,ast.JoinedStr,ast.FormattedValue,ast.Compare,
                            ast.BoolOp,ast.IfExp,ast.List,ast.Dict,ast.Tuple,ast.Set)):
            return self.combine(n for n in ast.iter_child_nodes(node) if isinstance(n,(ast.expr,ast.Slice)))
        return {UNKNOWN}

    def combine(self,nodes):
        values=set()
        for n in nodes:
            values.update(self.inspect(n))
        return values

    def assign(self,target,deps):
        if isinstance(target,ast.Name):
            self.env[target.id]=set(deps)
        elif isinstance(target,(ast.Tuple,ast.List)):
            for item in target.elts:
                self.assign(item,deps)
        elif isinstance(target,(ast.Attribute,ast.Subscript)):
            base=target.value
            while isinstance(base,(ast.Attribute,ast.Subscript)):
                base=base.value
            if isinstance(base,ast.Name):
                self.env[base.id]={UNKNOWN}

    def invalidate(self,node):
        for n in ast.walk(node):
            if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del)):
                self.env[n.id]={UNKNOWN}
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name):
                name=n.func.value.id
                touched=self.env.get(name,set())
                for alias,roots in list(self.env.items()):
                    if (roots & touched)-{EXTERNAL,UNKNOWN}:
                        self.env[alias]={UNKNOWN}
                self.env[name]={UNKNOWN}

    def run(self):
        if len(self.source)>60000:
            return []
        try:
            tree=ast.parse(self.source,mode="exec")
            self.total_prints=sum(isinstance(n,ast.Call) and fname(n.func) in PRINTED for n in ast.walk(tree))
            for st in tree.body:
                if isinstance(st,(ast.Assign,ast.AnnAssign)):
                    d=self.inspect(st.value)
                    for target in st.targets if isinstance(st,ast.Assign) else [st.target]:
                        self.assign(target,d)
                elif isinstance(st,ast.AugAssign):
                    self.assign(st.target,self.inspect(st.target)|self.inspect(st.value))
                elif isinstance(st,ast.Expr) and isinstance(st.value,ast.Call) and fname(st.value.func) in PRINTED:
                    if (isinstance(st.value.func,ast.Name) and st.value.func.id not in self.env
                            and not any(k.arg in ("file",None) for k in st.value.keywords)):
                        self.outputs.append((st.value,self.combine(st.value.args)))
                elif not isinstance(st,(ast.Import,ast.ImportFrom,ast.Pass)):
                    self.invalidate(st)
        except (ValueError,SyntaxError,RecursionError,UnicodeError):
            return []
        result=[]
        for call,deps in self.outputs:
            if not deps or EXTERNAL in deps or UNKNOWN in deps:
                continue
            result.append((call,[self.roots[k] for k in sorted(deps)]))
        return result


def output_prefix(call):
    if not call.args:
        return ""
    v=call.args[0]
    if isinstance(v,ast.JoinedStr) and v.values:
        v=v.values[0]
    if isinstance(v,ast.Constant) and isinstance(v.value,str):
        return v.value.strip()[:100]
    return ""


def value_occurrences(text,expected):
    for m in VALUE.finditer(text):
        k=m[0].strip()
        if k in expected and not RETRACT.search(text[max(0,m.start()-28):m.start()]):
            yield k,m.span()


def noncode(text):
    return re.sub(r"\x60\x60\x60.*?\x60\x60\x60",lambda m:" "*len(m[0]),text,flags=re.S)


def terminal_step(history,start):
    # Use the last substantive utterance, skipping transport status and termination-only markers.
    for i in range(len(history)-1,start,-1):
        txt=noncode(history[i]["content"]).strip()
        if tr.speaker(history[i])!="Computer_terminal" and len(txt)>=12 and txt.casefold() not in ("task complete","task completed","terminate"):
            return i
    return None


def trace(public,seed):
    h=public["history"]
    reason=seed.get("reason","")
    diagnosed=bool(affirmed(SUBSTITUTE,reason))
    described_simulation=bool(affirmed(REQUEST_SIM,public["question"]))
    reviewed=0
    candidates=[]
    previous_failures=[]
    for c in tr.transfers(h):
        if c.kind!="execution":
            continue
        out=h[c.reply]["content"]
        status=tr.RESULT.match(out)
        assert status
        if status[1]!="0":
            previous_failures.append((c.source,c.reply,c.author))
            continue
        code_start,code_end=c.span
        code=h[c.source]["content"][code_start:code_end]
        analyzer=Slice(code)
        slices=analyzer.run()
        if not slices or not c.payload:
            continue
        reviewed+=1
        terminal=terminal_step(h,c.reply)
        prior_text=[public["question"]]+[noncode(e["content"]) for e in h[:c.source]]
        for call,roots in slices:
            prefix=output_prefix(call)
            if len(analyzer.outputs)==1 and analyzer.total_prints==1:
                output=c.payload
            else:
                # With multiple print statements the observed line must have an independent literal prefix.
                lines=[ln for ln in c.payload.splitlines() if len(prefix)>=4 and ln.lstrip().startswith(prefix)]
                if len(lines)!=1 or sum(output_prefix(other)==prefix for other,_ in analyzer.outputs)!=1:
                    continue
                output=lines[0]
            nums={m[0].strip() for m in VALUE.finditer(output)}
            nums={v for v in nums if not tr.occurs(public["question"],v)}
            if not nums:
                continue
            survivors=list(value_occurrences(noncode(h[terminal]["content"]),nums)) if terminal is not None else []
            explained=list(value_occurrences(reason,nums))
            copied=[]
            for j in range(c.reply+1,len(h)):
                txt=noncode(h[j]["content"])
                if tr.speaker(h[j])!="Computer_terminal" and next(value_occurrences(txt,nums),None):
                    copied.append(j)
            for root in roots:
                l,b=root.span
                numeric=[v for v in root.literals if re.search(r"\d",v)]
                if numeric and all(tr.occurs(public["question"],v) for v in numeric):
                    continue
                # A previously observed value may be a legitimate transcription. The complete literal
                # set must not have been supplied together by the task or an earlier observation.
                values={v for v in root.literals if len(v)>=3 or re.search(r"\d",v)}
                if values and any(all(tr.occurs(txt,v) for v in values) for txt in prior_text):
                    continue
                context=h[c.source]["content"]
                nearby=affirmed(SUBSTITUTE,context)
                failed=next((r for src,r,actor in reversed(previous_failures) if actor==c.author and c.source-r<=4),None)
                final_values={v for v,_ in survivors}
                reason_values={v for v,_ in explained}
                step=c.source
                print_l,print_r=source_span(code,call)
                body=out[status.end():]
                payload_offset=status.end()+len(body)-len(body.lstrip())
                line_offset=payload_offset+c.payload.index(output)
                output_spans=[dict(span=[line_offset+m.start(),line_offset+m.end()],sha256=tr.digest(m[0]))
                              for m in VALUE.finditer(output) if m[0].strip() in nums]
                assert all(tr.digest(out[w["span"][0]:w["span"][1]])==w["sha256"] for w in output_spans)
                candidates.append(dict(agent=c.author,step=step,action=citation(context,code_start+l,code_start+b),
                    root_span=[code_start+l,code_start+b],root_sha256=tr.digest(context[code_start+l:code_start+b]),
                    signature=root.signature,print_span=[code_start+print_l,code_start+print_r],terminal_output=c.reply,
                    terminal_step=terminal,survived=bool(survivors),explained=bool(explained),copied_at=copied,
                    observed_value_spans=output_spans,
                    terminal_value_spans=[dict(span=list(span),sha256=tr.digest(h[terminal]["content"][span[0]:span[1]]))
                                          for _,span in survivors],
                    surviving_sha256=sorted(tr.digest(v) for v in final_values),
                    explanation_values_sha256=sorted(tr.digest(v) for v in reason_values),
                    output_sha256=tr.digest(output),source_admits_substitution=nearby is not None,
                    substitution_span=list(nearby.span()) if nearby else None,
                    prior_failed_attempt=failed,diagnosed=diagnosed))
    return dict(candidates=candidates,programs_with_traced_output=reviewed,diagnosed=diagnosed,
                simulation_requested=described_simulation)


def choose(proof,current,arm):
    if arm not in ARMS:
        raise ValueError("Unknown material provenance policy")
    if arm=="control" or not current or proof["simulation_requested"] or (not proof["diagnosed"] and arm!="without_diagnostic"):
        return None
    found=[]
    for r in proof["candidates"]:
        if not (r["source_admits_substitution"] or r["prior_failed_attempt"] is not None or arm=="without_source_check"):
            continue
        if not r["survived"] and arm!="without_outcome_check":
            continue
        if r["agent"]!=current["agent"] and (current["step"] not in r["copied_at"] or not r["source_admits_substitution"]):
            continue
        if r["agent"]==current["agent"] or r["explained"] or current["step"] in r["copied_at"]:
            found.append(r)
    if not found:
        return None
    explained=[r for r in found if r["explained"]]
    pool=explained or found
    if len({(r["agent"],r["step"]) for r in pool})==1:
        return pool[0]
    if len({(r["agent"],r["signature"],r["output_sha256"]) for r in pool})==1:
        return min(pool,key=lambda r:r["step"])
    return None
