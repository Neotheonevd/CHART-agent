"""Trace explicitly created table columns through recorded CSV writes, reads, and printed results."""
import ast
import csv
from dataclasses import dataclass, replace
from io import StringIO
import posixpath
import re

from . import material_provenance as material


@dataclass(frozen=True)
class Origin:
    step: int
    span: tuple
    kind: str
    field: str = ""
    file: str = ""
    writer: tuple = ()
    reader: tuple = ()


@dataclass
class Frame:
    fields: dict
    selected_by: frozenset = frozenset()


@dataclass(frozen=True)
class Series:
    depends: frozenset = frozenset()
    selected_by: frozenset = frozenset()


EMPTY = Series()
WRITES = {"to_csv","to_excel","to_parquet","write_text","write_bytes","unlink","rename","replace","remove","move","copy","copyfile"}
OPERATIONS = {"min","max","sum","mean","median","idxmax","idxmin","round","count","tolist","astype","dropna"}


def deps(item):
    if isinstance(item, Series):
        return item.depends | item.selected_by
    return frozenset()


def filepath(value):
    if not isinstance(value, str) or not value or "\0" in value or "://" in value:
        return None
    sep = value.replace("\\", "/")
    if ".." in sep.split("/") or len(sep) > 260:
        return None
    return posixpath.normpath(sep)


def python_tree(code):
    if len(code) > 60_000:
        return None
    try:
        tree = ast.parse(code)
        return tree if sum(1 for _ in ast.walk(tree)) <= 3500 else None
    except (SyntaxError, ValueError, RecursionError):
        return None


class TableProgram:
    def __init__(self, code, step, offset, catalog, success):
        self.code, self.step, self.offset = code, step, offset
        self.catalog, self.success = catalog, success
        self.env = {}
        self.imports = {}
        self.prints = []
        self.io = []

    def span(self, node):
        i,j = material.source_span(self.code,node)
        return self.offset+i, self.offset+j

    def constant(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            value = self.env.get(node.id)
            return value if type(value) in (str,int,bool) else None
        return None

    def qualified(self, node):
        if isinstance(node, ast.Name):
            return self.imports.get(node.id, "")
        if isinstance(node, ast.Attribute):
            prefix = self.qualified(node.value)
            return prefix+"."+node.attr if prefix else ""
        return ""

    def origin(self, node, kind):
        return Origin(self.step, self.span(node), kind)

    def columns(self, node):
        if isinstance(node, ast.Name):
            item = self.env.get(node.id)
            return item.fields if isinstance(item,Frame) else None
        if not isinstance(node, ast.Dict):
            return None
        fields = {}
        for k,v in zip(node.keys,node.values):
            key = self.constant(k)
            if type(key) is not str or key in fields:
                return None
            value = self.expr(v)
            fields[key] = frozenset(replace(r,field=key) for r in deps(value))
        return fields

    def csv_data(self, node):
        if not (isinstance(node, ast.Call) and self.qualified(node.func) == "io.StringIO"
                and len(node.args) == 1 and not node.keywords):
            return None
        arg = node.args[0]
        if isinstance(arg,ast.Name):
            arg = self.string_nodes.get(arg.id)
        if not isinstance(arg,ast.Constant) or type(arg.value) is not str or len(arg.value)>40_000:
            return None
        rows = list(csv.reader(StringIO(arg.value.strip())))
        if len(rows)<3 or len(rows[0])<1 or len(set(rows[0]))!=len(rows[0]) or any(len(r)!=len(rows[0]) for r in rows[1:]):
            return None
        ref = self.origin(arg, "literal_csv")
        return Frame({k:frozenset({replace(ref,field=k)}) for k in rows[0]})

    def read(self, node):
        if len(node.args)!=1 or node.keywords:
            return EMPTY
        inline = self.csv_data(node.args[0])
        if inline is not None:
            return inline
        path = filepath(self.constant(node.args[0]))
        fields = self.catalog.get(path)
        if fields is None:
            return EMPTY
        window = (self.step, *self.span(node))
        self.io.append(("linked_read", path))
        return Frame({k:frozenset(replace(o,reader=window) for o in v) for k,v in fields.items()})

    def expr(self, node):
        if isinstance(node, ast.Name):
            return self.env.get(node.id, EMPTY)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node,(ast.List,ast.Tuple)) and len(node.elts)>=2 and material.static_data(node):
            return Series(frozenset({self.origin(node,"literal_column")}))
        if isinstance(node, ast.Dict):
            fields = self.columns(node)
            return Frame(fields) if fields is not None else EMPTY
        if isinstance(node,ast.BinOp):
            if isinstance(node.op,ast.Mult) and isinstance(node.left,ast.List) and material.static_data(node.left):
                count = self.constant(node.right)
                if type(count) is int and len(node.left.elts)>0 and 1<=count<=10000:
                    return Series(frozenset({self.origin(node,"literal_column")}))
            return Series(deps(self.expr(node.left)) | deps(self.expr(node.right)))
        if isinstance(node,(ast.BoolOp,ast.Compare,ast.UnaryOp)):
            inputs = [self.expr(n) for n in ast.iter_child_nodes(node) if isinstance(n,ast.expr)]
            return Series(frozenset().union(*(deps(n) for n in inputs)))
        if isinstance(node,ast.Attribute):
            value = self.expr(node.value)
            if node.attr=="shape":
                return Series(value.selected_by) if isinstance(value,(Frame,Series)) else EMPTY
            if node.attr in {"loc","iloc","dt","month","year","values","date"}:
                return value
            return EMPTY
        if isinstance(node,ast.Subscript):
            base = self.expr(node.value)
            key = self.constant(node.slice)
            if isinstance(base,Frame):
                if type(key) is str:
                    return Series(base.fields.get(key,frozenset()),base.selected_by)
                return Frame(base.fields,base.selected_by | deps(self.expr(node.slice)))
            if isinstance(base,Series):
                return Series(base.depends,base.selected_by | deps(self.expr(node.slice)))
            return EMPTY
        if isinstance(node,ast.Call):
            name = self.qualified(node.func)
            if name=="pandas.read_csv":
                return self.read(node)
            if name=="pandas.DataFrame" and len(node.args)==1 and not node.keywords:
                fields = self.columns(node.args[0])
                return Frame(fields) if fields is not None else EMPTY
            if name in {"pandas.to_datetime","pandas.to_numeric"} and node.args:
                return self.expr(node.args[0])
            if name in {"numpy.random.uniform","numpy.random.normal","numpy.random.randint","numpy.random.choice"}:
                return Series(frozenset({self.origin(node,"random_column")}))
            if isinstance(node.func,ast.Attribute) and node.func.attr in OPERATIONS and not node.args and not node.keywords:
                return Series(deps(self.expr(node.func.value)))
            if isinstance(node.func,ast.Name) and node.func.id in {"round","abs","float","int"} and node.func.id not in self.env and node.args:
                return Series(deps(self.expr(node.args[0])))
        return EMPTY

    def invalidate_io(self, node, known_write=None):
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            name = material.fname(call.func)
            if name=="open":
                mode = self.constant(call.args[1]) if len(call.args)>1 else "r"
                mode = next((self.constant(k.value) for k in call.keywords if k.arg=="mode"),mode)
                if isinstance(mode,str) and not any(x in mode for x in "wax+"):
                    continue
            elif name not in WRITES:
                continue
            # Arbitrary replace on a Series/string and filesystem replace have different receivers.
            if name=="replace" and isinstance(call.func,ast.Attribute) and isinstance(self.expr(call.func.value),(Frame,Series)):
                if isinstance(call.func.value,ast.Name) and call.func.value.id in self.env:
                    continue
            path = filepath(self.constant(call.args[0])) if call.args else None
            if path is None or name in {"rename","replace","move","copy","copyfile","write_text","write_bytes","unlink"}:
                self.catalog.clear()
                if call is not known_write or path is None:
                    self.io.append(("invalidated",None))
            else:
                self.catalog.pop(path,None)
                if call is not known_write:
                    self.io.append(("invalidated",path))

    def write(self, call):
        if not isinstance(call.func,ast.Attribute) or call.func.attr!="to_csv":
            return False
        table = self.expr(call.func.value)
        self.invalidate_io(call,known_write=call)
        path = filepath(self.constant(call.args[0])) if call.args else None
        if path:
            self.io.append(("attempted_write",path,self.span(call)))
        if not self.success or len(call.args)!=1 or not isinstance(table,Frame) or table.selected_by:
            return True
        if any(k.arg!="index" or self.constant(k.value) is not False for k in call.keywords):
            return True
        if not path:
            return True
        # Only roots introduced in this program certify the write; re-exported or mixed unresolved fields abstain.
        writer = (self.step,*self.span(call))
        fields = {k:frozenset(replace(o,file=path,writer=writer) for o in sources if o.step==self.step and not o.file)
                  for k,sources in table.fields.items()}
        if any(fields.values()):
            self.catalog[path] = fields
            self.io.append(("recorded_write",path))
        return True

    def output(self, call):
        if call.keywords or "print" in self.env or "print" in self.imports or not self.success:
            return
        pieces=[]
        for i,arg in enumerate(call.args):
            if i:
                pieces.append(" ")
            for n in arg.values if isinstance(arg,ast.JoinedStr) else [arg]:
                if isinstance(n,ast.Constant) and isinstance(n.value,str):
                    pieces.append(n.value)
                elif isinstance(n,ast.FormattedValue) and n.conversion==-1:
                    pieces.append(deps(self.expr(n.value)))
                else:
                    pieces.append(deps(self.expr(n)))
        where=[i for i,v in enumerate(pieces) if not isinstance(v,str)]
        if len(where)!=1 or not pieces[where[0]]:
            return
        i=where[0]
        self.prints.append(("".join(pieces[:i]),"".join(pieces[i+1:]),pieces[i],self.span(call)))

    def bind(self, target, value, st):
        if isinstance(target,ast.Name):
            self.env[target.id]=value
            self.imports.pop(target.id,None)
            self.string_nodes.pop(target.id,None)
            if isinstance(st.value,ast.Constant) and type(st.value.value) is str:
                self.string_nodes[target.id]=st.value
        elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name):
            table=self.env.get(target.value.id)
            key=self.constant(target.slice)
            if isinstance(table,Frame):
                if isinstance(key,str):
                    table.fields[key]=deps(value)
                else:
                    table.fields.clear()

    def walk(self,tree):
        self.string_nodes={}
        for st in tree.body:
            if isinstance(st,(ast.Import,ast.ImportFrom)):
                for n in st.names:
                    alias=n.asname or n.name.split(".")[0]
                    if alias=="*":
                        self.env.clear()
                        self.imports.clear()
                        self.string_nodes.clear()
                        continue
                    self.env.pop(alias,None)
                    self.string_nodes.pop(alias,None)
                    self.imports[alias]=n.name if isinstance(st,ast.Import) else (st.module or "")+"."+n.name
            elif isinstance(st,(ast.Assign,ast.AnnAssign)):
                self.invalidate_io(st)
                value=self.expr(st.value)
                for target in st.targets if isinstance(st,ast.Assign) else [st.target]:
                    self.bind(target,value,st)
            elif isinstance(st,ast.Expr) and isinstance(st.value,ast.Call):
                call=st.value
                if self.write(call):
                    continue
                self.invalidate_io(call)
                if isinstance(call.func,ast.Name) and call.func.id=="print":
                    self.output(call)
                elif isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name):
                    bound=self.env.get(call.func.value.id)
                    if isinstance(bound,Frame):
                        bound.fields.clear()
            else:
                self.invalidate_io(st)
                if isinstance(st,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                    self.env[st.name]=EMPTY
                    self.imports.pop(st.name,None)
                else:
                    for n in ast.walk(st):
                        if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del)):
                            self.env[n.id]=EMPTY
                            self.imports.pop(n.id,None)
                            self.string_nodes.pop(n.id,None)


ATOM=re.compile(r"(?:[$£€]\s*)?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|\d{1,2}:\d{2}(?:\s*[ap]m)?",re.I)


def inspect(program,tree,output):
    program.walk(tree)
    if not program.prints:
        return []
    # Conditional or duplicate print sites cannot lend their stdout to a different expression.
    prints=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and material.fname(n.func)=="print"]
    result=[]
    for prefix,suffix,roots,span in program.prints:
        if len(prints)>1 and (len(prefix.strip())<4 or sum(v[0]==prefix for v in program.prints)>1):
            continue
        if len(prints)>1 and len(program.prints)!=len(prints):
            continue
        offset=0
        matches=[]
        for raw in output.splitlines(keepends=True):
            line=raw.rstrip("\r\n")
            if line.startswith(prefix) and line.endswith(suffix):
                end=len(line)-len(suffix) if suffix else len(line)
                dynamic=line[len(prefix):end]
                if ATOM.fullmatch(dynamic):
                    right=end+int(suffix.startswith("%"))
                    matches.append((offset+len(prefix),offset+right,line[len(prefix):right]))
            offset+=len(raw)
        if len(matches)==1:
            l,r,value=matches[0]
            result.append(dict(value=value,value_span=(l,r),print_span=span,roots=roots))
    return result
