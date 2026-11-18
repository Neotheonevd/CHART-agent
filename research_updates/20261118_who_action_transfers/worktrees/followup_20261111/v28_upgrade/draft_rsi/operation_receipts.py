"""Read original request/result pairs from a transcript. Never import or execute transcript code."""
import ast
from dataclasses import dataclass
import re
from urllib.parse import urlsplit, urlunsplit

from . import action_transfers as tr, browser_responsibility as browser, material_provenance as material


SEARCH = {"perform_web_search", "web_search"}
RESULT_ITEM = re.compile(r"^Search Result ([1-9][0-9]*):[ \t]*\r?\n[^\r\n]+\r?\n(https?://[^\s<>]+)[ \t]*\r?$", re.M)
PYTHON = re.compile(r"\x60{3}python(?:3)?[ \t]*\r?\n$", re.I)
ERROR = re.compile(r"^(?:[\w.]+\.)?(NameError|ModuleNotFoundError|FileNotFoundError):\s*([^\r\n]+)\s*\Z", re.M)
DETAIL = {"NameError":re.compile(r"name '([^'\n]+)' is not defined\Z"),
          "ModuleNotFoundError":re.compile(r"No module named '([^'\n]+)'\Z"),
          "FileNotFoundError":re.compile(r"\[Errno 2\] No such file or directory: ['\"]([^'\"\n]+)['\"]\Z")}


def url_identity(value):
    try:
        parts = urlsplit(value)
        if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password:
            return None
        # Keep path, query, case and port. Two different documents on one host must remain distinct.
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", parts.query, parts.fragment))
    except ValueError:
        return None


def ref(history, step, span):
    left, right = span
    text = history[step]["content"]
    if not 0 <= left < right <= len(text):
        raise ValueError("Source span outside the observed event")
    return dict(step=step, start=left, end=right, sha256=tr.digest(text[left:right]))


@dataclass
class Operation:
    kind: str
    step: int
    observed: int
    actor: str
    argument: str
    results: tuple
    action: dict
    returned: dict
    argument_ref: dict
    outcome_refs: tuple
    feedback: dict | None = None
    order_step: int | None = None

    def public(self):
        return dict(kind=self.kind, step=self.step, observed=self.observed, actor=self.actor,
                    argument_sha256=tr.digest(self.argument), result_sha256=[tr.digest(v) for v in self.results],
                    action=self.action, argument_ref=self.argument_ref, returned=self.returned,
                    outcome_refs=list(self.outcome_refs), feedback=self.feedback, order_step=self.order_step)


def search_inputs(tree):
    """Admit straight-line imports, literal inputs and one observed print for each search, in order."""
    functions, modules, names = set(), set(), {}
    issued, printed = [], []

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
            return ("text", node.value, node)
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if not isinstance(node, ast.Call):
            return None
        fn = node.func
        trusted = (isinstance(fn, ast.Name) and fn.id in functions or isinstance(fn, ast.Attribute)
                   and isinstance(fn.value, ast.Name) and fn.value.id in modules and fn.attr in SEARCH)
        if not trusted or any(k.arg not in ("query", "count") for k in node.keywords):
            return None
        keys = {k.arg:k.value for k in node.keywords}
        if len(keys) != len(node.keywords) or len(node.args) + int("query" in keys) != 1:
            return None
        if "count" in keys and not (isinstance(keys["count"], ast.Constant) and type(keys["count"].value) is int):
            return None
        arg = node.args[0] if node.args else keys["query"]
        query = value(arg) if isinstance(arg,(ast.Name,ast.Constant)) else None
        if not query or query[0] != "text":
            return None
        issued.append((query[1], query[2], node, keys["count"].value if "count" in keys else None))
        return ("receipt", len(issued)-1)

    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module == "functions":
            target = functions
            allowed = SEARCH
        elif isinstance(stmt, ast.Import):
            target = modules
            allowed = {"functions"}
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            obj = value(stmt.value)
            if not obj or name in functions | modules | {"print"}:
                return []
            names[name] = obj
            continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value,str):
            continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if not (isinstance(call.func, ast.Name) and call.func.id == "print" and len(call.args) == 1 and not call.keywords):
                return []
            obj = value(call.args[0])
            if not obj or obj[0] != "receipt":
                return []
            printed.append(obj[1])
            continue
        else:
            return []
        for alias in stmt.names:
            local = alias.asname or alias.name
            if alias.name not in allowed or local in functions | modules | names.keys() | {"print"}:
                return []
            target.add(local)
    return issued if printed == list(range(len(issued))) else []


def result_pages(raw, begin):
    groups = []
    payload = raw[begin:]
    headers = list(re.finditer(r"^Search Result \d+:",payload,re.M))
    items = list(RESULT_ITEM.finditer(payload))
    if not items or payload[:items[0].start()].strip() or len(headers) != len(items):
        return []
    for m in items:
        number, url = int(m[1]), url_identity(m[2])
        if number == 1:
            groups.append([])
        if not url or not groups or number != len(groups[-1])+1:
            return []
        groups[-1].append((url, (begin+m.start(2),begin+m.end(2))))
    return groups


def error_argument(tree, kind, detail):
    """Require a unique matching authored operand; a traceback alone cannot locate an agent action."""
    hits = []
    for n in ast.walk(tree):
        if kind == "NameError" and isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == detail:
            hits.append(n)
        elif kind == "ModuleNotFoundError" and isinstance(n, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if any(mod == detail or mod.startswith(detail+".") for mod in modules):
                hits.append(n)
        elif kind == "FileNotFoundError" and isinstance(n, ast.Call) and n.args and material.fname(n.func) in ("open", "read_csv", "read_excel", "read_json"):
            arg = n.args[0]
            if isinstance(arg,ast.Constant) and arg.value == detail:
                hits.append(arg)
    return hits[0] if len(hits) == 1 else None


def terminal_operations(history, t):
    text = history[t.source]["content"]
    if not PYTHON.search(text[:t.span[0]]):
        return []
    code = text[slice(*t.span)]
    if len(code)>65000:
        return []
    try:
        parsed = ast.parse(code)
    except (ValueError, SyntaxError, RecursionError):
        return []
    raw = history[t.reply]["content"]
    header = tr.RESULT.match(raw)
    def owned(node):
        lo, hi = material.source_span(code, node)
        return ref(history, t.source, (t.span[0]+lo,t.span[0]+hi))
    if int(header[1]) != 0:
        if 'Traceback (most recent call last):' not in raw[header.end():]:
            return []
        fail = ERROR.search(raw, header.end())
        if not fail:
            return []
        detail = DETAIL[fail[1]].fullmatch(fail[2].strip())
        node = error_argument(parsed, fail[1], detail[1]) if detail else None
        if node is None:
            return []
        failure = ref(history,t.reply,fail.span(2))
        return [Operation("exception",t.source,t.reply,t.author,detail[1],(fail[1]+":"+detail[1],),
                          owned(node),failure,owned(node),(failure,),feedback=failure)]
    calls = search_inputs(parsed)
    pages = result_pages(raw, header.end()) if calls else []
    if len(calls) != len(pages):
        return []
    operations = []
    for (query, node, action, count), items in zip(calls,pages):
        refs = tuple(ref(history,t.reply,span) for _,span in items)
        # Count is folded into identity; lexical comparison still uses the supplied query alone.
        argument = query if count is None else query+" [count="+str(count)+"]"
        operations.append(Operation("search",t.source,t.reply,t.author,argument,tuple(u for u,_ in items),
                                   owned(action),refs[0],owned(node),refs))
    return operations


def browser_operations(history):
    results = []
    for attempt in browser.attempts(history):
        page, chain = attempt.page, attempt.chain
        if page.op not in ("typed", "clicked") or (page.op == "typed" and not page.echoed_search):
            continue
        url = url_identity(page.url)
        if not url:
            continue
        step = chain.reply
        action = ref(history, step, page.action_span)
        returned = ref(history, step, page.url_span)
        review = attempt.review
        feedback = None
        if review and review.blocked:
            text = history[review.step]["content"]
            # Keep the exact source field that says this attempt made no progress or was looping.
            name = "is_in_loop" if review.looping else "is_progress_being_made"
            try:
                value, start, _ = tr.member(text, len(tr.LEDGER), name)
                mark, left, right = tr.member(text,start,"answer")
                if isinstance(value,dict) and type(mark) is bool and mark == review.looping:
                    feedback = ref(history, review.step, (left,right))
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        results.append(Operation("browser_"+page.op,step,step,chain.recipient,page.argument,(url,),action,
                                returned,action,(returned,),feedback,chain.delivery))
    return results


def collect(history):
    ops = [op for t in tr.transfers(history) if t.kind == "execution" for op in terminal_operations(history,t)]
    ops.extend(browser_operations(history))
    return sorted(ops,key=lambda o:(o.step, o.action["start"]))
