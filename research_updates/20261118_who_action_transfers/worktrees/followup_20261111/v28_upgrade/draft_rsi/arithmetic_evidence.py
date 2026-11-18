"""Verify numeric outputs from bounded arithmetic syntax and the original terminal transcript."""
import ast
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import operator
import re
import statistics

from . import material_provenance as material


NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w|\.\d)")
SCIENTIFIC = {"statistics", "numpy"}
FUNCTIONS = {"statistics": {"mean", "median", "stdev", "pstdev", "variance", "pvariance"},
             "numpy": {"array", "mean", "median", "std", "sum", "min", "max", "abs", "round"}}
BUILTINS = {"sum", "min", "max", "len", "abs", "round"}
REDUCE = {"sum": sum, "min": min, "max": max, "len": len, "mean": statistics.mean,
          "median": statistics.median, "stdev": statistics.stdev, "pstdev": statistics.pstdev,
          "variance": statistics.variance, "pvariance": statistics.pvariance}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNKNOWN = object()


def number(text):
    try:
        value = Decimal(text.replace(",", ""))
        return value if value.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def locations(text):
    return [(number(m[0]), m.span()) for m in NUMBER.finditer(text)]


def ordered(text, values):
    """All supplied observations must appear in order within one identifiable passage."""
    wanted = [number(str(v)) for v in values]
    if len(set(wanted)) < 2:
        return None
    found = locations(text)
    for start, (value, span) in enumerate(found):
        if value != wanted[0]:
            continue
        i = 1
        for v, pos in found[start+1:]:
            if pos[1]-span[0] > 2400:
                break
            if v == wanted[i]:
                i += 1
                if i == len(wanted):
                    return span[0], pos[1]
    return None


def scalar(x):
    return type(x) in (int, float) and abs(x) < 1e100 and math.isfinite(x)


def literal(node):
    if isinstance(node, ast.Constant) and scalar(node.value):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = literal(node.operand)
        if scalar(v):
            return -v if isinstance(node.op, ast.USub) else v
    return UNKNOWN


@dataclass(frozen=True)
class Cell:
    value: object
    roots: frozenset = frozenset()


class Arithmetic:
    """Only numbers and literal vectors enter these operators. No trace-defined callable is invoked."""
    def __init__(self, source, alteration=None):
        self.source = source
        self.alteration = alteration
        self.values = {}
        self.bindings = {}
        self.roots = {}
        self.outputs = {}

    def bind_import(self, st):
        for name in st.names:
            if isinstance(st, ast.Import):
                alias, binding = name.asname or name.name, (name.name, "")
                known = name.name in SCIENTIFIC
            else:
                alias, binding = name.asname or name.name, (st.module, name.name)
                known = not st.level and name.name in FUNCTIONS.get(st.module, ())
            if alias == "*":
                raise ValueError("Unbounded import binding")
            self.values[alias] = Cell(UNKNOWN)
            self.bindings[alias] = binding if known else None

    def function(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.bindings:
                return self.bindings[node.id]
            if node.id not in self.values and node.id in BUILTINS:
                return "builtins", node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = self.bindings.get(node.value.id)
            if owner and not owner[1] and node.attr in FUNCTIONS.get(owner[0], ()):
                return owner[0], node.attr
        return None

    def apply(self, node):
        target = self.function(node.func)
        if not target:
            return Cell(UNKNOWN)
        module, name = target
        args = [self.expr(a) for a in node.args]
        if not args or any(a.value is UNKNOWN for a in args):
            return Cell(UNKNOWN)
        roots = frozenset().union(*(a.roots for a in args))
        first = args[0].value
        if module == "numpy" and name == "std":
            if len(args) != 1 or len(node.keywords) > 1 or any(k.arg != "ddof" for k in node.keywords):
                return Cell(UNKNOWN)
            ddof = literal(node.keywords[0].value) if node.keywords else 0
            if type(ddof) is not int or ddof not in (0, 1) or type(first) is not tuple:
                return Cell(UNKNOWN)
            result = (statistics.pstdev if ddof == 0 else statistics.stdev)(first)
        elif node.keywords:
            return Cell(UNKNOWN)
        elif name == "array" and len(args) == 1 and type(first) is tuple:
            return args[0]
        elif name == "round" and scalar(first) and len(args) in (1, 2):
            if len(args) == 2 and (type(args[1].value) is not int or abs(args[1].value) > 15):
                return Cell(UNKNOWN)
            if module == "numpy":
                return Cell(UNKNOWN)  # NumPy's rounding can differ from the Python scalar operation.
            result = round(*(a.value for a in args))
        elif name == "abs" and len(args) == 1 and scalar(first):
            result = abs(first)
        elif name in REDUCE and len(args) == 1 and type(first) is tuple:
            result = REDUCE[name](first)
        else:
            return Cell(UNKNOWN)
        return Cell(result, roots) if scalar(result) else Cell(UNKNOWN)

    def expr(self, node):
        v = literal(node)
        if v is not UNKNOWN:
            return Cell(v)
        if isinstance(node, ast.Name):
            return self.values.get(node.id, Cell(UNKNOWN))
        if isinstance(node, (ast.List, ast.Tuple)) and 2 <= len(node.elts) <= 128:
            values = tuple(literal(n) for n in node.elts)
            if not all(scalar(v) for v in values):
                return Cell(UNKNOWN)
            span = material.source_span(self.source, node)
            self.roots[span] = values
            if self.alteration and self.alteration[0] == span:
                i = self.alteration[1]
                data = list(values)
                prior = data[i]
                magnitude = abs(prior)//8 if type(prior) is int else abs(prior)/8
                data[i] += max(1, magnitude)
                values = tuple(data)
            return Cell(values, frozenset({span}))
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, right = self.expr(node.left), self.expr(node.right)
            if scalar(left.value) and scalar(right.value):
                result = BINARY[type(node.op)](left.value, right.value)
                return Cell(result, left.roots | right.roots) if scalar(result) else Cell(UNKNOWN)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            cell = self.expr(node.operand)
            if scalar(cell.value):
                return Cell(-cell.value if isinstance(node.op, ast.USub) else cell.value, cell.roots)
        if isinstance(node, ast.Call):
            return self.apply(node)
        return Cell(UNKNOWN)

    def printable(self, node):
        if isinstance(node, ast.Constant) and type(node.value) is str:
            return [(node.value, frozenset())] if len(node.value) <= 1000 else None
        if isinstance(node, ast.JoinedStr):
            parts = []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    got = self.printable(part)
                    if got is None:
                        return None
                    parts.extend(got)
                    continue
                if not isinstance(part, ast.FormattedValue) or part.conversion != -1:
                    return None
                fmt = part.format_spec
                if fmt is not None and (not isinstance(fmt, ast.JoinedStr) or len(fmt.values) != 1
                        or not isinstance(fmt.values[0], ast.Constant) or not re.fullmatch(r"\.\d{1,2}f",fmt.values[0].value)):
                    return None
                cell = self.expr(part.value)
                if not scalar(cell.value):
                    return None
                parts.append((format(cell.value, fmt.values[0].value if fmt else ""), cell.roots))
            return parts
        cell = self.expr(node)
        return [(str(cell.value), cell.roots)] if scalar(cell.value) else None

    def inspect(self, tree):
        for st in tree.body:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                self.bind_import(st)
            elif isinstance(st, (ast.Assign, ast.AnnAssign)):
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                if not st.value or not all(isinstance(t, ast.Name) for t in targets):
                    return False
                # Unrecognised calls or mutations elsewhere may invalidate an alias; abstain on the whole program.
                if any(isinstance(n, ast.Call) and not self.function(n.func) for n in ast.walk(st.value)):
                    return False
                value = self.expr(st.value)
                for target in targets:
                    self.values[target.id] = value
                    self.bindings.pop(target.id, None)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                call = st.value
                if not (isinstance(call.func, ast.Name) and call.func.id == "print" and "print" not in self.values
                        and not call.keywords):
                    return False
                parts = []
                for i, arg in enumerate(call.args):
                    items = self.printable(arg)
                    if items is None:
                        return False
                    if i:
                        parts.append((" ", frozenset()))
                    parts.extend(items)
                self.outputs[material.source_span(self.source,call)] = parts
            elif not (isinstance(st,ast.Pass) or isinstance(st,ast.Expr) and isinstance(st.value,ast.Constant)):
                return False
        return True


def verify(source, output):
    """Match each rendered line and intervene on each vector before crediting its displayed number."""
    if len(source) > 30_000 or len(output) > 25_000:
        return []
    try:
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 1800:
            return []
        nominal = Arithmetic(source)
        if not nominal.inspect(tree) or not nominal.roots or len(nominal.roots) > 20:
            return []
        printed = [p for p in output.splitlines(keepends=True)]
        if len(printed) != len(nominal.outputs):
            return []
        for line, parts in zip(printed, nominal.outputs.values()):
            if line.rstrip("\r\n") != "".join(t for t,_ in parts):
                return []
        altered = {}
        for root, values in nominal.roots.items():
            for i in dict.fromkeys((0,len(values)-1)):
                run = Arithmetic(source, (root, i))
                if run.inspect(tree):
                    altered[root,i] = run.outputs
        rows = []
        start = 0
        for (span,parts), line in zip(nominal.outputs.items(), printed):
            cursor = start
            for j,(text,roots) in enumerate(parts):
                if roots and number(text) is not None:
                    effect = {root:next((i for (r,i),prints in altered.items()
                                         if r == root and number(prints[span][j][0]) != number(text)),None) for root in roots}
                    if all(i is not None for i in effect.values()):
                        rows.append(dict(print_span=span, value_span=(cursor,cursor+len(text)),
                                         value=text, roots=[(r,nominal.roots[r],i) for r,i in sorted(effect.items())]))
                cursor += len(text)
            start += len(line)
        return rows
    except (ValueError, ArithmeticError, TypeError, SyntaxError, RecursionError):
        return []
