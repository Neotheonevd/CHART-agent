"""Bounded interpreter for editable improvement programs; no Python exec/eval.

Only two program-owned functions (improve, revise), plain values and explicitly
provided API methods are available. Original v28, environment and budget state
remain outside the program. Source changes alone are not evidence of RSI gain.
"""
import ast
import copy
import hashlib
import json
import operator
import itertools


class ProgramError(ValueError):pass
class Returned(Exception):
    def __init__(self,value):self.value=value


class ImprovementProgram:
    def __init__(self,source,parent=None):
        if not isinstance(source,str) or not 50<=len(source)<=24000:raise ProgramError('Bounded program source required')
        try:tree=ast.parse(source)
        except SyntaxError as exc:raise ProgramError('Invalid program syntax: '+str(exc.msg)) from None
        if len(list(ast.walk(tree)))>4000:raise ProgramError('Program AST too large')
        self.functions={}
        for node in tree.body:
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
            if not isinstance(node,ast.FunctionDef) or node.name not in {'improve','revise'} or node.name in self.functions:
                raise ProgramError('Program contains only improve(ctx,api) and revise(ctx,api)')
            if node.decorator_list or node.args.defaults or node.args.kw_defaults or node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs:
                raise ProgramError('Simple function signatures required')
            if [a.arg for a in node.args.args]!=['ctx','api']:raise ProgramError('Functions must take ctx, api')
            self.functions[node.name]=node
        if set(self.functions)!={'improve','revise'}:raise ProgramError('Both task improvement and self-revision must be program-owned')
        allowed=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.Assign,ast.AugAssign,ast.Expr,
            ast.If,ast.For,ast.Break,ast.Continue,ast.Pass,ast.Name,ast.Load,ast.Store,ast.Constant,ast.List,ast.Tuple,
            ast.Dict,ast.Set,ast.Subscript,ast.Slice,ast.Attribute,ast.Call,ast.keyword,ast.BinOp,ast.UnaryOp,ast.BoolOp,
            ast.Compare,ast.IfExp,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp,ast.Lambda,ast.comprehension,
            ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Not,ast.USub,ast.UAdd,ast.And,ast.Or,
            ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.In,ast.NotIn,ast.Is,ast.IsNot)
        for node in ast.walk(tree):
            if not isinstance(node,allowed):raise ProgramError('Unsupported syntax '+type(node).__name__)
            if isinstance(node,(ast.Name,ast.arg)) and (getattr(node,'id',getattr(node,'arg','')).startswith('_')):
                raise ProgramError('Private names unavailable')
            if isinstance(node,ast.Attribute) and node.attr.startswith('_'):raise ProgramError('Private attributes unavailable')
            if isinstance(node,ast.FunctionDef) and node.name.startswith('_'):raise ProgramError('Private function names unavailable')
            if isinstance(node,(ast.FunctionDef,ast.Lambda)) and (node.args.defaults or node.args.kw_defaults or node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs):
                raise ProgramError('Simple helper/lambda signatures required')
            if isinstance(node,ast.Constant) and isinstance(node.value,str) and len(node.value)>16000:raise ProgramError('Literal too large')
            if isinstance(node,ast.comprehension) and node.is_async:raise ProgramError('Async unavailable')
        self.source,self.parent,self.tree=source,parent,tree
        self.hash=hashlib.sha256(source.encode('utf-8')).hexdigest()

    def function_hash(self,name):
        return hashlib.sha256(ast.dump(self.functions[name],include_attributes=False).encode()).hexdigest()

    def logic_hash(self,name):
        class StripLiterals(ast.NodeTransformer):
            def visit_Constant(self,node):return ast.copy_location(ast.Constant(value='literal'),node)
        body=StripLiterals().visit(copy.deepcopy(self.functions[name]))
        return hashlib.sha256(ast.dump(body,include_attributes=False).encode()).hexdigest()

    def task_depends_on_input(self):
        return any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in {'ctx','api'} for n in ast.walk(self.functions['improve']))

    def freeze_revision(self,seed):
        """Ablation: let task code change while retaining the same meta code."""
        tree=copy.deepcopy(self.tree)
        tree.body=[copy.deepcopy(seed.functions['revise']) if isinstance(n,ast.FunctionDef) and n.name=='revise' else n for n in tree.body]
        return ImprovementProgram(ast.unparse(tree),self.parent)

    def run(self,name,context,api,steps=12000):
        engine=Interpreter(self,api,steps)
        result=engine.invoke(name,copy.deepcopy(context),0)
        try:json.dumps(result,ensure_ascii=False,allow_nan=False)
        except (TypeError,ValueError):raise ProgramError('Program result must be plain JSON') from None
        return result


class BreakLoop(Exception):pass
class ContinueLoop(Exception):pass


class Interpreter:
    def __init__(self,program,api,steps):
        self.program,self.api,self.remaining=program,api,steps
        self.local_depth=0
        self.builtins={'len':len,'str':str,'int':int,'float':float,'bool':bool,'list':list,'dict':dict,'set':set,
            'tuple':tuple,'sorted':sorted,'min':min,'max':max,'sum':sum,'abs':abs,'enumerate':enumerate,
            'reversed':reversed,'zip':zip,'isinstance':isinstance,'all':all,'any':any,'range':lambda *a:range(*a) if len(range(*a))<=256 else self.fail('Range limit')}
        self.builtins['combinations']=lambda seq,k:itertools.combinations(seq,k) if len(seq)<=16 and 0<=k<=4 else self.fail('Combination limit')

    def fail(self,message):raise ProgramError(message)
    def tick(self):
        self.remaining-=1
        if self.remaining<0:self.fail('Program instruction budget exhausted')

    def invoke(self,name,ctx,depth):
        if depth>6:self.fail('Program call depth exceeded')
        env={'ctx':ctx,'api':self.api,**self.builtins}
        env.update({key:(lambda c,a,key=key:self.invoke(key,c,depth+1)) for key in self.program.functions})
        try:self.block(self.program.functions[name].body,env)
        except Returned as done:return done.value
        return None

    def assign(self,node,value,env):
        if isinstance(node,ast.Name):
            if node.id in self.builtins or node.id in {'api','improve','revise'}:self.fail('Protected binding')
            env[node.id]=value
        elif isinstance(node,(ast.Tuple,ast.List)):
            if len(node.elts)!=len(value):self.fail('Unpacking size')
            for target,item in zip(node.elts,value):self.assign(target,item,env)
        elif isinstance(node,ast.Subscript):
            target=self.value(node.value,env)
            if not isinstance(target,(dict,list)):self.fail('Only local plain values are mutable')
            target[self.value(node.slice,env)]=value
        else:self.fail('Unsupported assignment target')

    def local_function(self,node,closure_env):
        names=[a.arg for a in node.args.args]
        def function(*args,**kwargs):
            self.tick();self.local_depth+=1
            try:
                if self.local_depth>8:self.fail('Helper call depth exceeded')
                if len(args)>len(names) or any(k not in names for k in kwargs):self.fail('Helper arguments')
                scope=dict(closure_env);scope.update(zip(names,args));scope.update(kwargs)
                if any(n not in scope for n in names):self.fail('Missing helper argument')
                if isinstance(node,ast.Lambda):return self.value(node.body,scope)
                try:self.block(node.body,scope)
                except Returned as done:return done.value
                return None
            finally:self.local_depth-=1
        return function

    def block(self,nodes,env):
        for node in nodes:
            self.tick()
            if isinstance(node,ast.Return):raise Returned(self.value(node.value,env) if node.value else None)
            if isinstance(node,ast.Assign):
                value=self.value(node.value,env)
                for target in node.targets:self.assign(target,value,env)
            elif isinstance(node,ast.AugAssign):self.assign(node.target,self.binary(node.op,self.value(node.target,env),self.value(node.value,env)),env)
            elif isinstance(node,ast.Expr):self.value(node.value,env)
            elif isinstance(node,ast.If):self.block(node.body if self.value(node.test,env) else node.orelse,env)
            elif isinstance(node,ast.For):
                broken=False
                for item in self.value(node.iter,env):
                    self.tick();self.assign(node.target,item,env)
                    try:self.block(node.body,env)
                    except ContinueLoop:continue
                    except BreakLoop:broken=True;break
                if not broken:self.block(node.orelse,env)
            elif isinstance(node,ast.Break):raise BreakLoop()
            elif isinstance(node,ast.Continue):raise ContinueLoop()
            elif isinstance(node,ast.FunctionDef):env[node.name]=self.local_function(node,env)
            elif not isinstance(node,ast.Pass):self.fail('Unsupported statement')

    def binary(self,op,a,b):
        if isinstance(op,ast.Mult):
            if isinstance(a,(str,list,tuple)) and isinstance(b,int) and len(a)*max(b,0)>500000:self.fail('Allocation limit')
            if isinstance(b,(str,list,tuple)) and isinstance(a,int) and len(b)*max(a,0)>500000:self.fail('Allocation limit')
        if isinstance(op,ast.Add) and isinstance(a,(str,list,tuple)) and len(a)+len(b)>500000:self.fail('Allocation limit')
        operations={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
        return operations[type(op)](a,b)

    def value(self,node,env):
        self.tick()
        if isinstance(node,ast.Constant):return node.value
        if isinstance(node,ast.Name):
            if node.id not in env:self.fail('Unavailable name '+node.id)
            return env[node.id]
        if isinstance(node,ast.Lambda):return self.local_function(node,env)
        if isinstance(node,(ast.List,ast.Tuple,ast.Set)):
            values=[self.value(n,env) for n in node.elts]
            return values if isinstance(node,ast.List) else tuple(values) if isinstance(node,ast.Tuple) else set(values)
        if isinstance(node,ast.Dict):
            if any(k is None for k in node.keys):self.fail('Dict unpacking unavailable')
            return {self.value(k,env):self.value(v,env) for k,v in zip(node.keys,node.values)}
        if isinstance(node,ast.Slice):return slice(*(self.value(v,env) if v else None for v in (node.lower,node.upper,node.step)))
        if isinstance(node,ast.Subscript):return self.value(node.value,env)[self.value(node.slice,env)]
        if isinstance(node,ast.Attribute):
            obj=self.value(node.value,env)
            if obj is self.api and node.attr in self.api.public_methods:return getattr(obj,node.attr)
            allowed={dict:{'get','items','keys','values','copy','setdefault','update','pop'},
                     list:{'append','extend','count','index','copy','sort','pop','remove'},
                     set:{'add','update','discard','union','intersection','difference'},
                     str:{'strip','lower','upper','startswith','endswith','split','splitlines','join','replace','find','count','isdigit'}}
            if type(obj) in allowed and node.attr in allowed[type(obj)]:return getattr(obj,node.attr)
            self.fail('Attribute unavailable '+node.attr)
        if isinstance(node,ast.Call):
            if any(k.arg is None for k in node.keywords) or any(isinstance(a,ast.Starred) for a in node.args):self.fail('Call unpacking unavailable')
            fn=self.value(node.func,env);args=[self.value(a,env) for a in node.args];kw={k.arg:self.value(k.value,env) for k in node.keywords}
            if not callable(fn):self.fail('Not callable')
            value=fn(*args,**kw)
            if isinstance(value,(str,list,dict,tuple,set)) and len(value)>500000:self.fail('Result allocation limit')
            return value
        if isinstance(node,ast.IfExp):return self.value(node.body if self.value(node.test,env) else node.orelse,env)
        if isinstance(node,ast.BinOp):return self.binary(node.op,self.value(node.left,env),self.value(node.right,env))
        if isinstance(node,ast.UnaryOp):
            value=self.value(node.operand,env)
            return not value if isinstance(node.op,ast.Not) else -value if isinstance(node.op,ast.USub) else +value
        if isinstance(node,ast.BoolOp):
            for part in node.values:
                value=self.value(part,env)
                if isinstance(node.op,ast.And) and not value:return value
                if isinstance(node.op,ast.Or) and value:return value
            return value
        if isinstance(node,ast.Compare):
            left=self.value(node.left,env)
            ops={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,
                 ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b,ast.Is:operator.is_,ast.IsNot:operator.is_not}
            for op,right in zip(node.ops,node.comparators):
                right=self.value(right,env)
                if not ops[type(op)](left,right):return False
                left=right
            return True
        if isinstance(node,ast.GeneratorExp):
            scope=dict(env)
            def generate(index):
                self.tick()
                if index==len(node.generators):yield self.value(node.elt,scope);return
                gen=node.generators[index]
                for item in self.value(gen.iter,scope):
                    self.tick();self.assign(gen.target,item,scope)
                    if all(self.value(condition,scope) for condition in gen.ifs):yield from generate(index+1)
            return generate(0)
        if isinstance(node,(ast.ListComp,ast.SetComp,ast.DictComp)):
            result=[];scope=dict(env)
            def collect(index):
                self.tick()
                if index==len(node.generators):
                    result.append((self.value(node.key,scope),self.value(node.value,scope)) if isinstance(node,ast.DictComp) else self.value(node.elt,scope));return
                gen=node.generators[index]
                for item in self.value(gen.iter,scope):
                    self.tick();self.assign(gen.target,item,scope)
                    if all(self.value(condition,scope) for condition in gen.ifs):collect(index+1)
            collect(0)
            return dict(result) if isinstance(node,ast.DictComp) else set(result) if isinstance(node,ast.SetComp) else result
        self.fail('Unsupported expression '+type(node).__name__)
