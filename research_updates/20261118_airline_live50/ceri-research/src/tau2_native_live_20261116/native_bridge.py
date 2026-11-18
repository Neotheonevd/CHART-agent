"""Audited transport boundary for unmodified tau2 agent/user/orchestrator.

The native SDK network helper is replaced, not the tools/environment/reward.
Pure history/cost helpers are compiled from pinned official source. No LiteLLM
retry, pricing guesses or other provider keys are used.
"""
import ast
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

from native_transport import HTTPConfig,HTTPDiagnosisProvider,canonical,digest

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
NATIVE=ROOT/'src/tau2_v012_40f46d35'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'src/tau2_protocol_20261116/deps'))
sys.path.insert(0,str(NATIVE/'src'))
os.environ['TAU2_DATA_DIR']=str(NATIVE/'data')


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):return __import__('hashlib').sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.pending')
    with pending.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
    os.replace(pending,path)


class StopNativeCase(BaseException):
    """Cannot be swallowed by an upstream ordinary-Exception retry handler."""
    def __init__(self,kind):self.kind=kind;super().__init__(kind)


def configure_key():
    from dotenv import dotenv_values
    values=dotenv_values(os.environ.get('COREX_ENV_FILE',r'F:\projects\asi\corex-rsi\.env'),encoding='utf-8-sig')
    key=values.get('DEEPSEEK_API_KEY')
    if not key:raise ValueError('Authorized DeepSeek credential missing')
    if (values.get('DEEPSEEK_API_BASE') or 'https://api.deepseek.com').rstrip('/') not in ('https://api.deepseek.com','https://api.deepseek.com/v1'):
        raise ValueError('Unexpected endpoint')
    if (values.get('DEEPSEEK_MODEL') or 'deepseek-flash')!='deepseek-flash':raise ValueError('Unexpected model')
    os.environ['DEEPSEEK_API_KEY']=key


def native_imports():
    # Restore ONLY this optional module key. patch.dict(sys.modules) would also
    # discard newly imported native classes on exit and break class identity.
    absent=object();previous=sys.modules.get('polars',absent);sys.modules['polars']=None
    try:
        with patch('dotenv.load_dotenv',return_value=False):
            from loguru import logger
            logger.remove()
            from tau2.data_model import message as messages
            from tau2.domains.telecom.environment import get_environment,get_tasks
            from tau2.data_model.tasks import Task
    finally:
        if previous is absent:sys.modules.pop('polars',None)
        else:sys.modules['polars']=previous
    return types.SimpleNamespace(messages=messages,get_environment=get_environment,get_tasks=get_tasks,Task=Task,logger=logger)


N=native_imports()


def native_helpers():
    file=NATIVE/'src/tau2/utils/llm_utils.py';tree=ast.parse(file.read_text(encoding='utf-8'))
    wanted={'to_litellm_messages','get_cost','get_token_usage'}
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in nodes}==wanted
    namespace=dict(vars(N.messages));namespace.update(json=json,logger=N.logger)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),namespace)
    return {name:namespace[name] for name in wanted}


HELPERS=native_helpers()


def wire_messages(messages):
    # Use native role flipping/history construction. Remove only redundant legacy
    # function name fields and null tool lists, as an API SDK normally normalizes.
    result=HELPERS['to_litellm_messages'](messages)
    for message in result:
        if message.get('tool_calls') is None:message.pop('tool_calls',None)
        for call in message.get('tool_calls',[]):call.pop('name',None)
    return result


class NativeBridge:
    def __init__(self,folder,*,max_calls=130,max_total_tokens=1500000,max_output_tokens=2048,role_caps=None,provider_class=HTTPDiagnosisProvider):
        self.folder=Path(folder);self.role_caps=role_caps or dict(agent=64,user=64,judge=2)
        self.role_counts={role:0 for role in self.role_caps};self.closed=False
        self.provider=provider_class(HTTPConfig(base_url='https://api.deepseek.com',model='deepseek-flash',dry_run=False,
            max_calls=max_calls,max_total_tokens=max_total_tokens,max_output_tokens=max_output_tokens,timeout_seconds=120,
            journal_path=str(self.folder/'api.json'),response_mode='native_message',retain_response_body=True))

    def generate(self,model,messages,tools=None,tool_choice=None,**kwargs):
        if self.closed:raise StopNativeCase('case_already_stopped')
        role=kwargs.get('audit_role')
        if model!='deepseek-flash' or role not in self.role_caps:
            self.closed=True;raise StopNativeCase('unexpected_model_or_role')
        if set(kwargs)-{'audit_role','temperature','seed','num_retries'} or kwargs.get('num_retries',0) not in (0,None):
            self.closed=True;raise StopNativeCase('unexpected_options_or_retry')
        if kwargs.get('temperature',0)!=0:
            self.closed=True;raise StopNativeCase('temperature_changed')
        if self.role_counts[role]>=self.role_caps[role]:
            self.closed=True;raise StopNativeCase('role_call_budget')
        req=dict(messages=wire_messages(messages),audit_role=role)
        if tools:req['tools']=[deepcopy(tool.openai_schema) for tool in tools]
        if tool_choice is not None:req['tool_choice']=tool_choice
        if role=='judge':req['response_format']={'type':'json_object'}
        call=self.folder/'calls'/('call_'+str(self.provider.calls+1).zfill(4)+'_'+role)
        save(call/'REQUEST.json',req)
        save(call/'NATIVE_ARGS.json',dict(role=role,requested_seed=kwargs.get('seed'),seed_forwarded=False,
            reason='seed not a documented DeepSeek chat parameter; native environment seed retained',retry=0))
        try:
            raw=self.provider.generate(req)
            self.role_counts[role]+=1
            credential=os.environ.get('DEEPSEEK_API_KEY')
            if credential and credential in canonical(raw):raise ValueError('Credential echo')
            content=raw.get('content');calls=raw.get('tool_calls') or [];converted=[]
            if not isinstance(calls,list):raise ValueError('Invalid model tool list')
            ids=set()
            for item in calls:
                if not isinstance(item,dict) or item.get('type')!='function':raise ValueError('Invalid model function call')
                key=item.get('id');fn=item.get('function')
                if not isinstance(key,str) or not key or key in ids or not isinstance(fn,dict):raise ValueError('Invalid model function ID')
                ids.add(key);name=fn.get('name');arguments=json.loads(fn['arguments'])
                if not isinstance(name,str) or not name or not isinstance(arguments,dict):raise ValueError('Invalid model function arguments')
                converted.append(N.messages.ToolCall(id=key,name=name,arguments=arguments))
            if content is not None and not isinstance(content,str):raise ValueError('Invalid model content')
            receipt=self.provider.receipts[-1]
            answer=N.messages.AssistantMessage(role='assistant',content=content,tool_calls=converted or None,cost=None,
                usage=receipt.get('usage'),raw_data=dict(response_id=receipt.get('response_id'),model=receipt.get('response_model'),
                    finish_reason=receipt.get('finish_reason'),message=raw))
            answer.validate()
            save(call/'RESULT.json',raw);save(call/'NATIVE_MESSAGE.json',answer.model_dump(mode='json'))
            return answer
        except Exception as exc:
            self.closed=True
            receipt=self.provider.receipts[-1] if self.provider.receipts else {}
            save(call/'ERROR.json',dict(error_type=type(exc).__name__,request_status=receipt.get('status','not_dispatched'),
                retry=False,stop_entire_case=True))
            raise StopNativeCase('transport_or_output_'+type(exc).__name__) from None
        finally:
            save(self.folder/'BRIDGE_STATE.json',dict(role_counts=self.role_counts,closed=self.closed,actual_cost_cny=None,
                unknown_reserved_tokens=self.provider.unknown_reserved_tokens))


class BridgeRouter:
    def __init__(self):self.current=None
    def generate(self,*args,**kwargs):
        if self.current is None:raise StopNativeCase('no_active_case')
        return self.current.generate(*args,**kwargs)


def install_boundary(router):
    if 'tau2.agent.llm_agent' in sys.modules:raise ValueError('Install boundary before importing native model callers')
    module=types.ModuleType('tau2.utils.llm_utils');module.__file__=str(Path(__file__))
    for name,value in HELPERS.items():setattr(module,name,value)
    module.generate=router.generate
    sys.modules['tau2.utils.llm_utils']=module
    from tau2.agent.llm_agent import LLMAgent
    from tau2.user.user_simulator import UserSimulator
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.evaluator import evaluator_nl_assertions as nl
    nl.DEFAULT_LLM_NL_ASSERTIONS='deepseek-flash'
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS=dict(temperature=0,audit_role='judge',num_retries=0)
    from tau2.evaluator.evaluator import evaluate_simulation,EvaluationType
    return types.SimpleNamespace(LLMAgent=LLMAgent,UserSimulator=UserSimulator,Orchestrator=Orchestrator,
        evaluate_simulation=evaluate_simulation,EvaluationType=EvaluationType)
