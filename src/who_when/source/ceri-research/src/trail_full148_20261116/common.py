"""Pinned TRAIL helpers. Model inference never imports or reads scoring labels."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.dont_write_bytecode=True
from transport import HTTPConfig,HTTPDiagnosisProvider,UnknownResult,canonical,digest

DATA=ROOT/'inputs/trail_official148_0ffbed9_20261116'
PROMPT_SOURCE=ROOT/'reports/upstream_protocol_sources/trail_run_eval.py'
SCORER_SOURCE=ROOT/'reports/upstream_protocol_sources/trail_calculate_scores.py'
PROMPT_BLOB='41f3049780a07f58f0fdee91953e6e94d285a431'
SCORER_BLOB='4289a1b192996b9c7fe4573db1ae27d5f78a7047'

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def blob(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_name(path.name+'.pending')
    with pending.open('w',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
    os.replace(pending,path)

def normalized_source(path,pin):
    raw=Path(path).read_bytes();options=[raw,raw.replace(b'\r\n',b'\n'),raw.rstrip(b'\r\n')+b'\n',raw.replace(b'\r\n',b'\n').rstrip(b'\r\n')+b'\n']
    valid=[item for item in options if blob(item)==pin]
    if not valid:raise ValueError('Official source pin differs')
    return valid[0].decode('utf-8')

def prompt_function():
    source=normalized_source(PROMPT_SOURCE,PROMPT_BLOB);tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_prompt'];assert len(nodes)==1
    scope={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(PROMPT_SOURCE),'exec'),scope);return scope['get_prompt']

def official_functions(names):
    import re
    import numpy as np
    from typing import Dict,List,Tuple
    source=normalized_source(SCORER_SOURCE,SCORER_BLOB);tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in set(names)]
    assert {n.name for n in nodes}==set(names)
    scope=dict(json=json,re=re,np=np,Dict=Dict,List=List,Tuple=Tuple)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SCORER_SOURCE),'exec'),scope)
    return {name:scope[name] for name in names}

def official_categories():
    tree=ast.parse(normalized_source(SCORER_SOURCE,SCORER_BLOB));main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    value=next(n.value for n in main.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='all_categories' for t in n.targets))
    return ast.literal_eval(value)

def configure():
    from dotenv import dotenv_values
    values=dotenv_values(os.environ.get('COREX_ENV_FILE',r'F:\projects\asi\corex-rsi\.env'),encoding='utf-8-sig')
    key=values.get('DEEPSEEK_API_KEY')
    if not key:raise ValueError('Approved key unavailable')
    if (values.get('DEEPSEEK_API_BASE') or 'https://api.deepseek.com').rstrip('/') not in ('https://api.deepseek.com','https://api.deepseek.com/v1'):raise ValueError('Unexpected endpoint')
    if (values.get('DEEPSEEK_MODEL') or 'deepseek-flash')!='deepseek-flash':raise ValueError('Unexpected model')
    os.environ['DEEPSEEK_API_KEY']=key

def usage(out):
    ledgers=[load(p) for p in Path(out).rglob('api.json')]
    return dict(physical_calls=sum(p['calls'] for p in ledgers),known_tokens=sum(p['used_tokens'] for p in ledgers),
        unknown_reserved_tokens=sum(p['unknown_reserved_tokens'] for p in ledgers),
        rejected_unmetered_reserved_tokens=sum(p.get('rejected_unmetered_reserved_tokens',0) for p in ledgers),actual_cost_cny=None)
