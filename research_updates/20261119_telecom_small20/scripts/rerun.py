"""Prepare and run the frozen Telecom small study in a new directory, without earlier private rollouts."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(data): return sha256(data).hexdigest()


def output_path(root,name):
    target=(root/name).resolve()
    if not target.is_relative_to(root.resolve()): raise ValueError('Unexpected path '+name)
    return target


def put(target,data):
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as file: file.write(data)


def prepare(args):
    work=args.work.resolve(); work.mkdir(parents=True,exist_ok=False)
    packet=json.loads((args.packet/'RERUN_INPUTS.json').read_bytes())
    sources=packet['research_sources']
    for name,code in sources.items():
        assert name.endswith('.py') and name.startswith(('corex-rsi/scripts/','ceri-research/src/'))
        put(output_path(work,name),code.encode('utf8'))
    combined=work/'ceri-research/src'
    for kind,target_dir,source_dir in [('official','tau2_v012_40f46d35',args.official),('ceri','ceri_upstream_clean_3166604_20261117',args.ceri)]:
        assert source_dir.is_dir()
        for name,pin in packet['external_source_sha256'][kind].items():
            data=output_path(source_dir,name).read_bytes().replace(b'\r\n',b'\n')
            if digest(data)!=pin: raise ValueError('Upstream content differs at '+kind+'/'+name)
            put(output_path(combined/target_dir,name),data)
    dst=work/'corex-rsi/runs/tau2_telecom_transfer20_20261119_01'
    for name in ('PROTOCOL.json','PROTOCOL_FROZEN.json'):
        put(dst/name,(args.packet/name).read_bytes())
    policy_file=output_path(combined/'ceri_upstream_clean_3166604_20261117',packet['source_constant_file'])
    constants={digest(k.value.encode()):k.value for k in ast.walk(ast.parse(policy_file.read_text(encoding='utf8'))) if isinstance(k,ast.Constant) and isinstance(k.value,str)}
    def decode(v):
        if isinstance(v,list): return [decode(x) for x in v]
        if isinstance(v,dict):
            if set(v)=={'source_constant_sha256'}: return constants[v['source_constant_sha256']]
            return {k:decode(x) for k,x in v.items()}
        return v
    raw=json.dumps(decode(packet['deployment']),ensure_ascii=False,indent=2).encode()
    pin=json.loads((dst/'PROTOCOL.json').read_bytes())['training']['state_sha256']
    state=next(x for x in (raw,raw.replace(b'\n',b'\r\n')) if digest(x)==pin)
    put(dst/'DEPLOYMENT_STATE.json',state)
    put(work/'runtime.json',json.dumps(dict(dependencies=str(args.dependencies.resolve()) if args.dependencies else None)).encode())
    invoke(work,['prepare'])


def invoke(work,options,env_file=None):
    conf=json.loads((work/'runtime.json').read_bytes())
    env=os.environ.copy(); env.pop('PYTHONPATH',None); env.pop('DEEPSEEK_API_KEY',None); env.pop('COREX_ENV_FILE',None)
    env.update(COREX_RESEARCH_ROOT=str(work/'corex-rsi'),CERI_HISTORY_ROOT=str(work/'ceri-research'))
    if conf['dependencies']: env['PYTHONPATH']=conf['dependencies']
    if env_file: env['COREX_ENV_FILE']=str(env_file.resolve(strict=True))
    entry=work/'corex-rsi/scripts/telecom_transfer_20261119/portable_case.py'
    subprocess.run([sys.executable,'-X','utf8','-B',str(entry),*options],env=env,cwd=work,check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(); sub=cli.add_subparsers(dest='action',required=True)
    staging=sub.add_parser('prepare'); staging.add_argument('--packet',type=Path,default=Path(__file__).resolve().parent.parent)
    staging.add_argument('--official',type=Path,required=True); staging.add_argument('--ceri',type=Path,required=True)
    staging.add_argument('--work',type=Path,required=True); staging.add_argument('--dependencies',type=Path)
    running=sub.add_parser('run'); running.add_argument('--work',type=Path,required=True)
    running.add_argument('--env-file',type=Path,required=True); running.add_argument('--ordinal',type=int,choices=range(1,21))
    args=cli.parse_args()
    if args.action=='prepare': prepare(args)
    else: invoke(args.work.resolve(),['run']+(['--ordinal',str(args.ordinal)] if args.ordinal else []),args.env_file)
