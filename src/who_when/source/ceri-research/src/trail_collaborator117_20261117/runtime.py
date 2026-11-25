"""Execute reviewed upstream functions/classes without its machine-local CLI.

All diagnosis, source reading, edits, prompts, Model accounting, exact-request
coupling and policy feedback are compiled verbatim from main3166604. Only the
network/storage boundary and first-uncertainty stop are local replacements.
"""
import ast
import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace
import uuid

LOCAL=Path(__file__).resolve().parent
sys.path.insert(0,str(LOCAL.parent/'trail_full148_20261116'))
from common import ROOT,DATA,load,save,sha,blob,configure
from transport import HTTPConfig as BaseConfig,HTTPDiagnosisProvider as BaseProvider

UPSTREAM=LOCAL.parent/'upstream_3166604';V28=UPSTREAM/'v28_upgrade'
SOURCE_SELECTION={
    'v28_upgrade/v28_rsi/core.py':['canonical','digest','FORBIDDEN_GOLD','reject_gold'],
    'v28_upgrade/v28_rsi/additive_io.py':['durable_save'],
    'v28_upgrade/v28_rsi/benchmarks.py':['trail_public'],
    'v28_upgrade/v28_rsi/trail_native.py':['CATEGORIES','native_events','validate_native_output','_normalize','native_metrics','summarize_native'],
    'v28_upgrade/v28_rsi/trail_relations.py':['ARTIFACT','trace_structure','relation_edges'],
    'v28_upgrade/run_trail_framework_pilot.py':['FINAL','CALIBRATION','ask','span_windows'],
    'v28_upgrade/run_three_capability_trial.py':['Model'],
    'v28_upgrade/run_who184_accumulation.py':['Gate'],
    'v28_upgrade/run_who184_guarded.py':['GuardedGate'],
    'v28_upgrade/run_executable_skill_trial.py':['PersistentGate'],
    'v28_upgrade/run_skill_stream.py':['StreamGate'],
    'v28_upgrade/run_trail_role_full.py':['ARMS','N','CASE_TOKENS','READ_SLOTS','MAX_PAIRED_TESTS','BLOCK','MAX_RECORDS','MAX_REQUESTS','MODES','EDGE_TYPES','SIGNAL',
        'RELATION','LOCAL','RELATION_ADDENDUM','COMPARE','RESOLVE','FIND_MISSED','PAIR_COMPARE','ADD_ONLY',
        'catalog_for','entries','pack_candidates','semantic_edges','read_original','reader','native','update_draft','local_floor','case_run'],
}


@dataclass(frozen=True)
class HTTPConfig(BaseConfig):
    response_mode:str='json_object'


def selected_nodes(path,names):
    wanted=set(names);nodes=[];found=set()
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in wanted:
            nodes.append(node);found.add(node.name)
        elif isinstance(node,ast.Assign):
            named={t.id for t in node.targets if isinstance(t,ast.Name)}&wanted
            if named:nodes.append(node);found|=named
    assert found==wanted,(str(path),wanted-found)
    return nodes


def build(unknown_hashes=(),max_calls=1170,max_tokens=30000000):
    ns=dict(__name__='upstream_trail_runtime',json=json,os=os,Path=Path,re=re,copy=copy,hashlib=hashlib,
        threading=threading,time=time,uuid=uuid,read=load,sha=sha,HTTPConfig=HTTPConfig,
        MAX_CALLS=max_calls,MAX_TOKENS=max_tokens,unknowns=lambda:set(unknown_hashes))
    for rel,names in SOURCE_SELECTION.items():
        path=UPSTREAM/rel
        exec(compile(ast.Module(body=selected_nodes(path,names),type_ignores=[]),str(path),'exec'),ns)
        if rel.endswith('additive_io.py'):ns['save']=ns['durable_save']
        if rel.endswith('core.py'):
            tree=ast.parse((UPSTREAM/'upgrade_v2/runtime/http_provider.py').read_text(encoding='utf-8'))
            klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HTTPDiagnosisProvider')
            fn=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
            scope=dict(canonical=ns['canonical']);exec(compile(ast.Module(body=[fn],type_ignores=[]),'original_http_prepare','exec'),scope)
            original_prepare=scope['prepare']
            class Provider(BaseProvider):
                def prepare(self,request):
                    actual=super().prepare(request)
                    assert actual==original_prepare(self,request),'Wire body differs from collaborator protocol'
                    return actual
                def _persist(self):
                    if self.journal_path is not None and not self.config.dry_run:ns['durable_save'](self.journal_path,self.accounting())
            ns['HTTPDiagnosisProvider']=Provider
            def provider(folder,calls,tokens,timeout_seconds=60,max_output_tokens=4096):
                return Provider(HTTPConfig(dry_run=False,max_calls=calls,max_total_tokens=tokens,max_output_tokens=max_output_tokens,
                    timeout_seconds=timeout_seconds,journal_path=str(folder/'api.json'),retain_response_body=True))
            ns['provider']=provider
        if names==['Gate']:
            ns['transport']=SimpleNamespace(Gate=ns['Gate'],HTTPConfig=HTTPConfig,HTTPDiagnosisProvider=ns['HTTPDiagnosisProvider'],os=os,provider=ns['provider'])
        if names==['GuardedGate']:ns['base']=SimpleNamespace(transport=SimpleNamespace(GuardedGate=ns['GuardedGate']))
        if names==['PersistentGate']:ns['previous']=SimpleNamespace(PersistentGate=ns['PersistentGate'])
    original=ns['StreamGate']
    class StrictGate(original):
        def generate(self,folder,request,output=4096):
            try:return super().generate(folder,request,output)
            except OSError:
                self.stop=True;raise
            finally:
                journal=folder/'api.json'
                if journal.exists():
                    receipts=load(journal).get('receipts',[])
                    if any(r.get('status') in ('UNKNOWN','IN_FLIGHT','REJECTED_INPUT_LIMIT') or r.get('budget_overrun') for r in receipts):
                        self.stop=True
                        ns['save'](self.out/'STOP_AFTER_UNCERTAINTY.json',dict(folder=str(folder.relative_to(self.out)),retry=False))
    ns['StrictGate']=StrictGate
    return SimpleNamespace(**ns)


def source_pins():
    paths=list(SOURCE_SELECTION)+['upgrade_v2/runtime/http_provider.py']
    return {rel:dict(sha256=sha(UPSTREAM/rel),selected_names=SOURCE_SELECTION.get(rel,['HTTPDiagnosisProvider.prepare'])) for rel in paths}
