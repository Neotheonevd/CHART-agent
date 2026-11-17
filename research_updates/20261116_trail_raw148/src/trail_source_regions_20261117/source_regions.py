"""Recover field boundaries from the exact already-public adapter, no labels.

Received input is not authored output. These are structural provenance tags,
not semantic/causal verdicts. Nothing adds source access or discards text.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'trail_collaborator117_20261117'))
from runtime import *

FIELDS=('input.value','output.value','tool.name','tool.description','tool.parameters')


def renderer():
    tree=ast.parse((V28/'v28_rsi/benchmarks.py').read_text(encoding='utf-8'))
    outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='trail_public')
    inner=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='render')
    namespace=dict(json=json);exec(compile(ast.Module(body=[inner],type_ignores=[]),'pinned-public-renderer','exec'),namespace)
    return namespace['render']


def fields_for(attributes,render):
    parts=[];fields=[];cursor=0
    for key in FIELDS:
        if key not in attributes:continue
        text=key+':\n'+render(attributes[key]);start=cursor
        parts.append(text);cursor+=len(text)
        fields.append(dict(field=key,start=start,end=cursor,value_start=start+len(key)+2))
        cursor+=1
    return '\n'.join(parts),fields


def bind_regions(source,events):
    raw=load(source);render=renderer();by_id={e['span_id']:e for e in events};regions={}
    def walk(spans):
        for span in spans:
            sid=span['span_id']
            if sid in by_id:
                a=span.get('span_attributes',{});content,fields=fields_for(a,render)
                assert content==by_id[sid]['content'],'Field renderer differs from public source'
                regions[sid]=dict(kind=a.get('openinference.span.kind'),fields=fields)
            walk(span.get('child_spans',[]))
    walk(raw['spans']);assert set(regions)==set(by_id)
    return regions


def classify(quote,offset,event,region):
    assert event['content'][offset:offset+len(quote)]==quote
    overlap=[]
    for f in region['fields']:
        n=max(0,min(offset+len(quote),f['end'])-max(offset,f['start']))
        if n:overlap.append(dict(field=f['field'],chars=n))
    names={f['field'] for f in overlap}
    if names=={'input.value'}:label='received_input_only'
    elif names=={'output.value'}:label='emitted_output_only'
    elif 'input.value' in names and 'output.value' in names:label='input_and_output'
    elif 'output.value' in names:label='output_and_declaration'
    elif 'input.value' in names:label='input_and_declaration'
    else:label='declaration_or_separator'
    return dict(region=label,field_overlap=overlap)
