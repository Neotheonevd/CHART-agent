"""Lossless JSON-value factoring; no span, text or metadata is filtered.

Repeated long string VALUES receive an explicit shared-text reference. Keys,
IDs, ordering and scalar types are unchanged. Original marker-shaped objects
are escaped so round trips are unambiguous. The original byte formatting is
not preserved; the exact decoded JSON value is.
"""
import json
from collections import Counter

TEXT='$ceri_shared_text';ESCAPE='$ceri_original_object'

def strings(value):
    if isinstance(value,str):yield value
    elif isinstance(value,dict):
        for child in value.values():yield from strings(child)
    elif isinstance(value,list):
        for child in value:yield from strings(child)

def compact(value):return json.dumps(value,ensure_ascii=False,separators=(',',':'))

def pack(value):
    counts=Counter(strings(value));texts=[text for text,count in counts.items() if count>1 and len(text)>=256]
    index={text:'t'+str(i+1) for i,text in enumerate(texts)}
    def encode(node):
        if isinstance(node,str):return {TEXT:index[node]} if node in index else node
        if isinstance(node,list):return [encode(v) for v in node]
        if isinstance(node,dict):
            encoded={k:encode(v) for k,v in node.items()}
            return {ESCAPE:encoded} if set(node) in ({TEXT},{ESCAPE}) else encoded
        return node
    return dict(format='ceri-lossless-json-v1',reading_instructions=
        'Read trace as the original OpenTelemetry JSON. A one-key object '+TEXT+
        ' refers to the exact string value in shared_texts. The same text can occur in multiple distinct spans; '+
        'each occurrence retains its original span and position. '+ESCAPE+
        ' escapes a literal original object and is not a new event. No evidence or span was removed. '+
        'Diagnose actual span IDs; shared-text identifiers are not span IDs.',
        shared_texts={index[text]:text for text in texts},trace=encode(value))

def unpack(packed):
    assert packed['format']=='ceri-lossless-json-v1';table=packed['shared_texts']
    def decode(node):
        if isinstance(node,dict):
            if set(node)=={TEXT}:return table[node[TEXT]]
            if set(node)=={ESCAPE}:return {k:decode(v) for k,v in node[ESCAPE].items()}
            return {k:decode(v) for k,v in node.items()}
        if isinstance(node,list):return [decode(v) for v in node]
        return node
    return decode(packed['trace'])
