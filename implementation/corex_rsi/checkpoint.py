"""Restore a public inference checkpoint without loading any score/label file."""
import json
from pathlib import Path

from .state import Workspace


def restore(case,path,expected_hash):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value['source_hash']!=case.hash or value['status']!='prepared':
        raise ValueError('Cached checkpoint has a different public case or is incomplete')
    saved=value['workspace']
    ws=Workspace(case)
    ws.premises=saved['premises']
    ws.explanations={h['id']:h for h in saved['explanations']}
    ws.relations=saved['relations']
    ws.evidence=saved['evidence']
    for row in ws.evidence:
        if 'citation_text' not in row:
            row['citation_text']=row.get('text','') or '\n'.join(h['text'] for h in row.get('hits',[]))
    ws.rules=saved['rules']
    ws.generation=saved['generation']
    ws.improvement_memory=saved['improvement_memory']
    ws.events=value['state_events']
    ws.decision=value['decision']
    if ws.hash!=expected_hash:
        raise ValueError('Restored inference checkpoint does not match its frozen hash')
    return ws,value['calls']
