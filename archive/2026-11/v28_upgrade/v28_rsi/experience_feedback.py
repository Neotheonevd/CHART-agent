"""Full-cohort experience index with explicit, lossless witness retrieval.

Compact records cover every input trajectory. Display previews are marked as
incomplete and are not proof; cited originals must be retrieved separately.
No attribution scorer, raw labelled dataset or old score file is imported.
"""
import copy
import json

from .capability_agent import clean_learning_input
from .core import canonical, digest


def size(value):
    return len(canonical(value).encode('utf-8'))


class WitnessStore:
    def __init__(self):
        self._objects = {}

    def put(self, value):
        clean_learning_input(value)
        ref = digest(value)
        self._objects[ref] = canonical(value)
        return ref

    def read(self, refs, *, max_bytes=65000):
        if not isinstance(refs,list) or not refs or len(set(refs))!=len(refs):
            raise ValueError('Request distinct explicit witness references')
        values = []
        for ref in refs:
            if ref not in self._objects:
                raise ValueError('Unknown original witness reference')
            value = json.loads(self._objects[ref])
            assert digest(value)==ref
            values.append({'witness_ref':ref,'complete':True,'value':value})
        if size(values)>max_bytes:
            raise ValueError('Complete witnesses exceed this read budget; select fewer refs, no truncation')
        return {'witnesses':values,'receipt_hash':digest(values)}

    def export(self):
        return {ref:json.loads(value) for ref,value in self._objects.items()}


def _preview(text, ref, limit=240):
    text = text if isinstance(text,str) else canonical(text)
    return {'text':text[:limit],'complete':len(text)<=limit,
            'original_chars':len(text),'full_witness_ref':ref,
            'status':'Display context only; retrieve the original before using it as evidence'}


def build_feedback(rows, results, arm, *, max_bytes=65000):
    """Build all minimal records first, then add optional previews fairly.

    If even the minimal index cannot fit, fail explicitly. Never silently drop
    a case or an event/candidate from a source index to satisfy a context limit.
    """
    if len(rows)!=len(results):
        raise ValueError('One result record is required for every trajectory')
    store, items, previews, seen = WitnessStore(), [], [], set()
    for row,result in zip(rows,results):
        packet = json.loads(row['request']['messages'][1]['content'])
        clean_learning_input(packet)
        trajectory_ref=store.put(packet)
        if trajectory_ref in seen:
            raise ValueError('Duplicate trajectory input; resolve identity before freezing a stream')
        seen.add(trajectory_ref)
        record=result[arm]
        decision=copy.deepcopy(record.get('decision'))
        pred_ref=store.put({'untrusted_prediction':decision})
        task_ref=store.put({'task':packet.get('task')})
        sources=[]
        for card in packet.get('event_cards',[]):
            card_ref=store.put(card)
            sources.append({'card_id':card['id'],'step':card['step'],
                'agent':card.get('agent'),'recorded_speaker':card.get('recorded_speaker'),
                'speaker_conflict':card.get('speaker_conflict',False),'witness_ref':card_ref,
                'window_refs':[store.put(window) for window in card.get('source_windows',[])],
                'explanations_ref':store.put({'explanations':card.get('explanations',[])})})
        candidate_refs=[store.put(candidate) for candidate in packet.get('candidates',[])]
        item={'stage':'indexed_comparison_observation','trajectory_ref':trajectory_ref,
            'task_ref':task_ref,'prediction_ref':pred_ref,
            'prediction_claim':{key:decision.get(key) for key in ('agent','step','selected_candidate_id')} if decision else None,
            'execution_error_type':record.get('error_type'),
            'source_index_ref':store.put({'complete_source_index':sources}),
            'source_count':len(sources),'source_index_inlined':False,
            'selected_source':next((s for s in sources if decision and s['card_id']==decision.get('selected_candidate_id')),None),
            'candidate_index_ref':store.put({'complete_candidate_index':candidate_refs}),
            'candidate_count':len(candidate_refs),'candidate_index_inlined':False,
            'attribution_correctness':'not supplied'}
        items.append(item)
        previews.append({'task_preview':_preview(packet.get('task'),task_ref),
            'prediction_reason_preview':_preview(decision.get('reason','') if decision else '',pred_ref)})
    def render():
        return {'events':[{'record_hash':digest(item),'observed_event':item} for item in items],
            'coverage':{'input_trajectories':len(rows),'indexed_trajectories':len(items),'omitted_trajectories':0},
            'contract':'Every trajectory is indexed. Previews and predictions are fallible, not evidence. '
                'Retrieve full witnesses by reference before supporting a rule; no correctness labels are supplied.'}
    if size(render())>max_bytes:
        raise ValueError('Complete minimal experience index exceeds context budget; do not drop cases')
    for key in ('task_preview','prediction_reason_preview'):
        for item,extra in zip(items,previews):
            item[key]=extra[key]
            if size(render())>max_bytes:
                del item[key]
    packet=render()
    clean_learning_input(packet)
    return packet,store
