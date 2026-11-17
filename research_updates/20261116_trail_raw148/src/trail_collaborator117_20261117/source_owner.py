"""Frozen final-report producer binding; no category editing or model calls.

A hierarchy edge alone is insufficient. The old evidence and the producer's
rendered own output must have an exact containment relation of >=32 characters.
This is provenance support, not semantic entailment or causal responsibility.
"""
from copy import deepcopy
from runtime import *

DECISION_CATEGORIES={'language-only','tool-related','poor information retrieval','incorrect memory usage',
    'tool output misinterpretation','incorrect problem identification','tool selection errors','formatting errors',
    'instruction non-compliance','resource abuse','goal deviation','task orchestration','context handling failures'}


def render_output(value):
    path=V28/'v28_rsi/benchmarks.py';tree=ast.parse(path.read_text(encoding='utf-8'))
    outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='trail_public')
    render=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='render')
    scope=dict(json=json);exec(compile(ast.Module(body=[render],type_ignores=[]),str(path),'exec'),scope)
    return scope['render'](value)


def all_spans(raw):
    def walk(spans):
        for span in spans:
            yield span
            yield from walk(span.get('child_spans',[]))
    return {s['span_id']:s for s in walk(raw['spans'])}


def resolve(raw,events,prediction):
    nodes=all_spans(raw);visible={e['span_id']:e['content'] for e in events};result=deepcopy(prediction);changes=[];abstentions=[]
    for index,error in enumerate(result.get('errors',[])):
        old=error.get('location');parent=nodes.get(old,{})
        if not parent.get('span_name','').startswith('Step '):continue
        if (error.get('category') or '').lower().strip() not in DECISION_CATEGORIES:continue
        children=[s for s in nodes.values() if s.get('parent_span_id')==old and s.get('span_name')=='LiteLLMModel.__call__']
        reason=None;quote=error.get('evidence')
        if len(children)!=1:reason='not_unique_direct_model_child'
        elif children[0]['span_id'] not in visible:reason='child_not_in_collaborator_public_input'
        elif not isinstance(quote,str) or quote not in visible.get(old,''):reason='old_quote_not_source_bound'
        else:
            child=children[0];output=child.get('span_attributes',{}).get('output.value')
            rendered=render_output(output) if output is not None else ''
            witness=quote if quote and quote in rendered else rendered if rendered and rendered in quote else ''
            if len(witness.strip())<32:reason='no_own_output_witness_at_least32chars'
            elif witness not in visible[child['span_id']]:reason='witness_not_in_visible_child'
            else:
                error['location']=child['span_id'];error['evidence']=witness
                changes.append(dict(error_index=index,from_span=old,to_span=child['span_id'],category=error.get('category'),
                    source_field='span_attributes.output.value',witness=witness,
                    recorded_parent_span_id=child['parent_span_id'],rule='unique direct producer plus exact old-evidence/own-output containment'))
        if reason:abstentions.append(dict(error_index=index,span=old,reason=reason))
    return result,changes,abstentions


def freeze(out):
    rt=build();target=out/'SOURCE_OWNER_PROTOCOL_FROZEN.json';assert not target.exists()
    assert not (out/'SCORES.json').exists() and not (out/'FROZEN.json').exists(),'Freeze before baseline completes and scores are opened'
    protocol=dict(method='Postprocess final full/local_control reports independently; same exact cached model outputs and categories. New evidence text only when exact containment binds it to a unique child own output.',
        n=117,baseline_protocol_sha256=sha(out/'PROTOCOL.json'),code_sha256=sha(Path(__file__)),tests_sha256=sha(LOCAL/'test_source_owner.py'),
        public_adapter_sha256=sha(V28/'v28_rsi/benchmarks.py'),minimum_witness_characters=32,
        arms=['full','full_owner','local_control','local_control_owner'],new_model_calls=0,primary='Official macro location-category joint on all117, maincontrast full_owner minus full.',
        forbidden='No category/textual-description edits, additions/deletions, external-tool-error reassignment, input-only evidence, ambiguous children, new source permission or change to online query-mode policies.',
        limitation='Exact quotation and producer edge do not prove the category claim is entailed or that the producer caused the terminal failure. Publicbenchmark alreadyfamiliar. This is a pre-scoring incremental implementation candidate, not a new independent evaluation dataset.',
        decision='If zero changes, report nonactivation, not no value of allsourcegraphs. If jointdoesnotimprove or lossesoccur, retain baseline and analyze witnesses before anydeployment. No SOTA claim.',
        frozen_unix=time.time())
    save(target,dict(sha256=rt.digest(protocol),protocol=protocol));(out/'source_owner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print(rt.canonical(dict(source_owner_frozen=True,new_calls=0,baseline_completed=False)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();freeze(args.out)
