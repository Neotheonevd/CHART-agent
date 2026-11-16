"""Measure official raw inputs and exact field locations without loading labels."""
from collections import Counter
import zipfile
from common import *

def walk(node,path=()):
    if isinstance(node,dict):
        for key,value in node.items():
            yield path+(key,),value
            yield from walk(value,path+(key,))
    elif isinstance(node,list):
        for index,value in enumerate(node):yield from walk(value,path+(str(index),))


def inspect():
    archive=ROOT/'inputs/deepseek_v4_tokenizer_20261116.zip';folder=HERE/'tokenizer_assets';folder.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as zipped:
        for name in ('tokenizer.json','tokenizer_config.json'):
            (folder/name).write_bytes(zipped.read('deepseek_v4_tokenizer/'+name))
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'));prompt=prompt_function()
    manifest=load(DATA/'SOURCE_MANIFEST.json');rows=[];allkeys=Counter();suspicious=Counter()
    protected={'annotations','evaluations','ground_truth','ground_truth_errors','error_labels','label','labels','true_answer','expected_answer','reference_answer','Annotator Metadata','FAIL_TO_PASS','PASS_TO_PASS','patch','test_patch','errors','scores'}
    for row in manifest['files']:
        path=DATA/row['path'];raw=path.read_bytes();assert blob(raw)==row['git_blob_sha'] and len(raw)==row['size']
        text=raw.decode('utf-8');data=json.loads(text);hits=[];ids=[]
        assert set(data)=={'trace_id','spans'}
        for p,value in walk(data):
            key=p[-1];allkeys[key]+=1
            if key=='span_id' and isinstance(value,str):ids.append(value)
            if key in protected:
                suspicious[key]+=1
                hits.append(dict(path='/'.join(p),key=key,type=type(value).__name__,nonempty=bool(value),
                    example=str(value)[:150] if key not in ('annotations','evaluations','errors','scores') else None))
        # Official demo tokenizer text count is a preflight estimate, not an
        # invoice, a server tokenizer guarantee or an excuse to truncate.
        encoded=tokenizer.encode(prompt(text),add_special_tokens=False)
        rows.append(dict(path=row['path'],trace_id=data['trace_id'],bytes=len(raw),unique_span_ids=len(set(ids)),
            prompt_text_tokens_demo=len(encoded.ids),estimated_with_output_and_framing=len(encoded.ids)+8000+256,
            field_hits=hits,nonempty_annotation_fields=[h for h in hits if h['key'] in ('annotations','evaluations','ground_truth_errors','error_labels','errors','scores') and h['nonempty']]))
    report=dict(scope='Input-schema/tokenizer audit, no scoring label files read and no model calls.',input_count=len(rows),
        official_prompt_blob=PROMPT_BLOB,tokenizer_zip_sha256=sha(archive),tokenizer_json_sha256=sha(folder/'tokenizer.json'),
        tokenizer_source='https://cdn.deepseek.com/api-docs/deepseek_v4_tokenizer.zip',
        docs_model_context='1M at https://api-docs.deepseek.com/quick_start/pricing/, checked2026-11-16; bundled tokenizer_config model_max_length16384 is not treated as API context limit.',
        estimate_only=True,over_1000000=sum(r['estimated_with_output_and_framing']>1000000 for r in rows),
        max_estimate=max(r['estimated_with_output_and_framing'] for r in rows),keys=dict(allkeys),sensitive_field_counts=dict(suspicious),cases=rows)
    save(ROOT/'reports/TRAIL_FULL148_INPUT_AUDIT_20261116.json',report)
    print(json.dumps(dict(n=len(rows),over_1000000=report['over_1000000'],max_estimate=report['max_estimate'],fields=dict(suspicious),
        nonempty_annotation_examples=[dict(path=r['path'],hits=r['nonempty_annotation_fields'][:3]) for r in rows if r['nonempty_annotation_fields']][:8])))


if __name__=='__main__':inspect()
