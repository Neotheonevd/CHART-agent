"""Offline source-preservation and size audit; reads no attribution labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trail_full148_20261116'))
from common import *
from pack import pack,unpack,compact
from tokenizers import Tokenizer

def main():
    target=ROOT/'runs/trail_lossless_pack_offline148_20261116_01';target.mkdir(exist_ok=False)
    cohort=load(ROOT/'runs/trail_official_raw_full148_20261116_01/COHORT.json')
    previous={r['path'] for r in load(ROOT/'src/trail_endpoint_salvage_20261116/COHORT_PREDECLARED.json')['rows']}
    # A new deterministic development cohort before reading reference scores:
    # first six per domain by a salted input digest, excluding the prior six.
    dev=[]
    for domain in ('GAIA','SWE Bench'):
        eligible=[r for r in cohort if r['domain']==domain and r['path'] not in previous]
        dev+=sorted(eligible,key=lambda r:digest('lossless-development-v1:'+r['input_blob']))[:6]
    save(target/'DEVELOPMENT_COHORT_PREDECLARED.json',dict(n=12,rows=dev,
        selection='First6 per domain by SHA256 salted input Git blob, excluding previous6. No scores or labels read.',
        purpose='Representation development only, not a new held-out test. Remaining130 are reserved for later fixed prospective comparison; original baseline outputs may exist but labels must not guide design.'))
    tok=Tokenizer.from_file(str(HERE/'tokenizer_assets/tokenizer.json'));prompt=prompt_function();records=[]
    for row in cohort:
        raw=(DATA/row['path']).read_bytes();value=json.loads(raw);packed=pack(value)
        assert unpack(packed)==value;plain=compact(value);factored=compact(packed)
        selected='factored' if len(factored.encode())<len(plain.encode()) else 'compact'
        chosen=factored if selected=='factored' else plain
        # Tokenize only development cases and inputs already predicted to exceed
        # context; this is a feasibility measurement, never an API result.
        measured=row in dev or row['prompt_text_tokens_demo']+8256>1000000
        count=len(tok.encode(prompt(chosen),add_special_tokens=False).ids) if measured else None
        record=dict(case=row['case'],domain=row['domain'],source_sha256=sha(DATA/row['path']),
            original_bytes=len(raw),compact_bytes=len(plain.encode()),factored_bytes=len(factored.encode()),
            selected=selected,selected_bytes=len(chosen.encode()),roundtrip_exact=True,shared_strings=len(packed['shared_texts']),
            raw_prompt_tokens_demo=row['prompt_text_tokens_demo'],packed_prompt_tokens_demo=count,
            estimated_input_limit_ok=(count+8256<=1048576) if count is not None else None,development=row in dev)
        records.append(record)
        if row in dev:
            folder=target/row['case'];save(folder/'PACKED.json',packed)
            (folder/'MODEL_INPUT.txt').write_text(chosen,encoding='utf-8')
        print(json.dumps(dict(processed=len(records),case=row['case'],raw_bytes=len(raw),selected_bytes=len(chosen.encode()),tokens_demo=count)),flush=True)
    result=dict(n=148,exact_value_roundtrip=148,original_bytes=sum(r['original_bytes'] for r in records),
        selected_bytes=sum(r['selected_bytes'] for r in records),records=records,labels_accessed=False,model_calls=0,
        warning='Lossless value reconstruction is not proof of equal model comprehension or accuracy. New representation must be evaluated against original raw reference.')
    save(target/'SUMMARY.json',result);save(ROOT/'reports/TRAIL_LOSSLESS_PACK_FEASIBILITY_20261116.json',result)

if __name__=='__main__':main()
