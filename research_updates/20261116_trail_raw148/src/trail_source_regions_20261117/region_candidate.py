"""Prospective final-stage candidate: add precise quote-field provenance only."""
from source_regions import *

SOURCE_INSTRUCTION='''\nThe source_field_spans metadata gives exact character ranges inside each displayed quote.
input.value is text received by this span: it may include current instructions, arguments or inherited history.
output.value is text emitted by this span; it may still propagate an earlier error. Tool declarations describe
the interface, not proof of an action. Do not attribute a statement to this span merely because it occurs in
received history. Use the cited field and the paired event to establish the concrete local action or violated
requirement. Mixed quotes can contain both received and emitted text. Provenance alone does not establish
that an error occurred; keep the existing distinct-violation, category and paired-witness requirements.'''


def annotate(request,reads,events,regions):
    result=copy.deepcopy(request);payload=json.loads(result['messages'][1]['content']);by_id={e['span_id']:e for e in events};lookup={r['id']:r for r in reads}
    for record in payload['reader_evidence']:
        r=lookup[record['evidence_handle']];assert record['span']==r['span'] and record['quote']==r['quote']
        region=regions[r['span']];classify(r['quote'],r['offset'],by_id[r['span']],region)
        intervals=[]
        for f in region['fields']:
            start=max(0,f['start']-r['offset']);end=min(len(r['quote']),f['end']-r['offset'])
            if end>start:intervals.append(dict(field=f['field'],quote_start=start,quote_end=end))
        record['source_field_spans']=intervals;record['source_kind']=region['kind']
    result['messages'][0]['content']+=SOURCE_INSTRUCTION
    result['messages'][1]['content']=json.dumps(payload,ensure_ascii=False,sort_keys=True)
    return result
