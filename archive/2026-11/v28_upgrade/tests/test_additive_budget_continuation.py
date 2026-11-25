import copy
import json
import pytest

from continue_v28_additive_budget import complete_test_rows,combine_predictions


def test_only_complete_frozen_rows_are_retained_and_unknown_is_not_complete(tmp_path):
    def row(i,split='test'):
        return {'ordinal':i,'split':split,**{a:{'success':False} for a in ('v28_base','v28_experience','v28_rsi')}}
    def receipt(i,status):
        p=tmp_path/'cases'/str(i)/'shared_v28'/'call_00';p.mkdir(parents=True)
        (p/'REQUEST.json').write_text('{}')
        (p/'api.json').write_text(json.dumps({'receipts':[{'status':status}]}))
        return p
    rows=[row(0,'train'),row(1),row(2),row(3),row(4),row(5),row(6)]
    receipt(1,'COMPLETE');receipt(2,'IN_FLIGHT');receipt(3,'UNKNOWN')
    p=receipt(4,'IN_FLIGHT');(p/'api.json').write_text('{"receipts":[]}')
    (p/'CACHE.json').write_text('{"logical_tokens":12,"unknown_reserved_tokens":0}')
    receipt(5,'COMPLETE');rows[-1]['v28_rsi']['error']={'message':'Frozen global budget exhausted'}
    rows[5]['v28_rsi']['error']={'message':'Frozen global budget exhausted'}
    receipt(6,'COMPLETE');rows[-1]['v28_rsi']={'success':False,'v28_baseline_unavailable':True,'error':'Invalid model JSON'}
    assert [r['ordinal'] for r in complete_test_rows(tmp_path,rows)]==[1,4,6]


def test_combination_keeps_finished_predictions_and_replaces_only_incomplete_test():
    source=[{'ordinal':0,'split':'train','prediction':'kept training'},
            {'ordinal':1,'split':'test','prediction':'kept test'},
            {'ordinal':2,'split':'test','prediction':'budget failed'}]
    new={'ordinal':2,'split':'test','prediction':'finished after extension'}
    combined=combine_predictions(source,[source[1]],[new])
    assert combined[:2]==source[:2] and combined[2]==new
    assert source[2]['prediction']=='budget failed'
    with pytest.raises(AssertionError):combine_predictions(source,[source[1]],[copy.deepcopy(source[1])])
