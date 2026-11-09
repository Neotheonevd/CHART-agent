"""Hand-authored engineering replay; never supplied as a model candidate/score."""
import json
import re
from pathlib import Path

from corex_rsi.tau2_adapter import Tau2Recovery

root=Path(__file__).resolve().parent
workflow=Tau2Recovery(root.parents[1]/'初步实验/tau2-bench',
    '[mobile_data_issue]airplane_mode_on|data_mode_off|data_usage_exceeded[PERSONA:Hard]',
    actors=('user','assistant'),max_changes=5)
phone=re.search(r'\d{3}-\d{3}-\d{4}',workflow.public_instructions['known_info']).group()
customer=workflow.diagnose('get_customer_by_phone',{'phone_number':phone},'assistant')['text']
customer_id=re.search(r'\bC\d+\b',customer).group()
lines=sorted(set(re.findall(r'\bL\d+\b',customer)))
target=None
for line in lines:
    detail=workflow.diagnose('get_details_by_id',{'id':line},'assistant')['text']
    if phone in detail:
        target=line
        break
if target is None:
    raise ValueError('Public identity resolution failed')
actions=[{'requestor':'user','name':'toggle_airplane_mode','arguments':{}},
         {'requestor':'user','name':'toggle_data','arguments':{}},
         {'requestor':'assistant','name':'refuel_data','arguments':{'customer_id':customer_id,'line_id':target,'gb_amount':2.0}},
         {'requestor':'user','name':'run_speed_test','arguments':{}}]
result=workflow.execute(actions)
receipt={'scope':'Hand-authored engineering solvability check, NOT a model run or RSI result.',
         'identity_from':'Official public customer/line read APIs matched to public user-supplied phone',
         'matched_line':target,'executed_actions':actions,'success':result['success'],'absolute_error':result['absolute_error'],
         'errors':result['errors'],'model_requests':0,'not_supplied_to_any_live_policy':True}
(root/'data/mobile_environment_solvability.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps({k:receipt[k] for k in ('scope','success','absolute_error','errors','model_requests')}))
