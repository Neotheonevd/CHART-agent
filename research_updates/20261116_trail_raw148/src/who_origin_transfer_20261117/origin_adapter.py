"""Judge a verified earlier origin separately from later responsibility displacement."""
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
OWN=Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'who_quote_execution_20261117'))
from occurrence_adapter import *
OWN=Path(__file__).resolve().parent
ARMS={'route_parent':('route_off',False),'route_origin':('route_off',True),
      'coverage_parent':('coverage',False),'coverage_origin':('coverage',True)}

ORIGIN_ADDENDUM='''
This particular verified Reader link runs from the earlier ALTERNATIVE producer
to the later INCUMBENT consumer. Distinguish two competing explanations:
(A) the earlier producer introduced the consequential error and the incumbent
observably propagated or executed that same erroneous basis; (B) the incumbent
made an independently consequential new erroneous choice. The link and chronology
alone do not decide between these. Inspect the incumbent's actual source action.
Do not prefer the earliest step automatically; a decisive later choice may still
be responsible even when it uses an upstream input. Similar wording is insufficient.

In addition to the existing statuses, incumbent_status may be
"responsibility_inherited". Use this only when the alternative's introduction is
material to this same failure, a necessary ownership premise in incumbent.reason
is wrong, and the incumbent quote positively shows propagation/execution of the
Reader's same basis rather than an independent consequential new mistake. Do not
infer mere propagation from missing logs. The incumbent_span/quote and use_span/
quote must both bind to the incumbent consumer; the alternative_span/quote must
bind to the earlier producer. Return the usual exact incumbent_claim and reason.
Also return incumbent_mode: "observed_propagation|independent_choice|unclear".

A preserved input on THIS direction belongs to the earlier producer; it is not
by itself proof that the later incumbent introduced it. Conversely an upstream
error does not excuse a separate later consequential decision. Use the original
statuses or unclear unless the positive propagation evidence distinguishes A from B.
Do not add a winner field. All existing source and uncertainty rules still apply.
'''

def eligible(packet):
    pair=packet.get('candidate_steps',{});receipt=packet.get('reader_receipt');sources=packet.get('source_windows',{})
    first,last=pair.get('alternative'),pair.get('incumbent')
    if type(first) is not int or type(last) is not int or not first<last or not isinstance(receipt,dict):return False
    if receipt.get('relation')!='changed_input' or receipt.get('direction')!='alternative':return False
    if receipt.get('producer_step')!=first or receipt.get('consumer_step')!=last:return False
    for role,step in [('producer',first),('consumer',last)]:
        source=receipt.get(role)
        if not isinstance(source,str) or source not in sources or sources[source].get('step')!=step:return False
        if not flow.exact_quote(receipt.get(role+'_quote'),sources[source]):return False
    return True

def decide_origin(raw,packet,receipt,sources,incumbent):
    pair=packet['candidate_steps']
    if not isinstance(raw,dict) or raw.get('incumbent_status')!='responsibility_inherited':
        return flow.decide_facts(raw,pair,receipt,sources,incumbent,True)
    if not eligible(packet):return {},'unverified_origin_transfer'
    if raw.get('incumbent_mode')!='observed_propagation':return {},'incumbent_independence_unresolved'
    # The new ruling has its own directional proof. Reuse the original claim,
    # materiality and exact-locator gates, not its downstream-handoff predicate.
    if not flow.bound_span(raw,'use',sources,{receipt['consumer']}):return {},'unbound_incumbent_use'
    check=copy.deepcopy(raw);check['incumbent_status']='premise_refuted'
    evidence=copy.deepcopy(receipt);evidence.pop('handoff',None)
    paths,status=flow.decide_facts(check,pair,evidence,sources,incumbent,True)
    if paths:
        paths['finding']='responsibility_inherited'
        paths['origin_transfer']={'producer_step':receipt['producer_step'],'consumer_step':receipt['consumer_step'],
                                  'incumbent_mode':raw['incumbent_mode'],'source_relation':receipt['relation']}
    return paths,status

class OriginCase(flow.StateFlowCase):
    def review(self,folder,packet,receipt):
        if not self.contrast or not eligible(packet):return super().review(folder,packet,receipt)
        raw=self.ask(folder/'after',flow.FACT_REVIEW+ORIGIN_ADDENDUM,packet)
        self.paths,self.status=decide_origin(raw,packet,receipt,self.sources,self.incumbent)

def solve_variant(folder,row,public,seed,gate,arm):
    parent,origin=ARMS[arm]
    with patch.object(flow,'StateFlowCase',OriginCase) if origin else nullcontext():
        return solve_route(folder,row,public,seed,gate,parent=='coverage')
