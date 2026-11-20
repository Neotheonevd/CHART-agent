"""Use original source algorithms, with a Reader graph for later alternatives."""
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
OWN=Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'who_quote_execution_20261117'))
from occurrence_adapter import *
from basis_graph import eligible,enrich,READER_ADDENDUM,FINAL_ADDENDUM
OWN=Path(__file__).resolve().parent
ARMS={'route_parent':('route_off',False),'route_graph':('route_off',True),
      'coverage_parent':('coverage',False),'coverage_graph':('coverage',True)}
BASE_VERIFY=flow.verify_receipt

def verify_graph_receipt(raw,pair,common,directed):
    receipt,status=BASE_VERIFY(raw,pair,common,directed)
    if receipt and eligible(pair):receipt=enrich(receipt,raw,pair,common,directed)
    return receipt,status

class BasisCase(flow.StateFlowCase):
    def ask(self,folder,prompt,payload):
        if eligible(payload.get('candidate_steps',{})):
            if folder.name=='judge':prompt+=READER_ADDENDUM
            elif folder.name=='after':prompt+=FINAL_ADDENDUM
        return super().ask(folder,prompt,payload)

def solve_variant(folder,row,public,seed,gate,arm):
    parent,graph=ARMS[arm]
    with patch.object(flow,'StateFlowCase',BasisCase) if graph else nullcontext():
        with patch.object(flow,'verify_receipt',verify_graph_receipt) if graph else nullcontext():
            return solve_route(folder,row,public,seed,gate,parent=='coverage')
