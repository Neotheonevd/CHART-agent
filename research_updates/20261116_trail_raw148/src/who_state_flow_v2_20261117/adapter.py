"""Run the collaborator's actual StateFlowCase; explicit local bootstrap only."""
import copy
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
UPSTREAM=HERE.parent/'upstream_3166604'
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/'trail_collaborator117_20261117'))
from runtime import build,source_pins,HTTPConfig,load,save,sha,blob,configure
sys.path.insert(0,str(UPSTREAM/'v28_upgrade'))
import who_state_flow as flow
from draft_rsi.source_actions import start
from v28_rsi._vendor.corex_anchor_v2 import prepare_payload
from v28_rsi._vendor import candidate_v28
from v28_rsi.core import digest,reject_gold

ARMS=('full','no_local_competition')
POLICY={'name':'fixed_public_bootstrap_v1','reads':2,
        'first':'direct candidate full',
        'second':'direct consumer full; backward consumer full when consumer equals candidate',
        'learning':False,'historical_route_recovered':False}


class FixedTrial:
    """The archived route state is absent; do not imply its reconstruction."""
    active_hash=digest(POLICY)
    def __init__(self): self.observations=[]
    def plans(self,fact):
        return [dict(op='direct',anchor='candidate',scope='full'),
                dict(op='backward' if fact['consumer_step']==fact['alternative'] else 'direct',
                     anchor='consumer',scope='full')],None
    def observe_flow(self,fact,plan,reads,assessed,groups):
        self.observations.append(dict(fact=copy.deepcopy(fact),plan=copy.deepcopy(plan),
                                      assessed=copy.deepcopy(assessed)))


def bootstrap(case,public,seed):
    reject_gold(public);reject_gold(seed)
    history=[{'name':e.get('name') or e.get('role') or 'Unknown Agent','content':e['content']}
             for e in public['history']]
    if (not isinstance(seed,dict) or type(seed.get('step')) is not int
            or not 0<=seed['step']<len(history) or not isinstance(seed.get('reason'),str)
            or not isinstance(seed.get('agent'),str) or not seed['agent'].strip()):
        raise ValueError('Frozen incumbent is not executable; retain unresolved, never invent it')
    adapted={'history':history,'package':{'task':public['question'],
                                         'correct_task_answer':public['reference_task_answer']}}
    payload=prepare_payload(case,adapted,seed,{},[],[])
    request=candidate_v28.make_request(case,payload)
    row=dict(case=case,request=request,incumbent=copy.deepcopy(seed))
    _,packet,_,cards=start(case,request,adapted,seed,[])
    return row,history,packet,cards


class CaseBudget:
    def __init__(self,rt,gate):
        self.rt,self.gate=rt,gate
        self.calls=self.tokens=0
        self.charges=[]
    def generate(self,folder,request,output=2048):
        self.calls+=1
        body,reserve=self.rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request)
        if self.calls>3 or self.tokens+reserve>200000:
            raise RuntimeError('Frozen 3-slot/200k per-arm budget exceeded before dispatch')
        save(folder/'REQUEST.json',request)
        try:
            raw=self.gate.generate(folder,request,output=output)
            save(folder/'RESULT.json',raw)
            return raw
        finally:
            if (folder/'api.json').exists() or (folder/'CACHE.json').exists():
                cost=self.gate.accounting(folder)
                charged=cost.get('logical_tokens',0)+cost.get('unknown_reserved_tokens',0)
                self.tokens+=charged
                assert cost.get('request_hash',digest(body))==digest(body)
                self.charges.append({**cost,'stage':folder.name,'request_hash':digest(body)})


def solve(folder,row,public,seed,inner,contrast):
    bound,history,packet,cards=bootstrap(row['case'],public,seed)
    save(folder/'BOOTSTRAP.json',dict(request=bound['request'],packet=packet,policy=POLICY))
    trial=FixedTrial()
    case=flow.StateFlowCase(inner,bound,history,contrast)
    result=case.solve(folder,trial,packet,cards)
    decision=case.commit()
    return dict(case=row['case'],decision=decision,status=case.status,state_flow=case.receipt(),
                detail=result,policy_hash=trial.active_hash,observations=trial.observations)


def code_paths():
    paths={Path(__file__),HERE/'study_flow.py',HERE/'test_adapter.py',
           HERE.parent/'trail_collaborator117_20261117/runtime.py',
           HERE.parent/'trail_full148_20261116/common.py',
           HERE.parent/'trail_full148_20261116/transport.py'}
    paths.update(UPSTREAM/p for p in source_pins())
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file:
            p=Path(file).resolve()
            if p.is_relative_to(UPSTREAM) and p.suffix=='.py': paths.add(p)
    return sorted(paths)
