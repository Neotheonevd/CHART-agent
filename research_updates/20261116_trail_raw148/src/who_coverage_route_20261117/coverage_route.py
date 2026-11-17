"""Reallocate an exactly redundant read to an uncovered incumbent query window."""
from pathlib import Path
import sys
TASK=Path(__file__).resolve().parent
sys.path.insert(0,str(TASK.parent/'who_state_flow_v2_20261117'))
from adapter import *
from v28_rsi.core import canonical

COVERAGE_POLICY={'name':'incumbent_query_coverage_v1','model_visible_read_attempts':2,
    'host_window_previews_cap':7,'first_choice':'replace redundant second read; then first',
    'eligibility':'Exact proposed search string occurs in incumbent original; its existing extract window is not covered.',
    'retention':'Every prior directed window remains verbatim in a single same-step common or new directed window.',
    'no_actor_rules':True,'no_winner_override':True,'learning':False}


def common_sources(history,packet):
    common=flow.terminal_events(history)
    for event in packet['original_events']:
        if event['step']==packet['incumbent']['step']:
            for q in event['excerpts']:
                common[q['id']]={'step':event['step'],'speaker':event['speaker'],'text':q['text']}
    return common


def covered(window,sources):
    return window.get('status','read')=='read' and bool(window.get('text')) and any(
        source.get('status','read')=='read' and window['step']==source['step'] and window['text'] in source['text']
        for source in sources)


def plan_for(history,packet,fact):
    pair={'incumbent':packet['incumbent']['step'],'alternative':fact['alternative']}
    old,_=FixedTrial().plans(fact);common=list(common_sources(history,packet).values())
    original=flow.run_plan(history,old,fact,pair)
    receipt={'changed':False,'reason':None,'old_plan':old,'plan':old,'host_window_previews':2,
             'old_read_steps':[r.get('step') for r in original],
             'old_windows_sha256':[digest(r) for r in original],
             'common_sha256':digest(common),'model_visible_read_attempts':2}
    query=fact['search_term']
    if not query.strip() or query.casefold() not in history[pair['incumbent']]['content'].casefold():
        receipt['reason']='literal_query_absent_from_incumbent';return old,receipt
    desired=flow.trace_window(history,pair['incumbent'],query);receipt['host_window_previews']+=1
    receipt['desired_window_sha256']=digest(desired)
    if covered(desired,[*common,*original]):
        receipt['reason']='incumbent_query_window_already_covered';return old,receipt
    for slot in (1,0):
        if original[slot].get('status')=='read' and not covered(original[slot],common):continue
        proposed=copy.deepcopy(old);proposed[slot]={'op':'direct','anchor':'incumbent','scope':'full'}
        reads=flow.run_plan(history,proposed,fact,pair);receipt['host_window_previews']+=2
        available=[*common,*reads]
        if not covered(desired,available):continue
        if not all(r.get('status')!='read' or covered(r,available) for r in original):continue
        receipt.update(changed=True,reason='redundant_read_reallocated',plan=proposed,replaced_slot=slot,
                       retained_all_old_windows=True,new_read_steps=[r.get('step') for r in reads],
                       new_windows_sha256=[digest(r) for r in reads])
        assert receipt['host_window_previews']<=7
        return proposed,receipt
    receipt['reason']='no_redundant_slot_without_evidence_loss'
    assert receipt['host_window_previews']<=7
    return old,receipt


class CoverageTrial(FixedTrial):
    def __init__(self,history,packet,enabled):
        super().__init__();self.history=history;self.packet=packet;self.enabled=enabled;self.route_receipt=None
        self.active_hash=digest(COVERAGE_POLICY) if enabled else FixedTrial.active_hash
    def plans(self,fact):
        proposed,self.route_receipt=plan_for(self.history,self.packet,fact)
        # The removal control executes the same bounded previews but keeps its original route.
        return (proposed if self.enabled else self.route_receipt['old_plan']),None


def solve_route(folder,row,public,seed,inner,enabled=True):
    bound,history,packet,cards=bootstrap(row['case'],public,seed)
    save(folder/'BOOTSTRAP.json',dict(request=bound['request'],packet=packet,policy=COVERAGE_POLICY if enabled else POLICY))
    trial=CoverageTrial(history,packet,enabled)
    case=flow.StateFlowCase(inner,bound,history,True)
    result=case.solve(folder,trial,packet,cards);decision=case.commit()
    save(folder/'ROUTE.json',trial.route_receipt)
    return dict(case=row['case'],decision=decision,status=case.status,state_flow=case.receipt(),
                detail=result,policy_hash=trial.active_hash,observations=trial.observations)
