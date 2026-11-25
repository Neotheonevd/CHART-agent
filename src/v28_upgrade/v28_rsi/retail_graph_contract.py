"""Strict graph parsing and pre-execution order-state conflict detection."""
import json
from tau2.data_model.message import AssistantMessage

def parse_graph(text):
    text=(text or '').strip()
    if text.startswith('```'):
        text=text.split('\n',1)[-1]
        if text.rstrip().endswith('```'):text=text.rstrip()[:-3].strip()
    value=json.loads(text)
    if not isinstance(value,dict):raise ValueError('Expected graph object')
    for field in ('evidence_edges','repair_edges','competitions','obligations'):
        if field in value and (not isinstance(value[field],list) or any(not isinstance(e,dict) for e in value[field])):
            raise ValueError('Invalid graph array')
    return value

def conflicts(calls,states):
    seen={};blocked=[]
    for call in calls or []:
        name=call.name;order=call.arguments.get('order_id')
        if not order or name not in ('return_delivered_order_items','exchange_delivered_order_items'):continue
        known=states.get(order)
        if known and known['status']!='delivered':
            blocked.append({'order':order,'reason':'required_delivered_state_absent','state':known})
        if order in seen and seen[order]!=name:
            blocked.append({'order':order,'reason':'same_order_return_exchange_conflict'})
        seen[order]=name
    return blocked

def guarded_class(parent):
    class GuardedAgent(parent):
        def generate_next_message(self,message,state):
            response,state=super().generate_next_message(message,state)
            graph=self.graphs[-1] if self.graphs else {}
            violations=conflicts(response.tool_calls,graph.get('observed_ledger',{}).get('order_states',{}))
            if not violations:return response,state
            # Nothing in this proposal has executed. Reject the complete proposal atomically.
            assert state.messages[-1] is response
            state.messages.pop()
            reply=AssistantMessage(role='assistant',content=(
                'These requested operations depend on the same order status, and I cannot safely submit '
                'the proposed combination. Which operation would you like me to prioritize? '
                'I will confirm the permitted details before making any change.'))
            state.messages.append(reply)
            from run_tau2_graph_live import CURRENT
            meter=CURRENT.get()
            if meter is not None:meter.setdefault('private_notes',[]).append({'execution_guard':violations,'rejected_proposal':response.model_dump(mode='json')})
            return reply,state
    return GuardedAgent
