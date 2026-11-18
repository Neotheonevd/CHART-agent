"""Strict graph parsing and pre-execution order-state conflict detection."""
import json
from tau2.data_model.message import AssistantMessage, SystemMessage
from tau2.agent import llm_agent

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
            correction=SystemMessage(role='system',content=(
                'The unexecuted proposal failed the following exact preconditions: '+json.dumps(violations)+
                '. Keep independent orders separate. For a pending order, use the permitted pending-item modification tool '
                'rather than delivered-order exchange; preserve the exact authorized variant and payment. '
                'For a delivered order, do not combine mutually blocking return and exchange actions. '
                'If user already chose a priority, honor it without asking the same priority again. '
                'Select a valid permitted tool action if consent and prerequisites hold; otherwise ask only for a missing fact.'))
            reply=llm_agent.generate(model=self.llm,tools=self.tools,
                messages=[*state.system_messages,*state.messages,correction],
                call_name='retail_tool_precondition_correction',**self.llm_args)
            remaining=conflicts(reply.tool_calls,graph.get('observed_ledger',{}).get('order_states',{}))
            if remaining:
                reply=AssistantMessage(role='assistant',content=(
                    'I cannot safely submit that operation with the currently recorded order status. '
                    'I can help review the permitted alternative, or transfer you if you prefer.'))
            state.messages.append(reply)
            from run_tau2_graph_live import CURRENT
            meter=CURRENT.get()
            if meter is not None:meter.setdefault('private_notes',[]).append({'execution_guard':violations,'rejected_proposal':response.model_dump(mode='json')})
            return reply,state
    return GuardedAgent
