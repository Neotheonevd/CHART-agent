"""Check explicit payment preference against observed saved methods before execution."""
import json,re
from tau2.agent import llm_agent
from tau2.data_model.message import SystemMessage,AssistantMessage

def payment_conflicts(history,calls):
    preference=None;methods={}
    for m in history:
        if m.role=='tool':
            try:value=json.loads(m.content)
            except (ValueError,TypeError):continue
            if isinstance(value,dict):methods.update(value.get('payment_methods') or {})
        if m.role=='user':
            text=(m.content or '').lower()
            for match in re.finditer(r'\b(?:use|prefer|refund (?:it )?to|charge (?:it )?to)\b.{0,45}?\b(credit card|paypal|gift card)\b',text):
                preference=match.group(1).replace(' ','_')
    if preference is None:return []
    violations=[]
    for call in calls or []:
        # Cancellation/refund-to-original policies are deliberately excluded.
        if call.name not in ('modify_pending_order_items','exchange_delivered_order_items'):continue
        chosen=call.arguments.get('payment_method_id');observed=methods.get(chosen,{})
        candidates=[k for k,v in methods.items() if v.get('source')==preference]
        if candidates and observed.get('source') and observed['source']!=preference:
            violations.append({'chosen':chosen,'requested_type':preference,'observed_candidates':candidates})
    return violations

def payment_class(parent):
    class PaymentAgent(parent):
        def generate_next_message(self,message,state):
            reply,state=super().generate_next_message(message,state)
            conflicts=payment_conflicts(state.messages,reply.tool_calls)
            if not conflicts:return reply,state
            assert state.messages[-1] is reply
            state.messages.pop()
            instruction=SystemMessage(role='system',content=(
                'Before executing, reconcile the latest explicit payment request with observed saved methods: '+json.dumps(conflicts)+
                '. For item modification/exchange, follow the domain policy for price-difference payment. '
                'Do not confuse it with cancellation refund-to-original policy. '
                'If allowed and uniquely identified, use the requested saved method. Otherwise clarify. Never invent a payment ID.'))
            reply=llm_agent.generate(model=self.llm,tools=self.tools,messages=[*state.system_messages,*state.messages,instruction],
                call_name='retail_payment_handoff_correction',**self.llm_args)
            if payment_conflicts(state.messages,reply.tool_calls):
                reply=AssistantMessage(role='assistant',content='Could you confirm which saved payment method you want for the item change? I have not submitted this change yet.')
            state.messages.append(reply)
            from run_tau2_graph_live import CURRENT
            meter=CURRENT.get()
            if meter is not None:meter.setdefault('private_notes',[]).append({'payment_handoff_correction':conflicts})
            return reply,state
    return PaymentAgent
