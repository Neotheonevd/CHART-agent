"""Resolve two actionable ambiguities on the low-cost Retail repair controller."""

import re

from tau2.data_model.message import AssistantMessage

from v28_rsi.retail_graph_agent_v10 import source_messages
from v28_rsi.retail_local_repair import OPERATIONS, RetailLocalRepairAgent
from v28_rsi.retail_obligation_ledger import ledger


ORDER_ID = re.compile(r'#W\d+', re.I)
REASON = re.compile(r'\b(?:no longer needed|ordered by mistake)\b', re.I)
CANCEL = re.compile(r'\b(?:please\s+cancel|cancel\s+(?:the|this|my|that|order))\b', re.I)
REORDER = re.compile(r'\b(?:reorder|order again|order it again|place a new order)\b', re.I)
PAYMENT = re.compile(
    r'\b(?:afford|balance|budget|payment|split|card(?:\s+only\s+has)?|'
    r'(?:total\s+)?down\s+to\s+\$?\d[\d,.]*)\b',
    re.I,
)
RETURN = re.compile(r'\breturn\b', re.I)
EXCHANGE = re.compile(r'\bexchange\b', re.I)
BOTH = re.compile(r'\bboth\b', re.I)
PRIORITY = re.compile(
    r"\b(?:first|prioriti[sz]e|priority|more important|instead|only|do not|don.t|"
    r"rather|no longer|hold off|if)\b",
    re.I,
)


def same_order(text, states, status):
    named = {value.upper() for value in ORDER_ID.findall(text)}
    if len(named) == 1:
        order = next(iter(named))
        if states.get(order, {}).get('status') == status:
            return order
    return None


def decision_question(proposal, sources, states):
    events = list(sources.items())
    user_turns = [(i, ref, row.get('content') or '') for i, (ref, row) in enumerate(events)
                  if row['role'] == 'user']
    if not user_turns:
        return None

    index, request, intent = user_turns[-1]
    plan_ref, plan = next(
        ((ref, row.get('content') or '') for ref, row in reversed(events[:index])
         if row['role'] == 'assistant' and row.get('content')),
        (None, ''),
    )
    if proposal.tool_calls:
        order = same_order(plan, states, 'delivered')
        unsettled = bool(BOTH.search(intent) or (RETURN.search(intent) and EXCHANGE.search(intent)))
        choosing = bool(RETURN.search(plan) and EXCHANGE.search(plan))
        if choosing and unsettled and not ORDER_ID.search(plan):
            for ref, row in reversed(events[:index]):
                text = row.get('content') or ''
                if row['role'] == 'assistant' and RETURN.search(text) and EXCHANGE.search(text) and ORDER_ID.search(text):
                    order = same_order(text, states, 'delivered')
                    plan_ref = ref
                    break
        if order and unsettled and choosing and not PRIORITY.search(intent) and any(
            call.name in OPERATIONS and call.arguments.get('order_id') == order
            for call in proposal.tool_calls
        ):
            return {
                'condition': 'first_write_blocks_alternative',
                'order': order, 'request_source': request, 'plan_source': plan_ref,
                'state_source': states[order]['source'],
                'question': (f"For order {order}, either a return or an exchange can be submitted. "
                             'The first changes the order status and prevents the other. '
                             'Which would you like me to submit?'),
            }
        return None

    question = proposal.content or ''
    reasons = {match.group(0).lower() for match in REASON.finditer(question)}
    if len(reasons) != 2 or REASON.search(intent) or not CANCEL.search(intent):
        return None
    order = same_order(question, states, 'pending') or same_order(plan, states, 'pending')
    if not order:
        return None
    motive = next((ref for _, ref, text in reversed(user_turns[-5:])
                   if PAYMENT.search(text) and REORDER.search(text)), None)
    if motive is None and REORDER.search(intent):
        motive = next((ref for _, ref, text in reversed(user_turns[-5:])
                       if PAYMENT.search(text)), None)
    if motive is None:
        return None
    return {
        'condition': 'confirm_stated_cancellation_motive',
        'order': order, 'request_source': request, 'motive_source': motive,
        'state_source': states[order]['source'],
        'question': (f'Please confirm you want to cancel order {order} so you can reorder. '
                     'Should I record your reason as "no longer needed" for this order?'),
    }


class RetailDecisionBoundaryAgent(RetailLocalRepairAgent):
    def _generate_next_message(self, message, state):
        proposal = super()._generate_next_message(message, state)
        sources = source_messages(state.messages)
        decision = decision_question(proposal, sources, ledger(sources)['order_states'])
        if decision is None:
            return proposal

        from run_tau2_graph_live import CURRENT

        meter = CURRENT.get()
        if meter is not None:
            meter.setdefault('private_notes', []).append({'decision_boundary': decision})
        return AssistantMessage(role='assistant', content=decision['question'])
