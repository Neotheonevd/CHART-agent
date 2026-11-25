"""Retail execution checks bound to visible intent and native tool receipts."""
import json
import re

from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, SystemMessage

from v28_rsi.retail_graph_contract_v5 import conflicts
from v28_rsi.retail_payment_handoff import payment_conflicts
from v28_rsi.retail_skill_routing import scopes


REASONS = re.compile(r'\b(?:no longer needed|ordered by mistake)\b', re.I)
REASON_MENU = re.compile(
    r'(?P<left>["“‘\x27]?)\b(no longer needed|ordered by mistake)\b["”’\x27]?'
    r'\s*(?:,?\s+or\s+|\s*/\s*)["“‘\x27]?\b(no longer needed|ordered by mistake)\b["”’\x27]?',
    re.I,
)
AFFORDABILITY = re.compile(
    r"\b(?:afford|budget|card limit|card balance|split (?:the )?payment|"
    r"card only has|total down to|no longer need|don.t need)\b", re.I,
)
REASON_QUESTION = re.compile(r"\b(?:cancellation reason|reason for (?:the )?cancell?ing|what.s the reason|which reason)\b", re.I)
ORDER_ID = re.compile(r'#W\d+', re.I)
TOOL_SCOPES = {
    'cancel_pending_order': 'cancel',
    'modify_pending_order_address': 'address',
    'modify_user_address': 'address',
    'modify_pending_order_items': 'modify',
    'exchange_delivered_order_items': 'exchange',
    'return_delivered_order_items': 'return',
}


def skill_scope(rule):
    # Classify the operation the skill governs, not incidental terms later in the rule.
    lead = re.split(r'[:;\n]', rule, maxsplit=1)[0]
    operation = scopes(lead)
    return next(iter(operation)) if len(operation) == 1 else None


def select_skills(active, sources):
    latest = next((m.get('content') or '' for m in reversed(list(sources.values()))
                   if m.get('role') == 'user'), '')
    # Earlier turns cannot reintroduce a skill after the user changes or pauses the request.
    current = scopes(latest)
    if re.search(r"\b(?:hold off|untouched|don.t|do not|pause|instead|not cancel)\b", latest, re.I):
        current = set()
    selected, audit = {}, []
    for key, record in active.items():
        operation = skill_scope(record['rule'])
        eligible = record.get('validated') is True and operation in current
        audit.append({'key': key, 'selected': eligible, 'skill_scope': operation,
                      'current_scopes': sorted(current),
                      'reason': 'visible_operation_matches' if eligible else 'unmatched_or_unvalidated'})
        if eligible:
            selected[key] = record
    return selected, audit


def witnessed_skill(rule, citations, graph):
    if not isinstance(citations, list) or not citations or not all(
        isinstance(ref, str) and ref in graph['sources'] for ref in citations
    ):
        return False
    operation = skill_scope(rule)
    if operation is None:
        return False
    cited = set(citations)
    outcomes = {
        ref for edge in graph['repair_edges'] if edge.get('kind') == 'observed_outcome'
        for ref in edge['sources'] if ref in cited
    }
    return any(
        not row['error'] and TOOL_SCOPES.get(row['name']) == operation
        and row['receipt_source'] in outcomes
        for row in graph.get('observed_ledger', {}).get('calls_and_receipts', [])
    )


def cancellation_response(reply, history, states):
    """Ground a reason prompt in the expressed motive, with no tool call changes."""
    if reply.tool_calls or not reply.content:
        return reply
    has_menu = REASON_MENU.search(reply.content)
    if not has_menu and not REASON_QUESTION.search(reply.content):
        return reply
    users = [m.content or '' for m in history if m.role == 'user']
    latest = users[-1] if users else ''
    if REASONS.search(latest):
        return reply
    text = re.sub(
        r'\([^()\n]*' + REASON_MENU.pattern + r'[^()\n]*\)',
        '(after confirming your reason)', reply.content, flags=re.I,
    )
    text = REASON_MENU.sub('your reason for cancelling', text)
    pending = [order for order, fact in states.items() if fact['status'] == 'pending']
    latest_orders = ORDER_ID.findall(latest)
    text_orders = ORDER_ID.findall(reply.content)
    order = next((x for x in [*latest_orders, *text_orders] if x in pending), None)
    if order is None and len(pending) == 1:
        order = pending[0]
    asks_cancel = re.search(r'\b(?:please\s+cancel|cancel\s+(?:the|this|my|that)\s+(?:whole\s+|entire\s+)?order)\b', latest, re.I)
    item_only = re.search(r'\b(?:just|only)\b.{0,25}\b(?:item|one)\b', latest, re.I)
    if order and asks_cancel and not item_only and any(AFFORDABILITY.search(m) for m in users[-4:]):
        text = (f'Please confirm that you want to cancel the entire order {order} because you '
                'no longer need it given the cost or payment constraint you described. '
                'Is that correct, or is there another reason?')
    return reply.model_copy(update={'content': text}) if text != reply.content else reply


def violations_for(reply, history, ledger):
    states = ledger.get('order_states', {})
    calls = reply.tool_calls or []
    violations = conflicts(calls, states) + payment_conflicts(history, calls)
    locked = set()
    for call in calls:
        name, args = call.name, call.arguments
        order = args.get('order_id')
        if name.startswith(('modify_pending_order_', 'cancel_pending_order')):
            known = states.get(order)
            if known and known['status'] != 'pending':
                violations.append({'order': order, 'reason': 'required_pending_state_absent',
                                   'source': known['source']})
            if order in locked:
                violations.append({'order': order, 'reason': 'operation_after_order_lock'})
        if name in ('modify_pending_order_items', 'cancel_pending_order'):
            locked.add(order)
    return violations


EXECUTOR_GUIDANCE = """Keep confirmation brief. Use the customer's stated motive when discussing cancellation.
When proposing cancellation as an option, offer the operation without listing reason codes.
After the customer requests full cancellation, confirm the order and any stated policy-valid reason.
If budget or changed need is the stated motive, ask whether 'no longer needed' describes it.
Ask neutrally when no motive is known. Always honor a later explicit allowed reason.
For an address request, look for a matching candidate in the customer's observed profile and
other order receipts. Confirm it with the customer. Before a one-time item change, complete
any separately authorized address change on that order first and check its receipt.
A withdrawal or pause overrides prior authorization. All writes require policy and consent."""


def execution_class(parent):
    class RetailExecutionAgent(parent):
        def generate_next_message(self, message, state):
            from run_tau2_graph_live import CURRENT

            old = state.system_messages
            state.system_messages = [*old, SystemMessage(role='system', content=EXECUTOR_GUIDANCE)]
            try:
                reply, state = super().generate_next_message(message, state)
                assert state.messages[-1] is reply
                history = state.messages[:-1]
                ledger = self.graphs[-1].get('observed_ledger', {})
                rejected = violations_for(reply, history, ledger)
                if rejected:
                    correction = SystemMessage(
                        role='system',
                        content='Revise this unexecuted proposal to satisfy the observed prerequisites: '
                        + json.dumps(rejected)
                        + '. Do not choose a different action without current authorization. '
                        'If necessary ask a focused question. Await the address receipt before item modification.',
                    )
                    reply = llm_agent.generate(
                        model=self.llm, tools=self.tools,
                        messages=[*state.system_messages, *history, correction],
                        call_name='retail_final_execution_check', **self.llm_args,
                    )
                    if violations_for(reply, history, ledger):
                        reply = AssistantMessage(
                            role='assistant',
                            content='I need to resolve the order status or the requested changes before submitting them.',
                        )
                checked = cancellation_response(reply, history, ledger.get('order_states', {}))
                state.messages[-1] = checked
                meter = CURRENT.get()
                if meter is not None and (rejected or checked is not reply):
                    meter.setdefault('private_notes', []).append({
                        'final_execution_check': rejected,
                        'cancellation_reason_menu_removed': checked is not reply,
                    })
                return checked, state
            finally:
                state.system_messages = old

    return RetailExecutionAgent
