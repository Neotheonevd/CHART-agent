"""Ground local repair decisions in observed order state and an unexecuted proposal."""

import json

from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, SystemMessage

from v28_rsi.retail_graph_contract_v5 import conflicts
from v28_rsi.retail_graph_agent_v10 import source_messages
from v28_rsi.retail_obligation_ledger import ledger


EXCHANGE = 'exchange_delivered_order_items'
RETURN = 'return_delivered_order_items'
OPERATIONS = {EXCHANGE, RETURN}


def repair_conflicts(calls, order_states):
    """Return discrepancies that change whether a proposed write can execute."""
    problems = conflicts(calls, order_states)
    for call in calls or ():
        if call.name != EXCHANGE:
            continue
        args = call.arguments
        order = args.get('order_id')
        identical = [
            old for old, new in zip(args.get('item_ids') or (), args.get('new_item_ids') or ())
            if old == new
        ]
        if identical:
            problems.append({
                'order': order, 'reason': 'same_variant_exchange_disallowed',
                'item_ids': identical,
            })
    return problems


def competing_actions(problems, order_states):
    """Identify the order, observed state, and distinct next decisions."""
    result = []
    for problem in problems:
        order = problem['order']
        state = order_states.get(order, {})
        if problem['reason'] == 'same_order_return_exchange_conflict':
            boundary = ('Both writes require delivered status. Either write changes that status.',
                        'Establish which operation the user authorizes as the sole first write.')
        elif problem['reason'] == 'same_variant_exchange_disallowed':
            boundary = ('An exchange requires a different available variant of the same product.',
                        'Check available variants if needed and get consent for a different variant, or discuss a return.')
        else:
            boundary = ('The latest receipt does not show a delivered order.',
                        'Check current status where needed; hold the delivered-order write until supported.')
        result.append({**problem, 'order_state_source': state.get('source'),
                       'blocking_fact': boundary[0], 'decision': boundary[1]})
    return result


class RetailLocalRepairAgent(llm_agent.LLMAgent):
    """Use the stock controller and intervene on a concrete repair contradiction."""

    def generate_next_message(self, message, state):
        proposal, state = super().generate_next_message(message, state)
        if not any(call.name in OPERATIONS for call in proposal.tool_calls or ()):
            return proposal, state

        history = state.messages[:-1]
        observations = ledger(source_messages(history))
        order_states = observations['order_states']
        problems = repair_conflicts(proposal.tool_calls, order_states)
        if not problems:
            return proposal, state

        dispute = competing_actions(problems, order_states)
        guidance = SystemMessage(
            role='system',
            content='You are replacing an unexecuted proposal. The action precondition check found '
            + json.dumps(dispute, ensure_ascii=False)
            + '. Propose a permitted action only if the specific action already has user consent. '
            'Ask which operation to prioritize if consent to both does not establish a priority. '
            'Independently authorized actions on other orders may continue. '
            'When discussing an exchange, preserve the requested product and verify a different '
            'variant against a product receipt before requesting consent. Never invent consent.',
        )
        reply = llm_agent.generate(
            model=self.llm, tools=self.tools,
            messages=[*state.system_messages, *history, guidance],
            call_name='retail_local_repair_dispute', **self.llm_args,
        )
        remaining = repair_conflicts(reply.tool_calls, order_states)
        if remaining:
            if any(row['reason'] == 'required_delivered_state_absent' for row in remaining):
                question = ('The order is no longer in delivered status. '
                            'I can check what options remain available.')
            elif any(row['reason'] == 'same_variant_exchange_disallowed' for row in remaining):
                question = ('An exchange requires a different available variant of the same product. '
                            'Would you like me to check the available variants or discuss a return?')
            else:
                question = ('A return and an exchange cannot both be submitted for the same order. '
                            'Which one would you like me to process?')
            reply = AssistantMessage(role='assistant', content=question)
        state.messages[-1] = reply

        from run_tau2_graph_live import CURRENT

        meter = CURRENT.get()
        if meter is not None:
            meter.setdefault('private_notes', []).append({
                'local_repair_dispute': dispute, 'unresolved_after_recheck': remaining,
            })
        return reply, state
