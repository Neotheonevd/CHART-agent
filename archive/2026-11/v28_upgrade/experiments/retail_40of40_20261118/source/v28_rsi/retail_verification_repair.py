"""Recover a failed Retail lookup when the customer has moved."""

import re

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage

from v28_rsi.retail_decision_boundaries_v2 import RetailDecisionBoundaryAgent
from v28_rsi.retail_graph_agent_v10 import source_messages
from v28_rsi.retail_obligation_ledger import ledger


MOVE = re.compile(
    r"\b(?:moved|relocated)\s+(?:from|to|away)\b|"
    r"\b(?:just|recently)\s+(?:moved|relocated)\b",
    re.I,
)
NAME_ZIP = 'find_user_id_by_name_zip'
IDENTITY_LOOKUPS = {NAME_ZIP, 'find_user_id_by_email'}
ASK_PREVIOUS_ZIP = (
    "I couldn't verify the account with that ZIP code. Since you mentioned moving, "
    'what ZIP code was on your account before the move?'
)


def verification_dispute(sources):
    """Bind the failed lookup to the customer's earlier statement about moving."""
    receipt_ref, receipt = next(reversed(sources.items()))
    if receipt['role'] != 'tool' or (receipt.get('content') or '').strip() != 'Error: User not found':
        return None

    attempts = ledger(sources)['calls_and_receipts']
    lookup = next((row for row in reversed(attempts) if row['receipt_source'] == receipt_ref), None)
    if not lookup or lookup['name'] != NAME_ZIP or not lookup['error']:
        return None
    if any(row['name'] in IDENTITY_LOOKUPS and not row['error'] for row in attempts):
        return None
    if any(row['role'] == 'assistant' and row.get('content') == ASK_PREVIOUS_ZIP for row in sources.values()):
        return None

    move_ref = next((ref for ref, row in reversed(sources.items())
                     if row['role'] == 'user' and MOVE.search(row.get('content') or '')), None)
    if move_ref is None:
        return None
    return {
        'condition': 'account_zip_may_predate_move',
        'move_source': move_ref, 'lookup_source': lookup['call_source'],
        'receipt_source': receipt_ref, 'next_check': 'ask_previous_account_zip',
    }


class RetailVerificationRepairAgent(RetailDecisionBoundaryAgent):
    def _generate_next_message(self, message, state):
        incoming = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        if len(incoming) != 1 or not isinstance(incoming[0], ToolMessage):
            return super()._generate_next_message(message, state)
        dispute = verification_dispute(source_messages([*state.messages, *incoming]))
        if dispute is None:
            return super()._generate_next_message(message, state)

        from run_tau2_graph_live import CURRENT

        state.messages.extend(incoming)
        meter = CURRENT.get()
        if meter is not None:
            meter.setdefault('private_notes', []).append({'verification_dispute': dispute})
        return AssistantMessage(role='assistant', content=ASK_PREVIOUS_ZIP)
