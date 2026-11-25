"""Retail development candidate: source-grounded outstanding-goal review."""
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import SystemMessage

REVIEW = """Before selecting your next action, reconcile the visible conversation and tool receipts.
Track each requested goal separately: source event, target entity, prerequisites, user consent,
executed action, confirming receipt, and remaining blocker. A request is not execution;
a successful local action does not complete unrelated goals. Respect later withdrawals of consent.
For conflicting interpretations, identify the missing fact and ask a focused confirmation or
read the relevant existing record. An address already present in another order can be a candidate
for the requested destination: ask the user to confirm it instead of assuming a third address is required.
For repeated identical items, preserve multiplicity and collect the complete replacement mapping
before an irreversible one-time call. Check the combined price difference and supported payment
method from actual receipts. If constraints are incompatible, explain the blocker and request
an allowed alternative; never invent a payment method, permission, policy, or successful write.
Before transfer or completion, review all outstanding requested goals. Ask a focused clarification
when a resolvable ambiguity remains. Do not redo confirmed writes. Do not execute actions the
user has chosen to do themselves. Follow the domain policy over this fallible review guidance.
"""

class RetailEvidenceAgent(LLMAgent):
    def generate_next_message(self, message, state):
        previous = state.system_messages
        state.system_messages = [*previous, SystemMessage(role="system", content=REVIEW)]
        try:
            return super().generate_next_message(message, state)
        finally:
            state.system_messages = previous
