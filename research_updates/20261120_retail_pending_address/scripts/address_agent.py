"""Intervene once on an unsent item write with an outstanding, scoped shipping request."""
import json

import retail_evidence
from scope import pending, train_transitions

ARMS = ("peer", "neutral", "policy", "experience")


def proposal_data(message):
    return dict(content=message.content, tools=[{"name": t.name, "arguments": t.arguments} for t in message.tool_calls or []])


def make_agent(mode, memory, tools, domain_policy, llm, llm_args):
    from tau2.agent import llm_agent
    from tau2.data_model.message import SystemMessage
    from run_tau2_graph_live import CURRENT
    from v28_rsi.retail_verification_repair import RetailVerificationRepairAgent

    class ShippingAgent(RetailVerificationRepairAgent):
        def __init__(self):
            super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
            self.reviewed_orders = set()
            self.sources = train_transitions(memory)

        def generate_next_message(self, message, state):
            proposal, state = super().generate_next_message(message, state)
            history = state.messages[:-1]
            visible = [m.model_dump(mode="json") for m in history]
            matches = [m for m in pending(visible, proposal.model_dump(mode="json")) if m["order"] not in self.reviewed_orders]
            if not matches:
                return proposal, state
            self.reviewed_orders.update(m["order"] for m in matches)
            original = proposal_data(proposal)
            review = (
                "Review your unsent proposal against the official Retail policy, the customer's requests and the most recent "
                "specific confirmation. Choose one next tool or reply. Obtain explicit confirmation of the action details "
                "before a write. The conversation and tool receipts above are the only source of order or address values. "
                "Unsent proposal: " + json.dumps(original, ensure_ascii=False)
            )
            if mode in ("policy", "experience"):
                for match in matches:
                    review += (
                        f"\nFor {match['order']} the customer raised a shipping-address request, scoped in conversation "
                        f"messages {match['requested_at']} and {match['resolved_scope_at']}. A native receipt at message "
                        f"{match['order_observed_at']} gives the current order. Inspect the request, the actual address, "
                        "and exactly what the customer confirmed. When an authorized address change is still needed, "
                        "the policy requires doing it while the order is pending, before the one-time item modification. "
                        "If the destination is already correct, continue with the customer's other confirmed action. "
                        "If a needed detail or consent is missing, ask only for that detail."
                    )
            if mode == "experience" and self.sources:
                review += (
                    f"\nOn {len(self.sources)} other training orders the item-change tool moved the order from pending "
                    "to a different status. Check the shipping outcome against its receipt before issuing the closing item action."
                )
            revised = llm_agent.generate(
                model=self.llm, tools=self.tools, messages=[*state.system_messages, *history, SystemMessage(role="system", content=review)],
                call_name="retail_address_review", **self.llm_args)
            state.messages[-1] = revised
            meter = CURRENT.get()
            if meter is not None:
                meter.setdefault("private_notes", []).append(dict(address_review=dict(
                    at=len(history), matches=matches, mode=mode,
                    prior_tasks=self.sources if mode == "experience" else [],
                    proposal=retail_evidence.digest(original), revised=retail_evidence.digest(proposal_data(revised)),
                    original_tools=[c.name for c in proposal.tool_calls or []], revised_tools=[c.name for c in revised.tool_calls or []],
                    asked_question="?" in (revised.content or ""), unchanged=original == proposal_data(revised))))
            return revised, state

    return ShippingAgent()
