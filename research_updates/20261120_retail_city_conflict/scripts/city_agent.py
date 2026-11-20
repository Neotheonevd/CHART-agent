"""Revise a pending simulated Retail write when two observable address claims conflict."""
import json
from city_evidence import conflicts
from retail_evidence import digest
from address_agent import proposal_data

ARMS=("peer","neutral","customer_only","both_sources")


def factory(mode,tools,domain_policy,llm,llm_args):
    from tau2.agent import llm_agent
    from tau2.data_model.message import SystemMessage
    from v28_rsi.retail_verification_repair import RetailVerificationRepairAgent
    from run_tau2_graph_live import CURRENT

    class CityReview(RetailVerificationRepairAgent):
        def __init__(self):
            super().__init__(tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)
            self.reviewed=set()

        def generate_next_message(self,message,state):
            proposal,state=super().generate_next_message(message,state)
            history=state.messages[:-1]
            visible=[m.model_dump(mode="json") for m in history]
            matches=[c for c in conflicts(visible,proposal.model_dump(mode="json")) if c["order"] not in self.reviewed]
            if not matches:
                return proposal,state
            self.reviewed.update(c["order"] for c in matches)
            original=proposal_data(proposal)
            review=("Verify the unsent action against the customer's current request, the native policy and explicit confirmation. "
                    "Use only observed conversation and tool results. Revise the next reply or tool action when needed. "
                    "Never synthesize a shipping address. If already confirmed, avoid asking for the same detail again. "
                    "Unsent action: "+json.dumps(original,ensure_ascii=False))
            for m in matches:
                if mode in ("customer_only","both_sources"):
                    review+=f"\nFor order {m['order']} the customer named the delivery city {m['customer_city']} when referring to the address on file at message {m['customer_at']}. Check the requested destination before this write."
                if mode=="both_sources":
                    review+=f" The actual customer-profile receipt at message {m['profile_at']} gives {m['stored_city']}; the order receipt at {m['order_at']} agrees with that profile. The names conflict. If the customer already supplied and approved the complete intended address, act on the verified details while the order is still pending. Otherwise ask about the discrepancy and for whatever destination detail is missing. Confirm actual changes under the native policy."
            revised=llm_agent.generate(model=self.llm,tools=self.tools,messages=[
                *state.system_messages,*history,SystemMessage(role="system",content=review)
            ],call_name="retail_city_conflict",**self.llm_args)
            state.messages[-1]=revised
            meter=CURRENT.get()
            if meter is not None:
                meter.setdefault("private_notes",[]).append(dict(city_review=dict(
                    mode=mode,at=len(history),matches=matches,original=digest(original),revised=digest(proposal_data(revised)),
                    original_tools=[c.name for c in proposal.tool_calls or []],
                    revised_tools=[c.name for c in revised.tool_calls or []],question="?" in (revised.content or ""))))
            return revised,state
    return CityReview()
