"""Attach one operation-specific revision to the collaborator's frozen Retail controller."""
import json

import retail_evidence as evidence

ARMS=("peer","full","no_payment","no_order","no_memory","neutral","stock")


def make_agent(mode,memory,tools,domain_policy,llm,llm_args):
    from tau2.agent import llm_agent
    from tau2.data_model.message import AssistantMessage,SystemMessage
    from v28_rsi.retail_verification_repair import RetailVerificationRepairAgent
    from run_tau2_graph_live import CURRENT
    if mode=="stock":
        return llm_agent.LLMAgent(tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)
    if mode=="peer":
        return RetailVerificationRepairAgent(tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)
    class ScopedRetailAgent(RetailVerificationRepairAgent):
        def __init__(self):
            super().__init__(tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)
            self.reviewed=set()

        def generate_next_message(self,message,state):
            proposed,state=super().generate_next_message(message,state)
            history=state.messages[:-1]
            visible=[m.model_dump(mode="json") for m in history]
            draft=proposed.model_dump(mode="json")
            reasons=[r for r in evidence.detect(visible,draft) if r["kind"] not in self.reviewed and
                     not (mode=="no_payment" and r["kind"]=="payment" or mode=="no_order" and r["kind"]=="sequence")]
            if not reasons:
                return proposed,state
            self.reviewed.update(r["kind"] for r in reasons)
            details,refs=evidence.guidance(reasons,[] if mode in ("no_memory","neutral") else memory)
            unsent=dict(text=draft.get("content"),calls=[dict(name=c["name"],arguments=c["arguments"]) for c in draft.get("tool_calls") or []])
            text=("Review this unsent proposal against the official Retail policy, the customer's most recent specific consent and the actual tool returns. "
                  "Choose one next tool or one message. Do not perform or promise an unconfirmed write. Unsent proposal: "+json.dumps(unsent,ensure_ascii=False))
            if mode!="neutral":
                text+="\n"+details
            revised=llm_agent.generate(model=self.llm,tools=self.tools,messages=[*state.system_messages,*history,SystemMessage(role="system",content=text)],
                                       call_name="retail_scoped_revision",**self.llm_args)
            revised_obj=revised.model_dump(mode="json")
            remainder=evidence.detect(visible,revised_obj)
            unresolved=[r for r in remainder if any(x["kind"]==r["kind"] for x in reasons)]
            fallback=None
            if any(r["condition"]=="return_to_nonoriginal_nongift" for r in unresolved):
                revised=AssistantMessage(role="assistant",content="For this return I can use the original payment method or an existing gift card. Which eligible method would you like to use?")
                fallback="ask_return_tender"
            elif any(r["kind"]=="sequence" for r in unresolved):
                ids=[c.arguments.get("order_id") for c in revised.tool_calls]
                if all(ids) and len(set(ids))!=len(ids):
                    revised=AssistantMessage(role="assistant",content="Some of these changes affect the same order and may prevent a later change. Which action do you want completed first?")
                    fallback="ask_priority"
                else:
                    revised=revised.model_copy(update={"tool_calls":[revised.tool_calls[0]],"content":None})
                    fallback="one_proposed_action"
            state.messages[-1]=revised
            meter=CURRENT.get()
            if meter is not None:
                meter.setdefault("private_notes",[]).append({"scope_review":{
                    "at":len(history),"conditions":[r["condition"] for r in reasons],"source_graph":reasons,"prior_facts":refs,
                    "proposal":evidence.digest(unsent),"revised":evidence.digest({"content":revised.content,"calls":[[c.name,c.arguments] for c in revised.tool_calls or []]}),
                    "fallback":fallback,"neutral":mode=="neutral"}})
            return revised,state
    return ScopedRetailAgent()
