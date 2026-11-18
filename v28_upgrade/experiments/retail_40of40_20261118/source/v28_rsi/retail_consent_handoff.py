"""Bounded, metered correction of redundant confirmation after explicit assent."""
import re
from tau2.agent import llm_agent
from tau2.data_model.message import SystemMessage

ASSENT=re.compile(r'^\s*(yes|please (?:go ahead|proceed)|go ahead|confirmed)\b',re.I)
CONFIRM=re.compile(r'\b(?:please confirm|could you confirm|can you confirm|confirm (?:that |you |whether )|would you like me to proceed)\b',re.I)
CHANGE=re.compile(r'\b(?:but|instead|actually|except|only if|do not|don.t|change|different)\b',re.I)

def redundant_confirmation(message,prior,response):
    if getattr(message,'role',None)!='user' or not ASSENT.search(message.content or ''):return False
    if CHANGE.search(message.content or ''):return False
    last=next((m for m in reversed(prior) if m.role=='assistant' and m.content),None)
    return bool(last and CONFIRM.search(last.content) and not response.tool_calls and CONFIRM.search(response.content or ''))

def corrected_class(parent):
    class ConsentHandoffAgent(parent):
        def generate_next_message(self,message,state):
            prior=list(state.messages)
            response,state=super().generate_next_message(message,state)
            if not redundant_confirmation(message,prior,response):return response,state
            # Discard only the unexecuted redundant proposal, never user input or a tool result.
            assert state.messages[-1] is response
            state.messages.pop()
            correction=SystemMessage(role='system',content=(
                'Your unexecuted proposal repeated the confirmation just answered by the user. '
                'Check whether that assent covers the exact action, items, payment and current prerequisites. '
                'If all required fields are already present and unchanged, select the authorized tool action now. '
                'If a specific required fact is missing or changed, ask only for that fact. '
                'Do not invent consent, execute withdrawn actions, repeat an unrelated read or claim success without a receipt.'))
            response=llm_agent.generate(model=self.llm,tools=self.tools,
                messages=[*state.system_messages,*state.messages,correction],
                call_name='retail_consent_handoff_correction',**self.llm_args)
            state.messages.append(response)
            from run_tau2_graph_live import CURRENT
            meter=CURRENT.get()
            if meter is not None:meter.setdefault('private_notes',[]).append({'handoff_correction':True,'extra_call_metered':True})
            return response,state
    return ConsentHandoffAgent
