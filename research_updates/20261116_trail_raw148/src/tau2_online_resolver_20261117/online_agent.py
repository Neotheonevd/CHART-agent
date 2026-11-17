"""Apply the tested read-only resolver online after an ordinary native lookup.

Before activation the model input is exactly the original LLMAgent input.
There is at most one resolver activation per trial, no diagnostic planner,
no failed-trial prefix and no evaluator feedback.
"""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'tau2_line_resolver_20261117'))
from resolver_native import *


class OnlineResolver(ResolvingAgent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,guidance={},**kwargs)

    @property
    def system_prompt(self):
        return API.LLMAgent.system_prompt.fget(self)

    def generate_next_message(self,message,state):
        # Initial conversation has no completed account lookup. Re-assess as
        # actual new agent-visible observations arrive, but never restart a
        # completed or failed acquisition attempt.
        if self.resolver is None:
            self.checked=False
        return super().generate_next_message(message,state)


def participants_online(safe,env,enabled):
    cls=OnlineResolver if enabled else API.LLMAgent
    agent=cls(tools=env.get_tools(),domain_policy=env.get_policy(),llm='deepseek-flash',
              llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(safe.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    return agent,user
