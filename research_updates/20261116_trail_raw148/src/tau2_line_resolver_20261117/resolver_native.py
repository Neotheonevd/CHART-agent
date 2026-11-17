"""Native agent wrapper; only scripted read actions, never scripted repairs."""
import sys
from pathlib import Path
TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK.parent/'tau2_native_live_20261116'))
from run_repair import *
from line_resolver import assess, Resolver, READ_TOOLS

NOTICE = '''The following identity-acquisition record was mechanically derived from the new native read-only tool receipts in your history. It binds the user's reported phone to observed customer/line identifiers; it does not certify intent, diagnose a cause, authorize a repair, establish consent or prove service recovery. Use the actual receipts to address the reported line. Earlier operations on another line do not establish this line's state. If unresolved, clarify or use permitted tools rather than guessing. Follow the original policy and user confirmation requirements; all repair choices remain yours.'''


class ResolvingAgent(GuidedAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checked = False
        self.initial = None
        self.resolver = None
        self.pending = None
        self.notice_added = False
        self.serial = 0

    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, N.messages.MultiToolMessage) else [message]
        if not self.checked:
            self.initial = assess(state.messages + incoming)
            self.checked = True
            if self.initial['trigger']:
                self.resolver = Resolver(self.initial)
        elif self.pending:
            assert len(incoming) == 1
            self.resolver.consume(self.pending, incoming[0]);self.pending = None
        if self.resolver and self.resolver.request():
            request = self.resolver.request()
            assert request['name'] in READ_TOOLS and request['name'] in {t.name for t in self.tools}
            self.serial += 1
            identifier = 'entity_read_' + str(self.serial) + '_' + digest(request)[:12]
            used = {c.id for m in state.messages + incoming if getattr(m, 'tool_calls', None) for c in m.tool_calls}
            if identifier in used:
                raise ValueError('Resolver native call ID collision')
            answer = N.messages.AssistantMessage(role='assistant', tool_calls=[N.messages.ToolCall(id=identifier, requestor='assistant', **request)])
            self.pending = identifier
            state.messages.extend(incoming + [answer])
            return answer, state
        if self.resolver and not self.notice_added:
            assert self.resolver.result is not None
            state.system_messages.append(N.messages.SystemMessage(role='system', content=NOTICE+'\n'+canonical(self.resolver.result)))
            self.notice_added = True
        return super().generate_next_message(message, state)

    def audit_record(self):
        return dict(initial=self.initial, scripted_native_reads=self.serial,
                    reads=self.resolver.reads if self.resolver else [],
                    resolution=self.resolver.result if self.resolver else None,
                    model_selected_calls_rewritten=0, scripted_mutations=0)


def participants(safe, env, plan, enabled):
    cls = ResolvingAgent if enabled else GuidedAgent
    agent = cls(tools=env.get_tools(), domain_policy=env.get_policy(), guidance=plan, llm='deepseek-flash',
                llm_args=dict(audit_role='agent', temperature=0, num_retries=0))
    user = API.UserSimulator(tools=env.get_user_tools(), instructions=str(safe.user_scenario), llm='deepseek-flash',
                             llm_args=dict(audit_role='user', temperature=0, num_retries=0))
    return agent, user
