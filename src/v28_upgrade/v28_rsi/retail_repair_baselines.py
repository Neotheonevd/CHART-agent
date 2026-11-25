"""Budgeted Retail continuation adaptations of ReAct and Reflexion, not original benchmark reproductions."""
from tau2.agent import llm_agent
from tau2.data_model.message import SystemMessage, MultiToolMessage, AssistantMessage
from types import SimpleNamespace


class DeliberativeAgent(llm_agent.LLMAgent):
    def __init__(self, *, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.reflections = []
        self.last_reflection = -1
        self.private_log = []

    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        history = [*state.messages, *incoming]
        public_error = any(getattr(m, 'error', False) for m in incoming)
        graph = SimpleNamespace(outcome='failed' if public_error or not self.private_log else 'unknown', retest=len(history))
        reflection = (self.mode == 'reflexion' and graph.outcome == 'failed'
                      and graph.retest > self.last_reflection and len(self.reflections) < 4)
        instruction = (
            'Write a concise private decision note using only the observed conversation and tool outputs. '
            'Distinguish known facts from hypotheses. State the next useful action and its expected observation. '
            'Respect the official policy, user consent and user-owned actions. Do not invent tool outcomes. '
            'This is internal analysis, not a message to the user. Do not call tools in this note.'
        )
        if reflection:
            instruction += (' The archived attempt failed or an observed tool returned an error. Reflect on the attempted repair, identify '
                            'an unsupported assumption or remaining cause, and write a concrete revised approach. '
                            'Preserve verified partial fixes. Do not assume access to evaluator feedback.')
        if self.reflections:
            instruction += '\nPrevious verbal reflections:\n' + '\n'.join(self.reflections[-4:])
        # Uses patched llm_agent.generate: private reasoning/reflection consumes
        # the same per-agent call/token allowance as ordinary actions.
        note = llm_agent.generate(model=self.llm, tools=[],
                                 messages=[*state.system_messages, *history,
                                           SystemMessage(role='system', content=instruction)],
                                 call_name='private_reflection' if reflection else 'private_react', **self.llm_args)
        content = (note.content or '')[:4500]
        record = {'turn':len(history),'reflection':reflection,'note':content}
        self.private_log.append(record)
        from run_tau2_graph_live import CURRENT
        meter = CURRENT.get()
        if meter is not None:
            meter.setdefault('private_notes',[]).append(record)
        if reflection:
            self.reflections.append(content)
            self.last_reflection = graph.retest
        original = state.system_messages
        state.system_messages = [*original, SystemMessage(role='system',content=(
            'Private decision note (fallible; follow current evidence and policy):\n'+content+
            '\nSelect one next tool action or user message. Do not expose the private note.'))]
        try:
            response = self._generate_next_message(message,state)
        finally:
            state.system_messages = original
        state.messages.append(response)
        return response,state


def register():
    from tau2.registry import registry
    for mode in ('react','reflexion'):
        existing = registry.get_agent_factory('matched_'+mode)
        if existing is not None:
            if getattr(existing, '__module__', None) != __name__:
                raise RuntimeError('Conflicting baseline factory')
            continue
        def factory(tools,domain_policy,llm,llm_args, mode=mode,**_):
            return DeliberativeAgent(mode=mode,tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)
        registry.register_agent_factory(factory, 'matched_'+mode)
