"""Apply the existing intent-grounded cancellation check to formatted replies."""

import re

from v28_rsi.retail_execution_v9 import REASON_MENU, cancellation_response


FORMATTED_REASON = re.compile(
    r'(?P<left>\*{1,2}|_{1,2}|`)(?P<reason>["“‘\x27]?'
    r'(?:no longer needed|ordered by mistake)["”’\x27]?)(?P=left)',
    re.I,
)


def grounded_cancellation_reply(reply, history, order_states):
    if reply.tool_calls or not reply.content:
        return reply
    plain = FORMATTED_REASON.sub(r'\g<reason>', reply.content)
    if plain == reply.content or not REASON_MENU.search(plain):
        return reply
    normalized = reply.model_copy(update={'content': plain})
    checked = cancellation_response(normalized, history, order_states)
    return reply if checked is normalized else checked


def cancellation_class(parent):
    class GroundedCancellationAgent(parent):
        def generate_next_message(self, message, state):
            from run_tau2_graph_live import CURRENT

            reply, state = super().generate_next_message(message, state)
            observations = self.graphs[-1].get('observed_ledger', {})
            checked = grounded_cancellation_reply(
                reply, state.messages[:-1], observations.get('order_states', {}),
            )
            if checked is not reply:
                state.messages[-1] = checked
                meter = CURRENT.get()
                if meter is not None:
                    meter.setdefault('private_notes', []).append(
                        {'formatted_cancellation_menu_grounded': True},
                    )
            return checked, state

    return GroundedCancellationAgent
