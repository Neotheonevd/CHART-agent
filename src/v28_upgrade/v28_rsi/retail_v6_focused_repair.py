"""Two local corrections on the frozen Retail v6 graph controller."""

import json
import re

from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, SystemMessage

from v28_rsi.retail_cancellation_grounding import grounded_cancellation_reply
from v28_rsi.retail_execution_v9 import cancellation_response
from v28_rsi.retail_graph_agent_v6 import RetailGraphAgent
from v28_rsi.retail_skill_routing import address_candidates


ADDRESS = re.compile(r'\b(?:address|shipping)\b', re.I)
ON_FILE = re.compile(r'\b(?:saved|on file|on my|under my|already|profile|check)\b', re.I)
REQUEST_WITHDRAWN = re.compile(r'\b(?:skip|hold off|leave unchanged|pause|do not change)\b', re.I)
UNSUPPORTED_ABSENCE = re.compile(
    r"\b(?:no\s+.{0,32}\baddress|only\s+.{0,24}\baddress|"
    r"provide\s+.{0,42}\baddress|need\s+.{0,30}\baddress|"
    r"can.t\s+.{0,30}\baddress)\b",
    re.I,
)


def locators(address):
    city = str(address.get('city') or '').strip()
    postcode = str(address.get('zip') or '').strip()
    names = {city, postcode}
    words = re.findall(r'[A-Za-z]+', city)
    if len(words) >= 2:
        initials = ''.join(word[0] for word in words)
        names.add(initials + 'C')
        if len(initials) >= 3:
            names.add(initials)
    return {name for name in names if len(name) >= 3}


def contradicted_address_claim(reply, sources):
    if reply.tool_calls or not UNSUPPORTED_ABSENCE.search(reply.content or ''):
        return []
    latest = next((row.get('content') or '' for row in reversed(list(sources.values()))
                   if row['role'] == 'user'), '')
    if not ADDRESS.search(latest) or not ON_FILE.search(latest) or REQUEST_WITHDRAWN.search(latest):
        return []
    observed = address_candidates(sources)
    owners = {row['user_id'] for row in observed if row['order_id'] is None and row['user_id']}
    if len(owners) != 1:
        return []

    found = {}
    for candidate in observed:
        if candidate['user_id'] not in owners:
            continue
        address = candidate['address']
        if any(re.search(r'\b' + re.escape(name) + r'\b', latest, re.I)
               for name in locators(address)):
            found[json.dumps(address, sort_keys=True)] = candidate
    return list(found.values())


class RetailV6FocusedRepair(RetailGraphAgent):
    def generate_next_message(self, message, state):
        proposal, state = super().generate_next_message(message, state)
        graph = self.graphs[-1]
        observations = graph.get('observed_ledger', {})
        order_states = observations.get('order_states', {})
        history = state.messages[:-1]
        checked = grounded_cancellation_reply(proposal, history, order_states)
        if checked is proposal:
            checked = cancellation_response(proposal, history, order_states)

        candidates = contradicted_address_claim(checked, graph['sources'])
        if candidates:
            correction = SystemMessage(
                role='system',
                content='Reconsider your unexecuted reply in light of these observed same-account address candidates: '
                + json.dumps(candidates, ensure_ascii=False)
                + '. The profile address and addresses on the user\'s own orders are different evidence. '
                'State where you found a matching candidate and ask the user to confirm it before any write. '
                'Keep other separately requested tasks open. Do not write to the account in this turn.',
            )
            checked = llm_agent.generate(
                model=self.llm, tools=[], messages=[*state.system_messages, *history, correction],
                call_name='retail_v6_address_dispute', **self.llm_args,
            )
            if checked.tool_calls or not checked.content:
                checked = AssistantMessage(
                    role='assistant',
                    content=('I found a potentially matching address on one of your existing orders. '
                             'May I confirm which address you want before making any changes?'),
                )

        state.messages[-1] = checked
        if checked is not proposal:
            from run_tau2_graph_live import CURRENT

            meter = CURRENT.get()
            if meter is not None:
                meter.setdefault('private_notes', []).append({
                    'v6_local_dispute': 'address_source' if candidates else 'cancellation_motive',
                    'sources': [row['source'] for row in candidates],
                })
        return checked, state
