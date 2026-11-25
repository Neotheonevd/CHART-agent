"""Retail turn-level diagnostics and arithmetic grounded in native order receipts."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import re

from tau2.data_model.message import SystemMessage

from v28_rsi.retail_execution_v9 import execution_class

PRICE = r'\$\s*\d[\d,]*\.\d{2}'
SUM = re.compile(r'(' + PRICE + r'(?:\s*\+\s*' + PRICE + r')+)\s*=\s*\*{0,2}(' + PRICE + r')')
MARKED_TOTAL = re.compile(r'(\b(?:total refund|refund total|refund amount)\b[^\n$]{0,24})(' + PRICE + r')', re.I)
SCOPE_CHANGES = re.compile(r'\b(?:instead|change my mind|hold off|pause|different (?:card|address)|don.t want)\b', re.I)
CONFLICT = re.compile(r'\b(?:same order|not comfortable|only if|prioriti[sz]e|address.*(?:profile|on file))\b', re.I)

GUIDANCE = """Use the user's current choices for each order. Apply the domain policy.
If several available variants satisfy the requested attributes, show the qualifying choices
and ask which one the user wants. Do not pick the lowest-priced variant unless they asked for
the cheapest, or presume an unspecified attribute. A later explicit choice resolves this.
Confirm writes per order. Preserve distinct authorized tasks on different orders. When a tool
receipt has inconsistent fields, identify the specific discrepancy and explain it accurately.
Do not treat that discrepancy as cancelling other authorized requests. If the user conditioned
those requests on the disputed operation, or later pauses them, stop those requests.
For return totals, use the order's exact line-item prices and the exact requested quantities.
List money amounts accurately. Avoid making up fees, restrictions, inventory, or tool outcomes."""


def money(text):
    return Decimal(text.replace('$', '').replace(',', '').strip())


def receipt_orders(sources, observations):
    orders = {}
    for pair in observations.get('calls_and_receipts', ()):
        if pair['error']:
            continue
        source = pair['receipt_source']
        try:
            value = json.loads(sources[source]['content'])
        except (ValueError, TypeError, KeyError):
            continue
        if isinstance(value, dict) and value.get('order_id') == pair['arguments'].get('order_id') and isinstance(value.get('items'), list):
            orders[value['order_id']] = value
    return orders


def confirmed_return_total(orders):
    # The native receipt names the requested returned items. Preserve duplicate-item counts.
    returns = [order for order in orders.values() if order.get('status') == 'return requested'
               and order.get('return_items')]
    if len(returns) != 1:
        return None
    order = returns[0]
    items = Counter(order['return_items'])
    total = Decimal(0)
    try:
        for line in order['items']:
            key = line['item_id']
            if items[key] > 0:
                total += Decimal(str(line['price']))
                items[key] -= 1
    except (InvalidOperation, KeyError, TypeError):
        return None
    return total if not any(items.values()) else None


def correct_quotes(reply, orders):
    if reply.tool_calls or not reply.content:
        return reply
    text = reply.content
    price_counts = []
    for order in orders.values():
        try:
            price_counts.append(Counter(Decimal(str(item['price'])) for item in order['items']))
        except (InvalidOperation, KeyError, TypeError):
            continue

    def sum_replacement(match):
        terms = Counter(money(term) for term in re.findall(PRICE, match.group(1)))
        if not any(terms <= prices for prices in price_counts):
            return match.group(0)
        total = sum(value * count for value, count in terms.items())
        return match.group(0)[:-len(match.group(2))] + f'${total:,.2f}'

    text = SUM.sub(sum_replacement,text)
    total = confirmed_return_total(orders)
    if total is not None and len(orders) and 'return' in text.lower():
        # A quote maps to the sole confirmed return when it mentions its order or no order ID.
        returned = next(order['order_id'] for order in orders.values()
                        if order.get('status')=='return requested' and order.get('return_items'))
        mentioned = re.findall(r'#W\d+', text)
        if not mentioned or set(mentioned)=={returned}:
            text = MARKED_TOTAL.sub(lambda m:m.group(1)+f'${total:,.2f}',text)
    return reply.model_copy(update={'content':text}) if text!=reply.content else reply


def reason_to_review(message, observations, active, previous_notes):
    pairs = observations.get('calls_and_receipts', [])
    if not pairs:
        return None
    last = pairs[-1]
    if last['error'] and last['receipt_source'] not in previous_notes:
        return ('tool_error',last['receipt_source'])
    stalled = observations.get('stalled_reads', [])
    if stalled and stalled[-1]['source'] not in previous_notes:
        return ('stalled_read',stalled[-1]['source'])
    text = message.content if getattr(message,'role',None)=='user' else ''
    if text and (SCOPE_CHANGES.search(text) or CONFLICT.search(text)):
        return ('changed_or_ambiguous_intent',text)
    if active:
        return ('applicable_skill',tuple(sorted(active)))
    return None


def wrap(parent):
    class ReceiptAwareAgent(execution_class(parent)):
        def generate_next_message(self, message, state):
            from run_tau2_graph_live import CURRENT

            old = state.system_messages
            state.system_messages = [*old,SystemMessage(role='system',content=GUIDANCE)]
            try:
                reply, state = super().generate_next_message(message,state)
                graph = self.graphs[-1]
                observed = graph.get('observed_ledger', {})
                checked = correct_quotes(reply,receipt_orders(graph['sources'],observed))
                if checked is not reply:
                    state.messages[-1]=checked
                    meter=CURRENT.get()
                    if meter is not None:
                        meter.setdefault('private_notes',[]).append({'receipt_arithmetic':True})
                return checked,state
            finally:
                state.system_messages=old
    return ReceiptAwareAgent
