"""One prefix-only Airline intervention per episode, with an idempotent veto receipt."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'airline_transfer_20261118/state_contracts'))
import study


class Guard:
    def __init__(self, clock, reduced=False, saved_receipt=None):
        self.clock = clock
        self.families = {'itinerary','departure','eligibility'} if reduced else set(study.policy.FAMILIES)
        self.receipt = saved_receipt

    def before_call(self, public_prefix, call, ordinal=0):
        """Invoke immediately before dispatch. A returned receipt suppresses this one tool call."""
        key = study.parent.candidates.digest([call['name'],call['arguments']])
        index = len(public_prefix)
        if self.receipt:
            ref = self.receipt['ref']
            return self.receipt if (index,ordinal,key) == (ref['message'],ref['call'],ref['arguments_sha256']) else None
        if call['name'] not in study.policy.WRITES:
            return None
        items,_ = study.policy.candidates([*public_prefix,dict(role='assistant',tool_calls=[call])],self.clock,study.parent.candidates.digest)
        current = next((v for v in reversed(items) if v['ref']['message']==index and self.families.intersection(v['evidence'])),None)
        if current:
            self.receipt = dict(ref=dict(current['ref'],call=ordinal), evidence={k:v for k,v in current['evidence'].items() if k in self.families})
        return self.receipt
