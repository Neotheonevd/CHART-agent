"""Source-preserving integration of the prepared proposer-window change."""
from pathlib import Path
import sys
THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent / 'who_state_flow_v2_20261117'))
from adapter import *
from context import augment
import json


class ContextCase(flow.StateFlowCase):
    def ask(self, folder, prompt, payload):
        if folder.name == 'before':
            request = dict(messages=[dict(role='system', content=prompt),
                                     dict(role='user', content=json.dumps(payload, ensure_ascii=False))])
            rt = build()
            provider = rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048))
            expanded, stats = augment(request, self.history, lambda req: provider.prepare(req)[1])
            save(folder.parent / 'PROPOSER_CONTEXT.json', stats)
            payload = json.loads(expanded['messages'][1]['content'])
            assert prompt == expanded['messages'][0]['content']
        return super().ask(folder, prompt, payload)


def solve_context(folder, row, public, seed, inner, enabled):
    bound, history, packet, cards = bootstrap(row['case'], public, seed)
    save(folder / 'BOOTSTRAP.json', dict(request=bound['request'], packet=packet, policy=POLICY))
    trial = FixedTrial()
    case = (ContextCase if enabled else flow.StateFlowCase)(inner, bound, history, True)
    result = case.solve(folder, trial, packet, cards)
    decision = case.commit()
    return dict(case=row['case'], decision=decision, status=case.status, state_flow=case.receipt(),
                detail=result, policy_hash=trial.active_hash, observations=trial.observations)
