"""Run the frozen proposer and two reads, then consume both verified repair paths."""
import sys
from pathlib import Path

import decision

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / 'who_state_flow_v2_20261117'))
import adapter


class PairReady(Exception):
    """The upstream proposer and directed reads have reached the Reader boundary."""
    def __init__(self, payload):
        self.payload = payload


class DecisiveCase(adapter.flow.StateFlowCase):
    def ask(self, folder, prompt, payload):
        if folder.name == 'judge':
            if prompt != adapter.flow.ASSAY:
                raise ValueError('Unexpected upstream Reader contract')
            raise PairReady(payload)
        return super().ask(folder,prompt,payload)

    def solve(self, folder, trial, packet, cards):
        try:
            return super().solve(folder,trial,packet,cards)
        except PairReady as ready:
            captured = ready.payload
        if len(captured['read_groups']) != 1:
            raise ValueError('The fixed two-read reference must have one deployed read group')
        common = captured['common_sources']
        directed = next(iter(captured['read_groups'].values()))
        self.comparison = captured['candidate_steps']
        pair = decision.anonymous_pair(self.row['case'], **self.comparison)
        self.sources, direct_ids, terminals = decision.source_table(common,directed,self.terminal)
        # Omit the incumbent's prior rationale and the challenger's proposal.
        # Both candidates get the same trace windows, task and expected output.
        public_view = dict(task=captured['task'], reference_task_answer=captured['reference_task_answer'],
            candidate_steps=pair, source_windows=self.sources, directed_reads=sorted(direct_ids),
            terminal_observations=sorted(terminals))
        reader = super().ask(folder / 'judge',decision.READER,public_view)
        graph = decision.verify_reader(reader,pair,public_view['task'],self.sources,direct_ids,terminals)
        verdict = super().ask(folder / 'after',decision.JUDGE,{**public_view, 'verified_evidence':graph})
        result = decision.adjudicate(verdict,graph,pair,self.sources)
        self.group_checks = dict(anonymous_candidates=pair, evidence=graph, adjudication=result)
        self.status = result['status']
        if result['step'] == self.comparison['alternative']:
            handle, quote = result['action']
            self.paths = dict(alternative=dict(chain=[handle],reason=result['reason']),
                              reason=result['reason'], action_quote=quote)
            self.status = 'switch_requested'
        return dict(before=dict(step=self.comparison['alternative']),
                    attempted_reads=2, directed_windows=len(direct_ids), adjudication=result)


def solve(folder,row,public,seed,inner):
    bound, history, packet, cards = adapter.bootstrap(row['case'],public,seed)
    case = DecisiveCase(inner,bound,history,True)
    trial = adapter.FixedTrial()
    details = case.solve(folder,trial,packet,cards)
    result = case.commit()
    return dict(case=row['case'], decision=result, status=case.status, state_flow=case.receipt(), detail=details)
