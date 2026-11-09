"""Keep distinct native partial repairs across attempts within one task."""
import copy

from .additive_repair import AdditiveRepairSession
from .core import digest


class _AlreadyReplayed(Exception):
    def __init__(self, trial):
        self.trial = trial


class ReplayMemoryRepairSession(AdditiveRepairSession):
    def _native_trials(self):
        trials = {}
        for record in self.feedback:
            trial = record.get('trial')
            if not isinstance(trial, dict) or not trial.get('changes'):
                continue
            outcome = trial.get('outcome', {})
            if 'interventions_executed' in outcome and not outcome.get('contract_error'):
                trials[digest(trial['changes'])] = trial
        return trials

    def _partial_repairs(self, trials):
        initial = self.env.execute()['public_diagnostics']
        candidates = []
        for trial in trials.values():
            outcome = trial['outcome']
            diagnostics = outcome.get('public_diagnostics', {})
            changed = {key: value for key, value in diagnostics.items() if value != initial.get(key)}
            actions = outcome['interventions_executed']
            if not changed or not actions or outcome.get('errors'):
                continue
            candidates.append((changed, actions, outcome))
        candidates.sort(key=lambda value: (value[2]['absolute_error'], -len(value[0])))
        result, seen = [], set()
        for changed, actions, outcome in candidates:
            signature = digest(changed)
            if signature in seen:
                continue
            seen.add(signature)
            result.append({'observed_diagnostic_changes': changed, 'executed_actions': actions,
                'last_tool_results': outcome.get('tool_results', [])[-2:],
                'overall_success': outcome['success']})
            if len(result) == 4:
                break
        return result

    def ask(self, stage, prompt, payload, *args, **kwargs):
        trials = self._native_trials()
        if trials and stage in ('repair_operator', 'repair_proposal'):
            payload = dict(payload, observed_partial_repairs=self._partial_repairs(trials),
                previously_replayed_plans=[t['changes'] for t in list(trials.values())[-6:]])
            prompt += ('\nUse the actual state changes and verification responses to preserve useful prerequisites '
                'even when overall success is false. Test a distinct unresolved condition. If two verified '
                'changes address different blockers, consider combining them while preserving dependencies. '
                'Every replay starts from the original state. Avoid an exact previously replayed plan.')
        response = super().ask(stage, prompt, payload, *args, **kwargs)
        if stage == 'repair_proposal' and isinstance(response.get('changes'), list):
            previous = trials.get(digest(response['changes']))
            if previous is not None:
                raise _AlreadyReplayed(previous)
        return response

    def trial(self, program, live=False):
        try:
            return super().trial(program, live)
        except _AlreadyReplayed as exc:
            trial = copy.deepcopy(exc.trial)
            self.attachment_events.append({'stage': 'exact_native_replay_reused',
                'plan_hash': digest(trial['changes']), 'extra_native_replays': 0})
            return trial
