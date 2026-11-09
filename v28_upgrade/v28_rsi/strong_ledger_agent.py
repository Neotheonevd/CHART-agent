"""Protected strong-ledger execution with external accumulated-policy learning.

This preserves the old search and checkpoints. It does not execute the former
source-writing reviser or add extra task agents to its two-call ordinary round.
"""
import copy

from .capability_agent import behavior, clean_learning_input, observed_quality, fork_episode
from .core import digest
from .declarative_agent import DeclarativeEpisode
from .program_agent import bounded_proposal_feedback
from .program_runtime import ImprovementProgram
from .strong_ledger_policy import StrongLedgerPolicy


class StrongLedgerEpisode(DeclarativeEpisode):
    def __init__(self, engine, policy, **kwargs):
        if not isinstance(policy, StrongLedgerPolicy):
            raise TypeError('The strong executor requires a bound strong policy')
        self.task_role = 'repairer' if engine.phase == 'repair' else 'judger'
        task = ImprovementProgram(getattr(policy.compile(), self.task_role))
        engine.frontier_repair = engine.phase == 'repair'
        engine.host_paired_revisions = True
        engine.contrastive_repair = False
        engine.self_process_feedback = False
        engine.seed = engine.u = task
        engine.programs[task.hash] = task.source
        super().__init__(engine, policy, **kwargs)

    def learning_schema(self):
        schema = self.policy.editable_schema()
        targets = ({'reader', 'repairer', 'updater'} if self.engine.phase == 'repair'
                   else {'reader', 'judger', 'relations', 'updater'})
        return {key: value for key, value in schema.items() if key in targets}

    def run_round(self):
        engine = self.engine
        if engine.phase == 'repair' and engine.incumbent['outcome'].get('success'):
            return copy.deepcopy(engine.incumbent)
        program = ImprovementProgram(getattr(self.bundle, self.task_role))
        engine.seed = engine.u = program
        engine.programs[program.hash] = program.source
        context = self.context()
        discovery_start, before = len(engine.records), self.cost()
        previous = engine.incumbent['outcome'].get('absolute_error',
                    engine.incumbent['outcome'].get('proxy_loss', 2))
        entry = {'stage': 'capability_execution', 'role': self.task_role, 'function': 'improve',
            'program_hash': program.hash, 'function_hash': program.function_hash('improve'),
            'bundle_hash': self.bundle.hash, 'context_hash': digest(context),
            'executor': 'strong_ledger_task'}
        engine.records.append(entry)
        try:
            trial, cost, _ = engine.invoke(program, 'improve', context, 'live_improvement')
            # Match the original run order: newly observed receipts are not yet
            # part of the known set used by public_information_gain.
            information = engine.public_information_gain(context, program.hash, discovery_start)
            engine.add_trial(trial, program.hash, 'live')
            engine.commit(trial)
            engine.preserve_tested_results(discovery_start)
            engine.records.append({'stage': 'method_checkpoint', 'program_hash': program.hash,
                'best_error_before': previous,
                'best_error_after': engine.incumbent['outcome'].get('absolute_error',
                                   engine.incumbent['outcome'].get('proxy_loss', 2)),
                'actual_success': bool(engine.incumbent['outcome'].get('success')),
                'model_calls': cost['model_calls'], 'replays': cost['replays'],
                'new_public_observations': information})
            entry['result'] = copy.deepcopy(trial)
            if trial.get('error'):
                entry.update(error_type=(trial['error'].get('type') if isinstance(trial['error'], dict)
                                         else 'TaskExecutionError'), error=str(trial['error'])[:800])
            self.rounds += 1
            return trial
        except Exception as exc:
            entry.update(error_type=type(exc).__name__, error=str(exc)[:800])
            raise
        finally:
            entry['cost'] = {key: self.cost()[key] - before[key] for key in before}
            entry['behavior_hash'] = digest(behavior(engine.records[discovery_start + 1:]))
            engine.preserve_tested_results(discovery_start)

    def run(self, maximum=20):
        if not isinstance(maximum, int) or not 1 <= maximum <= 40:
            raise ValueError('Bounded strong task rounds required')
        error = None
        for _ in range(maximum):
            if (self.engine.phase == 'repair' and self.engine.incumbent['outcome'].get('success')):
                break
            if self.remaining()['model_calls'] < 2:
                break
            if self.engine.phase == 'repair' and self.remaining()['replays'] <= 0:
                break
            result = self.run_round()
            if result.get('error'):
                error = copy.deepcopy(result['error'])
                break
        result = self.report()
        if error:
            result['execution_error'] = error
        return result

    def process_feedback(self, maximum=18, *, include_prior=False):
        if not 1 <= maximum <= 24:
            raise ValueError('Bounded strong process feedback required')
        events = []
        beginning = 0 if include_prior else self.start
        for index, row in enumerate(self.engine.records[beginning:], beginning):
            stage = row.get('stage', '')
            if 'request' in row and row.get('response') is not None:
                # Retain the actual decisions, not thousands of characters of
                # prompt repetition or a fabricated diagnosis of their cause.
                item = {'stage': 'actual_model_proposal', 'mode': stage,
                        'response': copy.deepcopy(row['response']),
                        'request_hash': digest(row['request'])}
            elif stage in {'capability_execution', 'actual_evaluation', 'read_only_tool_observation',
                           'post_intervention_observation', 'method_checkpoint', 'public_action_frontier',
                           'capability_candidate_rejected', 'capability_candidate_deferred'}:
                item = {key: copy.deepcopy(value) for key, value in row.items()
                        if key not in {'context', 'request', 'task_id', 'case_id', 'task_key'}}
            else:
                continue
            retained, truncated = bounded_proposal_feedback(item)
            events.append({'record_index': index, 'record_hash': digest(row),
                           'observed_event': retained, 'truncated': truncated})
        return clean_learning_input({'events': events[-maximum:],
            'observed_quality': observed_quality(self.engine),
            'scope': 'Actual strong-task decisions, queries, ordered replay receipts and checkpoints. '
            'Claims and proposed explanations remain fallible. Loss is lower-is-better; no attribution '
            'gold or hidden fault identity is supplied. Existing valid lessons must be retained; '
            'contrary evidence supports a condition-limited correction, not wholesale replacement.'})


def fork_strong(source, policy, provider, *, limits, env=None):
    temporary = fork_episode(source, policy.compile(), provider, limits=limits, env=env)
    return StrongLedgerEpisode(temporary.engine, policy, task_key=source.task_key,
        split=source.split, namespace=source.namespace, within=source.within, recursive=source.recursive)
