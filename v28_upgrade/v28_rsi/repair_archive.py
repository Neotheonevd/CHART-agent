"""Executable capability descendants, neutral exploration and factual feedback.

The archive never relaxes the protected evaluator or install() admission. Its
members are isolated exploratory methods, not promoted best methods. Only the
actual native outcome can establish a task gain. No task answers are stored.
"""
import copy
from dataclasses import dataclass, field

from .core import digest
from .three_capabilities import ThreeCapabilityPolicy
from .capability_agent import CapabilityBundle
from .program_runtime import ImprovementProgram


def execution_parameters(policy):
    return {role: {k: v for k, v in config.items() if k != 'rules'}
            for role, config in policy.export()['capabilities'].items()}


class RepairArchivePolicy(ThreeCapabilityPolicy):
    """Same bounded task compiler, executable deltas instead of advice-only edits."""
    def apply(self, raw, **kwargs):
        child = super().apply(raw, **kwargs)
        if child is not None and execution_parameters(child) == execution_parameters(self):
            raise ValueError('A capability descendant must change an execution parameter; rules alone do not enable a new operation')
        return child

    def compile(self):
        sources = super().compile().sources()
        prompt = (
            'Improve the CURRENT repair agent, using actual process witnesses and residual failure. '
            'Return {target,updates,defect,evidence_refs,expected_effect}, or {updates:{},reason:string}. '
            'Target reader, judger or repairer, follow editable_schema. Change at least one ACTUAL '
            'execution parameter relative to current policy; append_rules is optional and cumulative. '
            'Never return source code, a solved action plan, entity IDs, tool argument values or hidden labels. '
            'Each evidence_ref must cite supplied observed_process.events.record_hash. '
            'Use the capability_execution_contract: writing re-query-after-repair in a rule does not '
            'enable it while query_scope remains initial; writing try more candidates does not change '
            'candidate_limit. Choose the smallest executable change justified by an observed defect. '
            'Distinguish confirmed public state changes from unmet goal and unknown individual causal credit. '
            'When a known repair changes initial blockers but goal stays false, identify the remaining '
            'uncertainty and an observation able to discriminate it, rather than reasserting already '
            'satisfied preconditions. Check where prior queries actually ran. Do not infer all actions '
            'were ineffective from whole-plan failure. The task tools, original snapshot, evaluator '
            'and TOTAL resource ceilings are immutable. A neutral executable descendant may be explored '
            'again, but only final native task outcomes and held-out comparison establish gains. '
            'No fabricated evidence, no benchmark labels, no task-specific constants in reusable methods.')
        source = ('def improve(ctx, api):\n    return api.ask(' + repr(prompt) + ', ctx)\n'
                  '\ndef revise(ctx, api):\n    return {"updates":{},"reason":"Fixed updater in this assay"}\n')
        sources['modifier'] = ImprovementProgram(source).source
        return CapabilityBundle(**sources)


def residual_feedback(initial_diagnostics, records):
    """Lossless plan-level deltas; no invented per-action causal attribution."""
    trials, queries, seen = [], [], set()
    for row in records:
        if row.get('stage') == 'actual_evaluation':
            receipt = row['receipt']
            if receipt.get('proposal_id') in seen: continue
            seen.add(receipt.get('proposal_id'))
            outcome = receipt.get('outcome', {})
            diagnostics = outcome.get('public_diagnostics', {})
            trials.append({'proposal_id': receipt.get('proposal_id'),
                'ordered_plan': copy.deepcopy((receipt.get('proposal') or {}).get('changes')),
                'public_state_changes': {k: {'initial': initial_diagnostics.get(k), 'after_plan': v}
                    for k, v in diagnostics.items() if v != initial_diagnostics.get(k)},
                'goal': {k: outcome.get(k) for k in ('success', 'absolute_error')},
                'actual_tool_results': copy.deepcopy(outcome.get('tool_results', [])),
                'execution_errors': copy.deepcopy(outcome.get('errors', [])),
                'contract_error': outcome.get('contract_error')})
        elif row.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'}:
            queries.append({'query': copy.deepcopy(row['query']),
                'scope': 'after_recorded_trial' if row['stage'] == 'post_intervention_observation' else 'initial',
                'proposal_id': row.get('proposal_id'), 'observation': copy.deepcopy(row['observation'])})
    return {'trials': trials, 'queries': queries,
        'interpretation': 'These are measured plan-level state differences, not individual-action causal effects or success credit. Unmet goal remains failure.'}


@dataclass
class RepairArchive:
    nodes: list = field(default_factory=list)

    def add(self, policy, report, *, parent_hash=None, origin='learned', split='train'):
        if split != 'train': raise ValueError('Held-out outcomes cannot change the archive')
        executions = [r for r in report['records'] if r.get('stage') == 'capability_execution']
        errors = [r for r in executions if r.get('error') or r.get('result', {}).get('error')]
        evaluations = [r for r in report['records'] if r.get('stage') == 'actual_evaluation']
        clean = [r for r in evaluations if not r['receipt'].get('error')
                 and not r['receipt'].get('outcome', {}).get('contract_error')
                 and r['receipt'].get('outcome', {}).get('errors', []) == []]
        observations = [r for r in report['records'] if r.get('stage') in
                        {'read_only_tool_observation', 'post_intervention_observation'}
                        and not r.get('observation', {}).get('query_error')]
        ready = bool(executions and (clean or observations) and not errors and report.get('availability') == 'complete')
        node = {'policy': policy.export(), 'policy_hash': policy.policy_hash,
            'parent_hash': parent_hash, 'origin': origin, 'viable_exploration': ready,
            'quality': copy.deepcopy(report['quality']), 'behavior_hash': report['behavior_hash'],
            'executed_roles': sorted({r['role'] for r in executions}),
            'report_hash': digest(report), 'promoted_best': False}
        # A legal neutral child is retained as a stepping stone, never relabelled
        # as a utility improvement. Duplicate behavior does not earn novelty.
        node['novel_behavior'] = not any(n['behavior_hash'] == node['behavior_hash'] for n in self.nodes)
        self.nodes.append(node)
        return node

    def transfer(self, fallback):
        viable = [n for n in self.nodes if n['viable_exploration'] and n['novel_behavior']]
        successes = [n for n in viable if n['quality'].get('success')]
        if successes:
            return RepairArchivePolicy.from_dict(successes[-1]['policy']), 'observed_training_success_not_generalization_proof'
        if viable:
            return RepairArchivePolicy.from_dict(viable[-1]['policy']), 'unverified_exploratory_transfer'
        return fallback, 'initial_fallback'


def absorb_exploration(root, branch):
    """Debit an isolated suffix and retain only genuinely observed executions.

    Does not call install(), replace the official root method, or assert gain.
    """
    report = branch.report()
    if branch.start_state_hash != root.checkpoint_hash():
        raise ValueError('Exploration did not start from the exact root state')
    remaining = root.remaining()
    if any(remaining[k] is None or report['cost'][k] > remaining[k] for k in report['cost']):
        raise ValueError('Exploration exceeds root total budget')
    engine = root.engine
    engine.calls += report['cost']['model_calls']
    engine.logical_tokens += report['cost']['tokens']
    engine.replays += report['cost']['replays']
    engine.diagnostic_queries += report['cost']['queries']
    if hasattr(engine.provider, 'unknown_reserved_tokens'):
        engine.provider.unknown_reserved_tokens += getattr(branch.engine.provider, 'unknown_reserved_tokens', 0)
    engine.programs.update(branch.engine.programs)
    for key, state in branch.engine.receipt_states.items():
        state.verify_invariants()
        engine.receipt_states[key] = state.clone()
    start = len(engine.records)
    engine.records.extend(copy.deepcopy(report['records']))
    engine.preserve_tested_results(start)
    engine.records.append({'stage': 'isolated_capability_exploration_charged',
        'candidate_bundle': branch.bundle.hash, 'cost': report['cost'], 'utility_admission': False})
    return report
