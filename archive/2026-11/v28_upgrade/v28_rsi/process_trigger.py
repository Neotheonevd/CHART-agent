"""Facts that can justify investigating a currently executed procedure.

No task score or attribution correctness is inferred here. The caller decides
which returned event indices have already been investigated; this helper does
not silently mark historical errors resolved or reclassify them as causes.
"""
import copy
import re


SCOPE = ('Observed facts that trigger investigation, not a causal conclusion. '
         'Task failure, unchanged score, an unknown responsibility, and a null patch '
         'do not themselves establish a process defect.')

_CONTRACT_ERROR_NAMES = {
    'ProgramError', 'ValueError', 'TypeError', 'KeyError', 'IndexError',
    'AttributeError', 'NameError', 'UnboundLocalError', 'SyntaxError',
    'IndentationError', 'AssertionError', 'ZeroDivisionError',
    'SchemaError', 'ValidationError', 'ContractError', 'CitationError',
    'QuoteError', 'JSONDecodeError',
}
_EXCLUDED_TYPE_PARTS = (
    'resourcelimit', 'budget', 'quota', 'timeout', 'timedout', 'network',
    'transport', 'connection', 'http', 'apierror', 'ratelimit', 'ssl',
    'remoteprotocol', 'retryerror', 'cancelled', 'canceled',
)
_EXCLUDED_MESSAGE = re.compile(
    r'\b(?:HTTP(?:S)?(?:Error)?|timeout|timed\s+out|network|transport|'
    r'connection|rate\s+limit|SSL)\b|'
    r'\b(?:budget\s+(?:exhausted|exceeded|reached)|normal\s+budget\s+stop|'
    r'resource\s+limit|token\s+(?:budget|ceiling)|model[- ]call\s+ceiling|'
    r'replay\s+ceiling|query\s+ceiling|instruction\s+budget)\b|'
    r'\b(?:prior|previous)\s+unknown\b|'
    r'\bunknown\s+(?:request|response|network|transport)\b',
    re.IGNORECASE,
)


def _error(record):
    raw = record.get('error')
    kind = record.get('error_type')
    if isinstance(raw, dict):
        kind = kind or raw.get('type')
        message = raw.get('message', '')
    else:
        message = raw if isinstance(raw, str) else ''
    if not isinstance(kind, str) or not kind:
        return None
    name = kind.rsplit('.', 1)[-1]
    message = message if isinstance(message, str) else ''
    if (any(part in name.casefold() for part in _EXCLUDED_TYPE_PARTS)
            or _EXCLUDED_MESSAGE.search(message)
            or re.search(r'\b(?:UNKNOWN|IN_FLIGHT)\b', message)):
        return None
    if name not in _CONTRACT_ERROR_NAMES:
        return None
    return name, message


def _improve_hash(record):
    # A whole-program hash is deliberately not an acceptable substitute.
    return record.get('improve_function_hash', record.get('function_hash'))


def _evidence(record, fields):
    return {key: copy.deepcopy(record[key]) for key in fields if key in record}


def eligible_process_defects(records, active_improve_hash, active_revise_hash=None):
    """Return indexed current-code error facts or two paid zero-observation turns.

    Checkpoints must explicitly identify a live invocation, the actual improve
    function hash, all four counters, and a false budget-exhausted flag. Missing
    or malformed data never defaults to zero. Different candidate functions and
    transport/normal resource stops cannot trigger a code investigation.
    """
    if not isinstance(records, (list, tuple)) or not isinstance(active_improve_hash, str) or not active_improve_hash:
        return []
    result = []
    error_fields = ('stage', 'mode', 'function', 'function_hash', 'improve_function_hash',
                    'program_hash', 'meta_executor_hash', 'context_hash', 'failure_boundary',
                    'candidate_hash', 'rejected_source_hash', 'response_hash', 'error_type',
                    'error', 'proposal', 'failed_patch')
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        stage = record.get('stage')
        if stage in {'program_execution', 'program_contract_failure', 'program_output_contract_failure'}:
            function = record.get('function')
            expected = (active_improve_hash if function == 'improve' else
                        active_revise_hash if function == 'revise' else None)
            matched = bool(expected and record.get('function_hash') == expected)
            kind = {'program_execution': 'actual_current_execution_error',
                    'program_contract_failure': 'actual_current_generated_program_contract_error',
                    'program_output_contract_failure': 'actual_current_output_contract_error'}[stage]
        elif stage == 'proposal_validation_failure':
            function = 'improve'
            matched = _improve_hash(record) == active_improve_hash
            kind = 'actual_current_proposal_validation_error'
        else:
            continue
        if matched and _error(record) is not None:
            result.append({'kind': kind, 'record_indices': [index],
                           'function': function,
                           'function_hash': active_improve_hash if stage == 'proposal_validation_failure' else expected,
                           'evidence': [_evidence(record, error_fields)], 'scope': SCOPE})

    live = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get('stage') != 'method_checkpoint':
            continue
        if _improve_hash(record) != active_improve_hash:
            continue
        if record.get('mode') != 'live_improvement' and record.get('is_live') is not True:
            continue
        live.append((index, record))
    pair = live[-2:]
    counters = ('fresh_task_evaluations', 'new_diagnostic_queries', 'new_public_observations')
    if len(pair) == 2 and all(
            type(record.get('model_calls')) is int and record['model_calls'] > 0
            and all(type(record.get(key)) is int and record[key] == 0 for key in counters)
            and record.get('budget_exhausted') is False
            for _, record in pair):
        fields = ('stage', 'mode', 'is_live', 'function_hash', 'improve_function_hash',
                  'program_hash', 'model_calls', *counters, 'budget_exhausted',
                  'best_error_before', 'best_error_after', 'actual_success', 'replays')
        result.append({'kind': 'paid_zero_observation_pair',
                       'record_indices': [index for index, _ in pair],
                       'function': 'improve', 'function_hash': active_improve_hash,
                       'evidence': [_evidence(record, fields) for _, record in pair],
                       'scope': SCOPE})
    return result
