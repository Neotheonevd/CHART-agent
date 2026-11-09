"""Literal prompt overlays on the frozen strong ledger task executor.

This restores existing host-engineered search, not a learned RSI gain. The old
source-writing reviser is discarded. A separate declarative updater owns learning.
Runners must retain actual method checkpoints and the frontier API/flags: this
compiler does not manufacture checkpoints, execute tools, or grant resources.
"""
import ast
import copy
import hashlib
from pathlib import Path
from types import MappingProxyType

from .ledger_program_seed import ledger_program
from .program_runtime import ImprovementProgram


# Leave room for a retained lesson and its condition-specific correction. The
# unchanged VM still enforces the combined24000-source/16000-literal ceilings;
# a full history that cannot fit is deferred, never truncated.
MAX_GUIDANCE_CHARS = 6000
ROLES = frozenset({'reader', 'relations', 'judger', 'repairer'})
TEMPLATE_ID = 'role_sealed_repair_24.ledger_task.improve'
TEMPLATE_IMPROVE_HASH = 'cd43c18ddcb1d79e5462b39aee3c473e152e84fae88b995139365dce4f726cb7'
DEPENDENCY_SHA256 = MappingProxyType({
    'ledger_program_seed.py': '48bf74e40734b09054d2f189c8aede57484dd87efbce09bc9567b9ab92563b42',
    'frontier_program_seed.py': 'f3ea4fce11f5589a08be1d346f1d7e8121b485874ebae07dba0d27ab151419a8',
    'gated_program_seed.py': '8d5fbbb627de77d9d652a51e19b817799ca5152d9636afc7461e18827b204287',
    'role_program_seed.py': '85bb5b369978bb6de5eb304f7756133968118b41bb759bafba58f1610d888d1e',
    'delta_program_seed.py': '7b6a1bdc36108c980c843d2d8048bc1fd902e22ef7e3b661cb7d5a74585f8fa2',
    'program_runtime.py': '3ac6287889b435b48fc46c09239223db5bbae053c77e1844f73ad103eccfabfa',
    'repair_frontier.py': 'e09449db2f90fa2a143f6c3e99ec30f9dbe62b7ecafb23d31563d2d22ecc3e45',
})
NOOP_REVISE = '''def revise(ctx, api):
    return {"source": None, "deferred": True, "reason": "Task executor revision is fixed; use the external declarative updater."}
'''
_PROMPT_ROLES = {
    'Act as the Reader for original CoREx v28.': ('reader',),
    'Act as the repair Reader.': ('reader',),
    'Act as the Judger for original CoREx v28.': ('judger', 'relations'),
    'Act as the Repairer.': ('repairer',),
}


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_template():
    root = Path(__file__).resolve().parent
    for name, expected in DEPENDENCY_SHA256.items():
        if _file_hash(root / name) != expected:
            raise ValueError('Frozen ledger task dependency differs: ' + name)
    template = ledger_program(frontier_enabled=True)
    if template.function_hash('improve') != TEMPLATE_IMPROVE_HASH:
        raise ValueError('Ledger task improve differs from the frozen role24 template')
    return template


def ledger_template_manifest():
    """Return the verified host-only template identity for later run manifests."""
    template = _verified_template()
    return {'template_id': TEMPLATE_ID, 'improve_function_hash': template.function_hash('improve'),
            'dependencies': dict(DEPENDENCY_SHA256), 'guidance_character_limit': MAX_GUIDANCE_CHARS,
            'scope': 'Fixed task search template, not source-writing revision or learned utility'}


def _ask(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == 'api'
            and node.func.attr == 'ask')


def _promptless_function(function):
    function = copy.deepcopy(function)
    for node in ast.walk(function):
        if _ask(node):
            node.args[0] = ast.Constant('fixed-prompt-slot')
    return ast.dump(function, include_attributes=False)


def ledger_prompt_overlay(guidance_by_role):
    """Append accumulated guidance before each *complete* original system prompt.

    Every value is a bounded string literal. The host parses only its fixed task
    template; guidance is never parsed as source. Missing/empty roles are no-ops.
    Only api.ask's first string argument can change. VM source/literal ceilings
    remain enforced after rendering, including escaping and combined role text.
    """
    if not isinstance(guidance_by_role, dict) or set(guidance_by_role) - ROLES:
        raise ValueError('Only reader, relations, judger and repairer guidance is editable')
    for value in guidance_by_role.values():
        if not isinstance(value, str) or len(value) > MAX_GUIDANCE_CHARS:
            raise ValueError('Guidance must be a string of at most %s characters' % MAX_GUIDANCE_CHARS)
    guidance = dict(guidance_by_role)
    template = _verified_template()
    improve = copy.deepcopy(template.functions['improve'])
    slots = []
    for node in ast.walk(improve):
        if not _ask(node):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
            raise ValueError('Fixed ledger prompt slot is no longer a string constant')
        original = node.args[0].value
        matches = [prefix for prefix in _PROMPT_ROLES if original.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError('Unknown fixed ledger prompt slot')
        prefix = matches[0]
        slots.append(prefix)
        segments = ['Accumulated %s guidance:\n%s' % (role, guidance[role])
                    for role in _PROMPT_ROLES[prefix] if guidance.get(role)]
        if segments:
            text = '\n\n'.join(segments) + '\n\nOriginal fixed task prompt (preserved verbatim):\n' + original
            node.args[0] = ast.copy_location(ast.Constant(text), node.args[0])
    if set(slots) != set(_PROMPT_ROLES) or len(slots) != len(_PROMPT_ROLES):
        raise ValueError('The frozen ledger task must retain its four static phase-specific prompt slots')
    if _promptless_function(improve) != _promptless_function(template.functions['improve']):
        raise ValueError('A prompt overlay altered fixed task execution')
    revise = ast.parse(NOOP_REVISE).body[0]
    tree = ast.fix_missing_locations(ast.Module(body=[improve, revise], type_ignores=[]))
    result = ImprovementProgram(ast.unparse(tree), parent=template.hash)
    if not any(guidance.values()) and result.function_hash('improve') != TEMPLATE_IMPROVE_HASH:
        raise ValueError('An empty overlay changed the fixed task function')
    return result


def ledger_overlay_for_policy(policy):
    """Consume the complete accumulated history, never just its newest delta.

    This compiles a task template only. The runner must still preserve the old
    execution/checkpoint/frontier behavior and separately run the updater.
    """
    from .accumulating_policy import AccumulatingPolicy, PolicyDeferError
    from .program_runtime import ProgramError
    if not isinstance(policy, AccumulatingPolicy):
        raise TypeError('An accumulated policy declaration is required')
    guidance = {role: policy.effective_guidance(role) for role in ROLES}
    if any(len(text) > MAX_GUIDANCE_CHARS for text in guidance.values()):
        raise PolicyDeferError('defer: complete retained lessons exceed the strong task overlay capacity; '
                               'the policy history has not been truncated')
    try:
        return ledger_prompt_overlay(guidance)
    except ProgramError as exc:
        raise PolicyDeferError('defer: complete retained lessons cannot fit the unchanged strong task executor: '
                               + str(exc)) from None
