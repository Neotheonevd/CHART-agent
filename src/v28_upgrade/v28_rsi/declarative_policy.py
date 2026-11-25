"""Versioned prompt/policy data over an immutable capability executor.

Model outputs are data. Only this host-owned compiler constructs programs, by
changing prompt constants and bounded reader limits in known templates. This
removes arbitrary learned Python; it does not guarantee a useful learned method.
"""
import ast
import copy
import json
from dataclasses import dataclass

from .capability_agent import CapabilityBundle, clean_learning_input
from .capability_seeds import ROLES, seed_methods
from .core import canonical, digest
from .program_runtime import ImprovementProgram


RECIPES = {
    'none': '',
    'evidence_contrast': (
        'Name two competing explanations and seek an available observation whose '
        'possible results distinguish them. Record what each explanation predicts; '
        'separate an unperformed test from observed evidence.'),
    'baseline_contrast': (
        'Use an actually observed ordered baseline plan when available. Compare it '
        'with a minimally changed plan and describe the measured difference. Every '
        'replay starts at the original snapshot; preserve the baseline action order. '
        'A wholly failed plan does not show every component was ineffective.'),
    'dependency_composition': (
        'Use observed dependency evidence to decide which actions must be composed '
        'and in what order. Keep supported partial effects in their original context. '
        'Do not replace unknown interactions with assumed additive effects.'),
}
SEARCH_MODES = {
    'open': '',
    'single_contrast': (
        'Prefer one discriminating change relative to a known ordered baseline. '
        'Use actual outcomes to compare the alternatives; do not invent a baseline.'),
    'compose_supported': (
        'Prefer a compatible composition of evidence-supported partial repairs, '
        'preserving prerequisites and action order. Unknown interactions require '
        'an experiment; whole-plan failure alone is insufficient to discard a part.'),
}
FOCI = {
    'process_defect': (
        'Find a concrete discrepancy between the method decision and actual process '
        'evidence. Task failure alone is not evidence of a defective method.'),
    'evidence_discrimination': (
        'Prioritize missed counterevidence or an unasked observation that could '
        'distinguish competing explanations. State their differing predictions.'),
    'repair_effect': (
        'Prioritize faulty reasoning about measured intervention effects, lost '
        'partial progress, order, prerequisites, and insufficient repair composition. '
        'Do not infer an ineffective action only from overall failure.'),
}
COMMON_FIELDS = {'guidance', 'recipe'}
ROLE_FIELDS = {
    'reader': COMMON_FIELDS | {'read_limit', 'query_limit'},
    'relations': COMMON_FIELDS,
    'judger': COMMON_FIELDS,
    'repairer': COMMON_FIELDS | {'search_mode'},
}
UPDATER_FIELDS = {'guidance', 'focus'}
SUMMARY_FIELDS = {'failure_pattern', 'method_change', 'applicability', 'limitations'}


def _text(value, maximum, label, *, nonempty=False):
    if not isinstance(value, str) or len(value) > maximum or (nonempty and not value.strip()):
        raise ValueError('Invalid bounded text: ' + label)


def _validate_role(role, value):
    if not isinstance(value, dict) or set(value) != ROLE_FIELDS[role]:
        raise ValueError('Unknown or missing policy fields for ' + role)
    _text(value['guidance'], 2500, role + '.guidance')
    if value['recipe'] not in RECIPES:
        raise ValueError('Unknown registered tool recipe')
    if role == 'reader':
        for field, maximum in (('read_limit', 3), ('query_limit', 2)):
            if type(value[field]) is not int or not 0 <= value[field] <= maximum:
                raise ValueError('Invalid reader limit: ' + field)
    if role == 'repairer' and value['search_mode'] not in SEARCH_MODES:
        raise ValueError('Unknown repair search mode')


def _validate(data):
    if not isinstance(data, dict) or set(data) != {'version', 'roles', 'updater'}:
        raise ValueError('Declare exactly version, roles and updater')
    if type(data['version']) is not int or data['version'] != 1:
        raise ValueError('Unsupported declarative policy version')
    if not isinstance(data['roles'], dict) or set(data['roles']) != set(ROLES):
        raise ValueError('Declare all registered capability roles')
    for role in ROLES:
        _validate_role(role, data['roles'][role])
    updater = data['updater']
    if not isinstance(updater, dict) or set(updater) != UPDATER_FIELDS:
        raise ValueError('Unknown or missing updater fields')
    _text(updater['guidance'], 3000, 'updater.guidance')
    if updater['focus'] not in FOCI:
        raise ValueError('Unknown updater focus')
    clean_learning_input(data)


def editable_schema():
    """Fixed public configuration contract, independent of learned instructions."""
    recipes = {'enum': list(RECIPES), 'meaning': dict(RECIPES),
               'scope': 'Registered reasoning guidance, not new tools or precomputed repair actions'}
    return {
        'reader': {'guidance': 'string <=2500 chars', 'recipe': copy.deepcopy(recipes),
                   'read_limit': [0, 1, 2, 3], 'query_limit': [0, 1, 2]},
        'relations': {'guidance': 'string <=2500 chars', 'recipe': copy.deepcopy(recipes)},
        'judger': {'guidance': 'string <=2500 chars', 'recipe': copy.deepcopy(recipes)},
        'repairer': {'guidance': 'string <=2500 chars', 'recipe': copy.deepcopy(recipes),
                     'search_mode': {'enum': list(SEARCH_MODES), 'meaning': dict(SEARCH_MODES)}},
        'updater': {'guidance': 'string <=3000 chars',
                    'focus': {'enum': list(FOCI), 'meaning': dict(FOCI)}},
    }


class _RoleCompiler(ast.NodeTransformer):
    def __init__(self, role, policy):
        self.role, self.policy = role, policy

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'api' and node.func.attr == 'ask'):
            contract = node.args[0].value
            if self.role == 'reader':
                contract = contract.replace('Select up to two', 'Select up to ' + str(self.policy['query_limit']))
                contract += ' Fixed runtime limits: at most %s source IDs and %s diagnostic queries.' % (
                    self.policy['read_limit'], self.policy['query_limit'])
            guidance = [self.policy['guidance'], RECIPES[self.policy['recipe']]]
            if self.role == 'repairer':
                guidance.append(SEARCH_MODES[self.policy['search_mode']])
            guidance = '\n'.join(x for x in guidance if x)
            # The fixed schema/evidence contract always follows learned text.
            prompt = (("Learned method guidance:\n" + guidance + '\n\n') if guidance else '')
            prompt += 'Fixed execution and output contract:\n' + contract
            node.args[0] = ast.copy_location(ast.Constant(prompt), node.args[0])
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if self.role != 'reader' or not isinstance(node.slice, ast.Slice):
            return node
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == 'selection'
                and call.func.attr == 'get' and call.args and isinstance(call.args[0], ast.Constant)):
            field = {'read_ids': 'read_limit', 'queries': 'query_limit'}.get(call.args[0].value)
            if field:
                node.slice.upper = ast.Constant(self.policy[field])
        return node


def _modifier_source(updater):
    shared = '\n'.join(x for x in (updater['guidance'], FOCI[updater['focus']]) if x)
    instructions = (
        '\nFixed update contract: Return one JSON object '
        '{target:string,updates:object,defect:string,evidence_refs:[string],expected_effect:string,'
        'experience:{failure_pattern:string,method_change:string,applicability:string,limitations:string}}. '
        'The target and updates must follow editable_schema. For no supported change return '
        '{updates:{},reason:string}. Change only supplied fields of one target. '
        'In evidence_refs cite record_hash values of actual events supplied in '
        'observed_process.events; name the '
        'observed method defect and a falsifiable next-behavior effect. '
        'An ordinary failed task, cheaper failure, textual change or legal decline is not '
        'itself a method defect. Evidence and previous diagnoses are fallible. '
        'Never return Python, source, code, edits, a task answer, a fixed repair plan or '
        'case/entity constants. Acquire task-specific information at execution time. '
        'Tools, evidence, output schemas, evaluator, runtime and resource enforcement are fixed. '
        'Keep experience abstract and reusable; include applicability and limitations, not cached answers. '
        'A candidate is only a hypothesis until actual matched-budget evaluation.')
    prompts = {
        'improve': 'Improve one task capability from its actual process evidence.\n' + shared +
                   instructions + ' target must be reader, relations, judger or repairer.',
        'revise': 'Improve this updater policy using actual method-update attempts.\n' + shared +
                  instructions + ' target must be updater. The successor must actually generate a '
                  'later task-method update; changing updater wording alone does not demonstrate RSI.',
    }
    functions = []
    for name in ('improve', 'revise'):
        # Host-owned function template; no model-supplied syntax is parsed here.
        source = ('def ' + name + '(ctx, api):\n'
                  '    return api.ask(' + repr(prompts[name]) + ', '
                  '{"policy":ctx["policy"],"observed_process":ctx["observed_process"],'
                  '"prior_method_experience":ctx.get("prior_method_experience",[]),'
                  '"method_contract":ctx.get("method_contract",""),'
                  '"editable_schema":ctx["editable_schema"],"budget":api.budget()})\n')
        functions.append(source)
    return ImprovementProgram('\n'.join(functions)).source


@dataclass(frozen=True, init=False)
class DeclarativePolicy:
    """Canonical immutable JSON; every export is an independent mutable copy."""
    _json: str

    def __init__(self, data):
        data = copy.deepcopy(data)
        _validate(data)
        object.__setattr__(self, '_json', canonical(data))

    @classmethod
    def seed(cls):
        roles = {r: {'guidance': '', 'recipe': 'none'} for r in ROLES}
        roles['reader'].update(read_limit=3, query_limit=2)
        roles['repairer']['search_mode'] = 'open'
        return cls({'version': 1, 'roles': roles,
                    'updater': {'guidance': '', 'focus': 'process_defect'}})

    @classmethod
    def from_dict(cls, data):
        return cls(data)

    def export(self):
        return json.loads(self._json)

    @property
    def policy_hash(self):
        return digest(self.export())

    def compile(self):
        data = self.export()
        sources = {}
        for role, source in seed_methods().items():
            tree = _RoleCompiler(role, data['roles'][role]).visit(ast.parse(source))
            sources[role] = ImprovementProgram(ast.unparse(ast.fix_missing_locations(tree))).source
        return CapabilityBundle(**sources, modifier=_modifier_source(data['updater']))

    def apply(self, raw, *, meta=False):
        """Validate a data-only update. None means an explicit or unchanged decline.

        Citation membership and empirical value belong to the episode/evaluator;
        this method validates representation and immutable edit boundaries only.
        """
        allowed = {'target', 'updates', 'defect', 'evidence_refs', 'expected_effect', 'experience', 'reason'}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError('Unknown update output field; only declarative data is accepted')
        clean_learning_input(raw)
        updates = raw.get('updates')
        if not isinstance(updates, dict):
            raise ValueError('updates must be a JSON object')
        if not updates:
            if 'reason' in raw:
                _text(raw['reason'], 1000, 'reason')
            return None
        target = raw.get('target')
        if target not in ({'updater'} if meta else set(ROLES)):
            raise ValueError('Wrong editable target for this update function')
        permitted = UPDATER_FIELDS if meta else ROLE_FIELDS[target]
        if set(updates) - permitted:
            raise ValueError('Unknown editable policy field')
        for field in ('defect', 'expected_effect'):
            _text(raw.get(field), 2000, field, nonempty=True)
        refs = raw.get('evidence_refs')
        if not isinstance(refs, list) or not 1 <= len(refs) <= 12:
            raise ValueError('A supported update requires bounded evidence references')
        for ref in refs:
            _text(ref, 256, 'evidence_refs', nonempty=True)
        summary = raw.get('experience')
        if not isinstance(summary, dict) or set(summary) != SUMMARY_FIELDS:
            raise ValueError('Bounded abstract experience summary required')
        for key, value in summary.items():
            _text(value, 800, key)
        data = self.export()
        selected = data['updater'] if meta else data['roles'][target]
        selected.update(copy.deepcopy(updates))
        child = type(self)(data)
        return None if child.policy_hash == self.policy_hash else child
