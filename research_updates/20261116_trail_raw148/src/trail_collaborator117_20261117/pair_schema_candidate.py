"""Candidate: expose the already-required relation_id in the full-arm schema.

Only the full preserved-local comparison prompt changes. Existing relations,
endpoint guards, edits, source access, call/token caps and Reader stay intact.
Offline validation is not evidence that a real model will use the field.
"""
from runtime import *

OLD_SCHEMA='{"candidate_span":"id",'
NEW_SCHEMA='{"candidate_span":"id","relation_id":null,'
CLARIFICATION=('\nSet relation_id to the exact id of an entry in error_relations when testing that relation; '
    'request exactly one query at each of its two endpoints. Use null for an independent local comparison. '
    'Do not invent relation identifiers.')


def build_fixed(**kwargs):
    rt=build(**kwargs);ns=rt.case_run.__globals__
    assert ns['COMPARE'].count(OLD_SCHEMA)==1
    path=V28/'run_trail_role_full.py';tree=ast.parse(path.read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='case_run')
    hits=[]
    for node in ast.walk(fn):
        if not isinstance(node,ast.If):continue
        for statement in node.body:
            if (isinstance(statement,ast.AugAssign) and isinstance(statement.target,ast.Name) and statement.target.id=='compare_prompt'
                    and any(isinstance(child,ast.Name) and child.id=='PAIR_COMPARE' for child in ast.walk(statement))):hits.append(node)
    assert len(hits)==1 and ast.unparse(hits[0].test)=="additions_only and arm == 'full'"
    appended=ast.parse('compare_prompt = compare_prompt.replace(OWNER_SCHEMA_OLD, OWNER_SCHEMA_NEW)\ncompare_prompt += OWNER_SCHEMA_CLARIFICATION').body
    hits[0].body.extend(appended);ns.update(OWNER_SCHEMA_OLD=OLD_SCHEMA,OWNER_SCHEMA_NEW=NEW_SCHEMA,OWNER_SCHEMA_CLARIFICATION=CLARIFICATION)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path)+'#explicit-relation-id-candidate','exec'),ns)
    return SimpleNamespace(**ns)
