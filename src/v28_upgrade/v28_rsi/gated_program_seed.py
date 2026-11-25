"""The editable reviser owns when to spend computation on self-modification.

The task procedure is identical to the stronger fixed control. Deferral is a
zero-model-call decision, not an additional reflection request.
"""
from .program_runtime import ImprovementProgram
from .role_program_seed import ROLE_SOURCE
from .delta_program_seed import DELTA_REVISE


GATE = '''    summary = ctx.get("process_summary",{})
    if ctx["phase"] == "diagnosis":
        faults = [t for t in ctx.get("trajectory",[]) if t.get("process_failure_established") or t.get("stage") in ["program_contract_failure","program_execution_failure"]]
        if not faults:
            return {"source":None,"deferred":True,"reason":"No observed procedural defect; unchanged attribution is not evidence of failure."}
    else:
        attempts = summary.get("method_checkpoints",[])
        if len(attempts) < 3:
            return {"source":None,"deferred":True,"reason":"Continue the current method before paying to rewrite it."}
        for attempt in attempts[-2:]:
            if attempt.get("best_error_after",0) < attempt.get("best_error_before",0):
                return {"source":None,"deferred":True,"reason":"The current procedure is making actual task progress."}
'''


def gated_program():
    revision=DELTA_REVISE.replace('    own = dict(ctx)',GATE+'    own = dict(ctx)',1)
    return ImprovementProgram(ROLE_SOURCE.split('\ndef revise(ctx, api):')[0]+revision)


def scoped_program():
    source=gated_program().source.replace('ctx["edit_contract"]','ctx["scoped_edit_contract"]')
    source=source.replace('Edit the responsible Reader/Judger/Repairer policy AND future revise behavior.',
        'Repair the responsible Reader/Judger/Repairer OR meta procedure; change both only if evidence warrants a joint repair. If allowed_scope is task_only, retain the entire future revision procedure and propose a task-method edit or decline.')
    source=source.replace('"remaining_budget":api.budget()',
        '"remaining_budget":api.budget(),"allowed_scope":ctx.get("allowed_edit_scope","task_or_meta")')
    source=source.replace('    response["source"] = source\n    if api.budget()',
        '    response["source"] = source\n    response["edit_scope"] = api.edit_scope(source)\n    if response["edit_scope"]["task_changed"] and api.budget()')
    return ImprovementProgram(source)


def judger_program():
    source=scoped_program().source.replace('return api.ask("Act as the Judger for original CoREx v28.',
        'proposal = api.ask("Act as the Judger for original CoREx v28.',1)
    source=source.replace('    observations = list(',
        '        proposal["judger_lens"] = "v28"\n        return proposal\n    observations = list(',1)
    source=source.replace('        if not faults:\n',
        '        if not faults and len(summary.get("grounded_alternative_cards",[])) < 2:\n',1)
    return ImprovementProgram(source)
