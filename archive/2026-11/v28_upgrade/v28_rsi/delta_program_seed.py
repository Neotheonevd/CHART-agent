"""Smaller self-edits, identical task seed. This interface is not an RSI gain."""
from .program_runtime import ImprovementProgram
from .role_program_seed import ROLE_SOURCE


DELTA_REVISE = '''
def revise(ctx, api):
    own = dict(ctx)
    own["phase"] = "self"
    diagnosis = improve(own,api)
    response = api.ask(ctx["edit_contract"] + " EDIT FORMAT OVERRIDE: return JSON edits:[{old:an exact nonempty substring occurring ONCE in current_source,new:replacement Python text}],change_summary. At most 6 small source edits; keep unchanged code implicit. Edit the responsible Reader/Judger/Repairer policy AND future revise behavior. Both functions must remain valid. Do not repeat the entire program unless necessary. Repeated plans are already cached with zero new replay cost; adding dedup alone is not substantive. Whole-plan failure cannot disprove each component. Prefer a falsifiable search/feedback/source-coverage change and make future meta-testing use observed outcomes. Any specific local tool parameters must be acquired from task_input, observations or trials at runtime; no case IDs or canned task solutions. Return edits:[] when no supported change exists.", {"current_source":ctx["source"],"phase":ctx["phase"],"self_diagnosis":diagnosis,"process_summary":ctx.get("process_summary",{}),"task_input":ctx["task_input"],"trials":ctx["trials"],"incumbent":ctx["incumbent"],"remaining_budget":api.budget()})
    source = ctx["source"]
    edits = response.get("edits",[])
    if not isinstance(edits,list) or not edits or len(edits) > 6:
        return {"source":None,"change_summary":response.get("change_summary")}
    for edit in edits:
        old = edit.get("old")
        new = edit.get("new")
        if not isinstance(old,str) or not old or not isinstance(new,str) or source.count(old) != 1:
            return {"source":None,"change_summary":"Rejected ambiguous source edit; no code was applied."}
        source = source.replace(old,new)
    response["source"] = source
    if api.budget()["model_calls"] >= 4 and (ctx["phase"] == "diagnosis" or api.budget()["replays"] >= 2):
        response["self_test"] = api.test_program(source)
    return response
'''


def delta_program():
    return ImprovementProgram(ROLE_SOURCE.split('\ndef revise(ctx, api):')[0] + DELTA_REVISE)
