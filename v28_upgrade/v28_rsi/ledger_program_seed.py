"""Compile one evidence-grounded edit, then let the matched assay execute it."""
from .frontier_program_seed import frontier_program
from .program_runtime import ImprovementProgram


REVISION = '''
def revise(ctx, api):
    summary = ctx.get("process_summary",{})
    evidence = summary.get("revision_evidence",{})
    checkpoints = summary.get("method_checkpoints",[])
    budget = api.budget()
    assay = ctx.get("revision_assay",False)
    if budget["model_calls"] < (3 if assay else 12):
        return {"source":None,"deferred":True,"reason":"Keep enough model calls for the matched continuation."}
    if ctx["phase"] == "repair":
        if budget["replays"] < (3 if assay else 14) or len(checkpoints) < 2:
            return {"source":None,"deferred":True,"reason":"No affordable matched test at this checkpoint."}
        for trial in checkpoints[-2:]:
            if trial.get("best_error_after") < trial.get("best_error_before"):
                return {"source":None,"deferred":True,"reason":"The task procedure is making verified progress."}
        if not evidence.get("frontier_invocations") and not evidence.get("procedure_contract_failures"):
            return {"source":None,"deferred":True,"reason":"Execute the fixed action coverage method before editing it."}
    else:
        reads = evidence.get("recent_source_reads",[])
        repeated = len(reads) >= 2 and sorted(reads[-2]) == sorted(reads[-1]) and bool(evidence.get("unread_steps"))
        if not repeated and not evidence.get("procedure_contract_failures"):
            return {"source":None,"deferred":True,"reason":"No observed acquisition or execution defect requiring an edit."}
    reply = api.ask("Diagnose ONE process defect from actual receipts, then make one small executable edit. Use the evidence ledger to distinguish fact, hypothesis, and expected outcome. Do not infer the attribution gold or the failure of an individual component from a failed whole plan. If the evidence is insufficient, decline. Return JSON {edits:[{old:one exact unique substring of current_source,new:replacement Python text}],defect:string,expected_observation:string}. At most three replacements. The strong method already includes public action coverage on repair and exact terminal source recovery on diagnosis. The protected matched host runs each candidate once; do not call api.test_program. Reviser changes should alter how a later real edit is chosen, gated, or allocated. Task-only controls must preserve revise. Allowed methods and syntax are in the supplied contract; its complete-source output format is replaced by this edit list. No hidden task IDs, answers, tool outputs, assertions, or invented facts in source.", {"current_source":ctx["source"],"phase":ctx["phase"],"evidence":evidence,"checkpoints":summary.get("method_checkpoints",[])[-4:],"observed_trials":ctx["trials"][-3:],"task_input":ctx["task_input"],"allowed_scope":ctx.get("allowed_edit_scope"),"budget":budget,"contract":ctx["scoped_edit_contract"]})
    edits = reply.get("edits",[])
    defect = reply.get("defect")
    expected = reply.get("expected_observation")
    if not isinstance(edits,list) or not edits or len(edits) > 3 or not isinstance(defect,str) or not defect or not isinstance(expected,str) or not expected:
        return {"source":None,"change_summary":"No compact evidence-grounded edit proposed."}
    source = ctx["source"]
    for edit in edits:
        if not isinstance(edit,dict):
            return {"source":None,"change_summary":"Invalid edit format."}
        old = edit.get("old")
        new = edit.get("new")
        if not isinstance(old,str) or not old or not isinstance(new,str) or source.count(old) != 1:
            return {"source":None,"change_summary":"Edit target was not unique in current source."}
        source = source.replace(old,new,1)
    return {"source":source,"change_summary":defect[:240] + " Expected: " + expected[:220]}
'''


def ledger_program(frontier_enabled=True):
    task = frontier_program(enabled=frontier_enabled).source.split('\ndef revise(ctx, api):', 1)[0]
    task = task.replace('return api.ask("Act as the Judger for original CoREx v28.',
                        'proposal = api.ask("Act as the Judger for original CoREx v28.', 1)
    task = task.replace('    frontier_feedback = []',
        '        evidence = ctx.get("process_summary",{}).get("revision_evidence",{})\n'
        '        if evidence.get("missing_terminal_cards"):\n'
        '            proposal["judger_lens"] = "terminal_sources"\n'
        '        return proposal\n'
        '    frontier_feedback = []', 1)
    return ImprovementProgram(task + REVISION)
