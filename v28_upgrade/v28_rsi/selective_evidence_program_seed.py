"""Pay for self-revision only when current process evidence warrants it.

The gate is evaluated afresh on every invocation. It does not generate a
permanently deferring child. All task/archive methods remain the shared strong
self-evidence method, so avoiding revision overhead is not an RSI gain.
"""
from .self_evidence_program_seed import self_evidence_program
from .program_runtime import ImprovementProgram


NO_CURRENT_DEFECT = '没有当前程序契约错误或无信息重复；任务未成功/分数平本身不构成程序故障'


def selective_evidence_program():
    source = self_evidence_program().source
    anchor = '    evidence = summary.get("revision_evidence",{})\n    checkpoints = summary.get("method_checkpoints",[])'
    if source.count(anchor) != 1:
        raise ValueError('Selective revision eligibility anchor must occur exactly once')
    replacement = ('    evidence = summary.get("revision_evidence",{})\n'
        '    if not evidence.get("eligible_process_defects"):\n'
        '        return {"source":None,"deferred":True,"reason":'+repr(NO_CURRENT_DEFECT)+'}\n'
        '    checkpoints = summary.get("method_checkpoints",[])')
    return ImprovementProgram(source.replace(anchor,replacement,1))
