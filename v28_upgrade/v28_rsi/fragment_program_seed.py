"""Use tested partial effects as reusable repair evidence."""
from .ledger_program_seed import ledger_program
from .program_runtime import ImprovementProgram


def fragment_program(enabled=True):
    source = ledger_program().source
    if enabled:
        start = source.index('        for experiment in api.frontier(3):')
        source = source[:start] + '''        for experiment in api.fragment_frontier(3):
            receipt = api.evaluate({"changes":experiment["changes"]})
            frontier_feedback.append({"experiment":experiment,"outcome":receipt["outcome"]})
            if receipt["outcome"].get("success"):
                return receipt
''' + source[start:]
    source = source.replace('    limit = min(6,api.budget()["replays"])',
                            '    limit = min(5,api.budget()["replays"])', 1)
    source = source.replace('and not evidence.get("procedure_contract_failures"):',
        'and not evidence.get("procedure_contract_failures") and not evidence.get("fragment_receipts"):', 1)
    source = source.replace('The strong method already includes public action coverage on repair',
        'The strong method already includes ordered combinations of replay-witnessed partial repair effects. '
        'api.fragment_frontier(limit) proposes one to eight such combinations. A marginal effect proves a reduction '
        'only in the observed context. Use actual fragment_receipts to change the experiment choice or future revision '
        'logic when a concrete defect is observed. The strong method also includes public action coverage on repair', 1)
    return ImprovementProgram(source)
