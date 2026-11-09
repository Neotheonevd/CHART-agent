"""Refresh actual API accounting for the explicitly renewed research session."""
from datetime import datetime
import json
from pathlib import Path

from run_attribution import HERE,save


def audit():
    path=HERE/'RESEARCH_SESSION_2026-11-04.json'
    session=json.loads(path.read_text(encoding='utf-8'))
    runs=list(dict.fromkeys([b['run'] for b in session['batches']]+['meta_utility_pilot_27']))
    ledgers={}
    for run in runs:
        folder=(HERE/'studies'/run).resolve()
        if folder.parent!=(HERE/'studies').resolve():
            raise ValueError('Invalid session run path')
        totals=dict(physical_calls=0,known_tokens=0,unknown_reserved_tokens=0,unknown=0,in_flight=0)
        for journal in folder.rglob('api.json'):
            data=json.loads(journal.read_text(encoding='utf-8'))
            totals['physical_calls']+=data.get('calls',0)
            totals['known_tokens']+=data.get('used_tokens',0)
            totals['unknown_reserved_tokens']+=data.get('unknown_reserved_tokens',0)
            totals['unknown']+=sum(r['status']=='UNKNOWN' for r in data.get('receipts',[]))
            totals['in_flight']+=sum(r['status']=='IN_FLIGHT' for r in data.get('receipts',[]))
        ledgers[run]=totals
    session['ledger_written_local']=datetime.now().astimezone().isoformat()
    session['current_actual_api_ledger']=ledgers
    session['session_actual_api_totals']={key:sum(row[key] for row in ledgers.values()) for key in next(iter(ledgers.values()))}
    session['accounting_scope']='Actual paid journals for this renewed session only; continuation logical costs and frozen common-prefix cost are separately in each protocol/result. Cache reuse is not algorithmic efficiency.'
    save(path,session)
    return {'actual_totals':session['session_actual_api_totals'],'runs':ledgers}


if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False))
