"""Rebuild each scheduled cell from its original wire responses, then score the sealed coordinates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verify_release import calculate, require


# The frozen deployment imports its own module named "trial".
spec=spec_from_file_location('first_pass_experiment',Path(__file__).with_name('trial.py'))
experiment=module_from_spec(spec)
sys.modules[spec.name]=experiment
spec.loader.exec_module(experiment)
from first_pass_experiment import CELLS, HERE, KIT, OUT, PREVIOUS, checked, execute_cell, load, seal, sha


def slots(folder,phase):
    path=folder/(phase+'.sqlite')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        return db.execute('SELECT case_key,ordinal,stage,key,reserve,status,tokens,checksum FROM slots '
                          'ORDER BY case_key,ordinal').fetchall()


def partial_cell(cell):
    """Inventory every actual dispatch and recover only the predictions the available wires determine."""
    protocol=checked()
    folder=OUT/cell
    reference=folder/'reference'
    arm=cell.split('_',1)[1]
    engine=experiment.ENGINE
    rows=load(experiment.MASK/'inputs/cohort.json')
    public=load(experiment.MASK/'inputs/public.json')
    coordinates={}
    receipts=[]
    unresolved=[]
    seen=set()
    cases={r['case']:r for r in rows}
    journals=set()
    phase_usage={}
    require(not (folder/'FINISHED.json').exists(),'sealed complete cell')
    for row in rows:
        coordinates[row['case']]=dict(case=row['case'],phase=row['phase'],group=row['group'],provisional=None,seed=None,
            relaxed_endpoint_seed=None,terminal=None,final=None,retention_rule=None,graph=None,charges=[])
    with experiment.masked('replay'),experiment.treatment(engine,arm):
        for phase,cap in protocol['phase_caps'].items():
            f=reference/(phase+'.sqlite')
            counts=dict(calls=0,tokens=0,unknown_calls=0,unknown_reserved_tokens=0)
            phase_usage[phase]=counts
            if not f.exists():
                continue
            with closing(sqlite3.connect(f.as_uri()+'?mode=ro',uri=True)) as db:
                entries=db.execute('SELECT case_key,ordinal,stage,key,reserve,status,tokens,checksum,raw FROM slots '
                                   'ORDER BY case_key,ordinal')
                for case,ordinal,stage,key,reserve,status,tokens,checksum,raw in entries:
                    row=cases[case]
                    require(row['phase']==phase,'partial phase')
                    slot=reference/'journals'/case/f'slot_{ordinal:02d}'
                    request=engine.io.Request.build(stage,load(slot/'REQUEST.json'))
                    require((request.key,request.reserve)==(key,reserve),'partial request')
                    journal,=slot.glob('attempt_*/api.json')
                    journals.add(journal.resolve())
                    info,=load(journal)['receipts']
                    require(info['request_hash']==key and info['reserved_tokens']==reserve and
                            not info['automatic_retry'] and not info['dry_run'],'partial transport')
                    if status=='unknown':
                        require(info['status']=='UNKNOWN' and not info.get('response_id') and raw is None
                                and not list(journal.parent.glob('WIRE_RESPONSE*')),'unknown response evidence')
                        unresolved.append(dict(case=case,phase=phase,ordinal=ordinal,stage=stage,request=key,
                                               reserve=reserve,error_type=info.get('error_type'),status='UNKNOWN',
                                               transport_reason_type=info.get('transport_reason_type')))
                        counts['unknown_calls']+=1
                        counts['unknown_reserved_tokens']+=reserve
                        continue
                    require(status=='complete' and info['status']=='COMPLETE' and info['http_status']==200,'partial status')
                    wire=engine.e.durable.AuditedExchange(slot,engine.e.http_library()).existing(journal,request)
                    require(raw==wire and sha256(wire).hexdigest()==checksum,'partial wire')
                    data=json.loads(wire)
                    require(data['id']==info['response_id'] and data['usage']==info['usage'] and
                            data['model']==info['response_model'] and tokens==data['usage']['total_tokens'],'partial receipt')
                    identifier=sha256(data['id'].encode('utf8')).hexdigest()
                    require(identifier not in seen,'duplicate partial return')
                    seen.add(identifier)
                    fee=dict(stage=stage,request=key,response=checksum,tokens=tokens,reserve=reserve)
                    receipts.append(dict(case=case,ordinal=ordinal,**fee,response_id_sha256=identifier,
                        model=data['model'],fingerprint=info['system_fingerprint'],status=info['status'],
                        http_status=info['http_status'],finish_reason=info['finish_reason'],usage=info['usage']))
                    r=coordinates[case]
                    require(len(r['charges'])==ordinal,'partial ordinal')
                    r['charges'].append(fee)
                    counts['calls']+=1
                    counts['tokens']+=tokens
                    if stage=='seed':
                        h=public[case]['history']
                        require(ordinal==0 and engine.io.Request.build('seed',engine.io.public_messages(public[case],row['group'],'seed')).key==key,
                                'partial seed request')
                        parsed=engine.io.Session(lambda n,q:wire).ask(request).parsed
                        graph=experiment.record(parsed,h,arm)
                        r.update(provisional=experiment.without_reason(graph.pop('provisional')),
                                 seed=experiment.without_reason(graph.pop('seed')),graph=graph)
                        if arm=='graph':
                            r['relaxed_endpoint_seed']=experiment.without_reason(experiment.record(parsed,h,'no_outcome')['seed'])
            require(counts['calls']+counts['unknown_calls']<=cap['calls'] and
                    counts['tokens']+counts['unknown_reserved_tokens']<=cap['tokens'],'partial caps')
    require(journals=={p.resolve() for p in (reference/'journals').rglob('api.json')} and unresolved,'partial inventory')
    result=[coordinates[r['case']] for r in rows]
    evidence=dict(cell=cell,completed_calls=len(receipts),unresolved=unresolved,phase_usage=phase_usage,
                  verified_seed_returns=sum(r['graph'] is not None for r in result),full_predictions_available=False,
                  coordinates_sha256=seal(folder/'PARTIAL_COORDINATES.json',result),
                  ledger_sha256=seal(folder/'receipts_hashed.json',receipts),
                  scope='Every available physical reply verified. Initial decisions decoded on the original wires. Final pipeline interrupted.')
    seal(folder/'PARTIAL_AUDIT.json',evidence)
    print(cell,'interrupted',evidence['completed_calls'],'complete returns',len(unresolved),'unknown dispatches',flush=True)


def audit_cell(cell):
    protocol=checked()
    folder=OUT/cell
    reference=folder/'reference'
    if not (folder/'FINISHED.json').exists():
        partial_cell(cell)
        return
    sealed=load(folder/'FINISHED.json')
    native=load(reference/'SEALED.json')
    require(sealed['protocol']==sha(OUT/'PROTOCOL.json') and sealed['coordinates']==sha(folder/'COORDINATES.json'),
            'cell was not frozen before auditing')
    for name,kind in (('schedule','schedule'),('predictions','predictions')):
        require(sha(reference/(name+'.json'))==native[kind]==sealed[kind],name)
    module=spec_from_file_location('previous_wire_audit',PREVIOUS/'audit.py')
    auditor=module_from_spec(module)
    module.loader.exec_module(auditor)
    # Local only. The published ledger hashes the provider ID and omits the model's natural-language content.
    with patch.object(auditor,'OUT',OUT):
        physical=auditor.audit_returns(cell,set())
    schedule=load(reference/'schedule.json')
    require(set(schedule)==set(protocol['phase_caps']),'phases')
    with TemporaryDirectory(dir=OUT) as temp:
        destination=Path(temp)
        execute_cell(cell,'replay',destination,folder/'wire_bank')
        for name in ('schedule.json','predictions.json','SEALED.json'):
            require((reference/name).read_bytes()==(destination/name).read_bytes(),name)
        for phase,cap in protocol['phase_caps'].items():
            actual=slots(reference,phase)
            require(actual==slots(destination,phase),phase+' replay ledger')
            final=schedule[phase]['final']
            require(final['calls']==len(actual)<=cap['calls'] and
                    final['tokens']==sum(item[6] for item in actual)<=cap['tokens'] and
                    final['reserved']==0 and final['blocked']==0,phase+' budget')
            require(all(item[5]=='complete' and item[7] for item in actual),phase+' missing reply')
    require(sum(item['final']['calls'] for item in schedule.values())==physical['calls'],'physical calls')
    summary=dict(cell=cell,physical=physical,native_predictions=184,schedule_sha256=sealed['schedule'],
                 decisions_sha256=sealed['predictions'],coordinates_sha256=sealed['coordinates'],
                 full_schedule_and_slots_replayed=True,measured_cny=None)
    seal(folder/'NATIVE_AUDIT.json',summary)
    print(cell,physical['calls'],'raw provider returns independently replayed',flush=True)


def audit_all(workers, selected):
    require(1<=workers<=len(CELLS)+2,'audit worker count')
    def worker(cell):
        with (OUT/cell/'audit_console.txt').open('w',encoding='utf8') as f:
            cmd=[sys.executable,'-X','utf8','-B',str(HERE/'audit_trial.py'),'cell','--cell',cell]
            result=subprocess.run(cmd,stdout=f,stderr=f)
        if result.returncode:
            raise RuntimeError('Inspect audit_console.txt for '+cell)
        return cell
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(worker,c) for c in selected]
        for job in as_completed(jobs):
            print(job.result(),'verified',flush=True)


def aggregate():
    protocol=checked()
    supplement=load(OUT/'SUPPLEMENT.json')
    require(sha(OUT/'SPEAKER_COORDINATES.json')==load(OUT/'SPEAKER_FROZEN.json')['coordinates'],'frozen speaker predictions')
    exit_status={**load(OUT/'BATCH_ENDED.json'),**load(OUT/'SUPPLEMENT_ENDED.json')}
    audits={}
    coords={}
    receipts={}
    interruptions={}
    for cell in (*CELLS,*supplement['cells']):
        root=OUT/cell
        if exit_status[cell]==0:
            audits[cell]=load(root/'NATIVE_AUDIT.json')
            coord=root/'COORDINATES.json'
            ledger=audits[cell]['physical']['ledger_sha256']
        else:
            audits[cell]=load(root/'PARTIAL_AUDIT.json')
            interruptions[cell]=audits[cell]['unresolved']
            coord=root/'PARTIAL_COORDINATES.json'
            ledger=audits[cell]['ledger_sha256']
        require(audits[cell]['coordinates_sha256']==sha(coord) and ledger==sha(root/'receipts_hashed.json'),cell)
        coords[cell]=load(coord)
        receipts[cell]=load(root/'receipts_hashed.json')
    # Score after every scheduled cell has a terminal status and immutable full or partial inventory.
    for case_file,objects in [('COORDINATES.json',coords),('RECEIPTS_HASHED.json',receipts),('INTERRUPTIONS.json',interruptions)]:
        seal(OUT/case_file,objects)
    result=calculate(KIT,protocol,load(OUT/'PREFLIGHT.json'),coords,receipts,OUT/'scoring',supplement,interruptions)
    for cell in coords:
        if cell in interruptions:
            require(result['cells'][cell]['physical']['calls']==audits[cell]['completed_calls'] and
                    result['cells'][cell]['verified_seed_returns']==audits[cell]['verified_seed_returns'],cell)
            continue
        audited=audits[cell]['physical']
        physical=result['cells'][cell]['physical']
        require(physical['calls']==audited['calls'] and physical['usage']==audited['usage'] and
                physical['stages']==audited['stages'],cell+' receipt agreement')
    seal(OUT/'SUMMARY.json',result)
    from audit_speaker import scores as score_speakers
    speaker=score_speakers(KIT,OUT/'speaker_scoring',load(OUT/'SPEAKER_COORDINATES.json'),coords,load(KIT/'inputs/cohort.json'))
    seal(OUT/'SPEAKER_SCORES.json',speaker)
    items=['PROTOCOL.json','PROTOCOL_FROZEN.json','PREFLIGHT.json','SUPPLEMENT.json','INTERRUPTIONS.json',
           'COORDINATES.json','RECEIPTS_HASHED.json','SUMMARY.json','SPEAKER_PROTOCOL.json',
           'SPEAKER_FROZEN.json','SPEAKER_COORDINATES.json','SPEAKER_SCORES.json']
    require(load(OUT/'GITHUB_protocol.json')['checked_blobs'],'original preregistration')
    historical={}
    for name,bank in [('archive',KIT),('fresh',KIT/'fresh-evidence')]:
        path=bank/'historical/receipts.json'
        if path.is_file():
            historical[name]={sha256(r['response_id'].encode()).hexdigest() for r in load(path)}
    for name in ('newA','newB'):
        path=experiment.ROOT/'runs/who_review_stability_20261119_01'/name/'receipts_hashed.json'
        if path.is_file():
            historical[name]={r['response_id_sha256'] for r in load(path)}
    new={r['response_id_sha256'] for batch in receipts.values() for r in batch}
    require(all(new.isdisjoint(ids) for ids in historical.values()),'response reused from a previous release')
    seal(OUT/'VERIFY.json',dict(sha256={n:sha(OUT/n) for n in items},native=audits,
        protocol_commit=load(OUT/'GITHUB_protocol.json')['revision'],
        supplement_commit=load(OUT/'GITHUB_supplement.json')['revision'],
        speaker_commit=load(OUT/'GITHUB_speaker.json')['revision'],cell_exit_codes=exit_status,
        independent_of_earlier_receipts={k:len(ids) for k,ids in historical.items()},
        transport='Independent live provider returns in every cell; raw wires replayed locally from empty ledgers.',
        portable='Rebuilds raw data redaction, endpoint evidence and causal order, individual provider charges, joint scores and component contrasts.'))
    print(result['promotion'],result['coverage'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('cell','all','score'))
    cli.add_argument('--cell',choices=(*CELLS,'D_graph','D_control'))
    cli.add_argument('--cells',nargs='+',choices=(*CELLS,'D_graph','D_control'))
    cli.add_argument('--workers',type=int,default=4)
    a=cli.parse_args()
    if a.mode=='cell':
        audit_cell(a.cell)
    elif a.mode=='all':
        audit_all(a.workers,a.cells or CELLS)
    else:
        aggregate()
