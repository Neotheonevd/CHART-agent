"""A single, prospectively registered extra pair after a provider transport interruption."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.util import module_from_spec,spec_from_file_location
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

spec=spec_from_file_location('first_pass_experiment',Path(__file__).with_name('trial.py'))
original=module_from_spec(spec)
sys.modules[spec.name]=original
spec.loader.exec_module(original)

PAIR=('D_control','D_graph')


def freeze():
    original.checked()
    root=original.OUT
    assert not (root/'scoring').exists() and not (root/'SUMMARY.json').exists()
    dbfile=root/'B_control/reference/evaluation.sqlite'
    with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)) as db:
        items=db.execute("SELECT case_key,ordinal,stage,key FROM slots WHERE status='unknown'").fetchall()
    assert len(items)==1
    case,ordinal,stage,key=items[0]
    physical=root/'B_control/reference/journals'/case/f'slot_{ordinal:02d}'/'attempt_0000'
    info,=original.load(physical/'api.json')['receipts']
    assert info['status']=='UNKNOWN' and not list(physical.glob('WIRE_RESPONSE*')) and not info.get('response_id')
    doc=dict(base_protocol=original.sha(root/'PROTOCOL.json'),base_protocol_commit=original.load(root/'GITHUB_protocol.json')['revision'],
             cells=list(PAIR),script_sha256=original.sha(Path(__file__)),
             reason=dict(cell='B_control',case=case,ordinal=ordinal,stage=stage,request_sha256=key,error_type=info['error_type']),
             interpretation='All original arms remain in reporting. A missing original pair cannot pass the registered three-of-three promotion rule. Run exactly one supplementary control and graph pair. Report D individually; if available also describe all complete paired repetitions, explicitly naming their membership. No substitution, no further supplemental draws and no outcome-dependent selection.',
             protocol='Same 184 answer-hidden public trajectories, settings, budget caps, arm code, and complete downstream deployment. No information crosses ledgers. Keep all completed returns from incomplete cells; publish available first-stage coverage separately, with no imputed final prediction.',
             freeze_timing='Added after the documented provider interruption and before accessing any experiment scores.')
    original.seal(root/'SUPPLEMENT.json',doc)
    print('Frozen independent supplementary pair',flush=True)


def live(cell):
    from dotenv import dotenv_values
    root=original.OUT
    original.checked()
    doc=original.load(root/'SUPPLEMENT.json')
    assert cell in PAIR and doc['cells']==list(PAIR) and doc['script_sha256']==original.sha(Path(__file__))
    assert (root/'GITHUB_supplement.json').is_file()
    config=dotenv_values(original.ROOT/'.env',encoding='utf-8-sig')
    assert (config.get('DEEPSEEK_API_BASE') or 'https://api.deepseek.com').rstrip('/') in {'https://api.deepseek.com','https://api.deepseek.com/v1'}
    assert (config.get('DEEPSEEK_MODEL') or 'deepseek-flash')=='deepseek-flash'
    os.environ['DEEPSEEK_API_KEY']=config['DEEPSEEK_API_KEY']
    folder=root/cell
    original.exclusive(folder/'STARTED.json',dict(pid=os.getpid(),protocol=doc['base_protocol'],supplement=original.sha(root/'SUPPLEMENT.json')))
    original.execute_cell(cell,'live',folder/'reference')


def batch():
    def one(cell):
        folder=original.OUT/cell
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'console.txt').open('x',encoding='utf8') as f:
            return subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__)),'cell','--cell',cell],stdout=f,stderr=f).returncode
    with ThreadPoolExecutor(max_workers=2) as executor:
        results=dict(zip(PAIR,executor.map(one,PAIR),strict=True))
    original.seal(original.OUT/'SUPPLEMENT_ENDED.json',results)
    print(results,flush=True)
    return int(any(results.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('freeze','batch','cell'))
    parser.add_argument('--cell',choices=PAIR)
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='batch':
        sys.exit(batch())
    else:
        live(args.cell)
