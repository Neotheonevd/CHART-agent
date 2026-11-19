"""Recreate the frozen inputs, independently run selected cells and grade the local predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    here=Path(__file__).resolve().parent
    release=args.release.resolve() if args.release else here.parent
    kit=args.kit.resolve()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    destination=work/'run'
    config=dict(os.environ,COREX_WHO_KIT=str(kit),COREX_WHO_PRIOR_SCRIPTS=str(args.prior.resolve()),
                COREX_SEED_CONTEST_OUT=str(destination))
    def trial(*parts):
        subprocess.run([sys.executable,'-X','utf8','-B',str(here/'trial.py'),*parts],env=config,check=True)
    if not destination.exists():
        trial('plan')
    if file_sha(destination/'PROTOCOL.json')!=read(release/'PROTOCOL_FROZEN.json')['sha256']:
        raise ValueError('This kit or source does not reproduce the frozen protocol')
    if not (destination/'PREFLIGHT.json').exists():
        trial('preflight')
    if file_sha(destination/'PREFLIGHT.json')!=file_sha(release/'PREFLIGHT.json'):
        raise ValueError('The 736 first-pass requests differ from the frozen release')
    if args.mode=='prepare':
        print('Verified the frozen 184-task no-answer inputs and 736 first requests. No API calls.')
        return
    valid=read(release/'PROTOCOL.json')['cells']
    if not args.cells or len(set(args.cells))!=len(args.cells) or any(cell not in valid for cell in args.cells):
        raise ValueError('Select distinct registered cells from '+', '.join(valid))
    if args.mode=='run':
        if args.env_file is None or not args.env_file.is_file():
            raise ValueError('Provide the path to your local DeepSeek .env using --env-file')
        def run_cell(cell):
            folder=destination/cell
            if (folder/'FINISHED.json').exists():
                return
            if (folder/'STARTED.json').exists():
                raise RuntimeError('Inspect the existing unfinished ledger before submitting more requests for '+cell)
            trial('cell','--cell',cell,'--env',str(args.env_file.resolve()))
        with ThreadPoolExecutor(max_workers=min(max(args.workers,1),len(args.cells))) as pool:
            list(pool.map(run_cell,args.cells))
    for cell in args.cells:
        folder=destination/cell
        if file_sha(folder/'COORDINATES.json')!=read(folder/'FINISHED.json')['coordinates']:
            raise ValueError('Unsealed coordinates for '+cell)
    sys.path.insert(0,str(kit))
    sys.path.insert(0,str(here))
    from verify_release import grade
    rows=read(kit/'inputs/cohort.json')
    for cell in args.cells:
        coords=read(destination/cell/'COORDINATES.json')
        groups=grade(kit,rows,coords,'final',work/'official_scores'/cell)['groups']
        print(cell,'official final',json.dumps(groups['all'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','run','score'))
    parser.add_argument('--kit',type=Path,required=True,help='Extracted WhoWhen-reproduce.zip')
    parser.add_argument('--prior',type=Path,required=True,help='Previous Who&When review-stability scripts directory')
    parser.add_argument('--work',type=Path,required=True,help='Local output parent; the experiment uses its run subdirectory')
    parser.add_argument('--release',type=Path,help='Published results folder (default is the parent of this scripts directory)')
    parser.add_argument('--cells',nargs='+',help='For example A_control A_graph')
    parser.add_argument('--env-file',type=Path,help='Local .env containing a DeepSeek key; used only in run mode')
    parser.add_argument('--workers',type=int,default=1)
    main(parser.parse_args())
