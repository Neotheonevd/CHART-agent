"""Run independent draws at different times for a given trace, including on Windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import front


def run(release,traces,out,workers,live):
    p=front.protocol(release)
    front.lock_run(out,p)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for draw in p["draws"]:
            cases=p["cases"]
            for start in range(0,len(cases),workers):
                group=cases[start:start+workers]
                results=list(pool.map(lambda row:front.generate_front(out,traces,row,draw,set(p["unresolved_hashes"]),live),group))
                print("front",draw,start+len(group),"/",len(cases),"verified complete slots",sum(results),flush=True)
                if len(group)>=4 and not any(results):
                    raise RuntimeError("No complete response in block")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=HERE.parent)
    parser.add_argument("--traces",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    assert 1<=args.workers<=32
    run(args.release,args.traces,args.out,args.workers,args.live)
