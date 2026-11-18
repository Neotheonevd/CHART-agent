"""Run the frozen scoring entry with the intended study module registered first."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/who_evidence_routing_20261118'))
import study

if __name__=='__main__':
    assert Path(study.__file__).resolve()==ROOT/'src/who_evidence_routing_20261118/study.py'
    study.score(study.OUT)
