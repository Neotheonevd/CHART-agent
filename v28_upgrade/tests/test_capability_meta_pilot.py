"""A task failure alone cannot become a modifier-failure support certificate."""
import json
from pathlib import Path
import tempfile

import pytest

from run_capability_meta_pilot import failure_packet,sha
from v28_rsi.capability_agent import CapabilityBundle


ROOT=Path(__file__).resolve().parents[1]/'studies'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')


def support(root,*,changed=False,rejected=True):
    seed=CapabilityBundle.seed()
    save(root/'SEED_BUNDLE.json',seed.sources())
    source=seed.reader.replace('up to two','up to one') if changed else seed.reader
    save(root/'CANDIDATE.json',{'raw':{'role':'reader','source':source,'defect':'Hypothesis only',
                                    'expected_behavior':'A claimed update'},'candidate':None})
    records=[{'stage':'capability_candidate_rejected','error':'No executable role-method change'}] if rejected else []
    save(root/'training/learner/result.json',{'records':records})
    names=('SEED_BUNDLE.json','CANDIDATE.json','training/learner/result.json')
    save(root/'PREDICTIONS_FROZEN.json',{n:sha(root/n) for n in names})


def test_packet_uses_source_identity_and_actual_rejection_not_task_score():
    with tempfile.TemporaryDirectory(prefix='unit_meta_packet_',dir=ROOT) as folder:
        path=Path(folder);support(path)
        _,packet=failure_packet(path)
        assert packet['source_identical']
        assert packet['old_improve_hash']==packet['proposed_improve_hash']
        assert 'fallible hypothesis' in packet['scope']
        assert 'task_id' not in json.dumps(packet)


@pytest.mark.parametrize('changed,rejected',[(True,True),(False,False)])
def test_legitimate_changed_method_or_absent_rejection_is_not_this_fault(changed,rejected):
    with tempfile.TemporaryDirectory(prefix='unit_meta_packet_',dir=ROOT) as folder:
        path=Path(folder);support(path,changed=changed,rejected=rejected)
        with pytest.raises(ValueError):failure_packet(path)


def test_frozen_support_cannot_be_rewritten():
    with tempfile.TemporaryDirectory(prefix='unit_meta_packet_',dir=ROOT) as folder:
        path=Path(folder);support(path)
        (path/'CANDIDATE.json').write_text('{}',encoding='utf-8')
        with pytest.raises(ValueError):failure_packet(path)
