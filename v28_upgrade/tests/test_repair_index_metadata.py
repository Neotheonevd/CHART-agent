import pytest

from resume_repair_index_metadata import metadata_read
from v28_rsi.experience_feedback import WitnessStore


def test_large_complete_index_is_host_readable_without_enlarging_evidence_budget():
    store=WitnessStore()
    metadata=store.put({'complete_source_index':[{'ref':str(i).zfill(64),'metadata':'m'*160} for i in range(400)]})
    with pytest.raises(ValueError,match='exceed'):store.read([metadata])
    result=metadata_read(WitnessStore.read,store,[metadata])
    assert len(result['witnesses'][0]['value']['complete_source_index'])==400
    raw=store.put({'actual_source_text':'x'*70000})
    with pytest.raises(ValueError,match='exceed'):metadata_read(WitnessStore.read,store,[raw])
    with pytest.raises(ValueError,match='exceed'):metadata_read(WitnessStore.read,store,[metadata,raw])


def test_metadata_over_hard_cap_fails_without_prefix_truncation():
    store=WitnessStore();ref=store.put({'complete_source_index':['x'*1100000]})
    with pytest.raises(ValueError,match='exceed'):metadata_read(WitnessStore.read,store,[ref])
