"""Check the original Airline task set and native tools on the protocol used for the Telecom replication."""
import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch


PROJECT=Path(__file__).resolve().parents[1]
PIN='40f46d3540dc95aca145ddecb0464fdd9a1e8c15'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class CaseTests:
    def __init__(self):
        self.results={}

    def pytest_runtest_logreport(self,report):
        if report.when=='call' or report.failed:
            self.results[report.nodeid]=report.outcome


def verify(evidence):
    source=evidence/'src/tau2_v012_40f46d35'
    audited=json.loads((evidence/'reports/TAU2_V012_SOURCE_AUDIT_20261116.json').read_bytes())
    telecom=json.loads((evidence/'reports/TAU2_FULL_CERI114_PROTOCOL_20261117.json').read_bytes())
    assert audited['commit']==telecom['native_commit']==PIN
    assert all(digest(source/p)==h for p,h in audited['source_file_sha256'].items())
    sys.path[:0]=[str(source/'src'),str(evidence/'src/tau2_protocol_20261116/deps')]
    tests=source/'tests/test_domains/test_airline'
    record=CaseTests()
    with ExitStack() as guards:
        for method in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,method,side_effect=AssertionError('Offline preflight')))
        guards.enter_context(patch.dict(os.environ,{'TAU2_DATA_DIR':str(source/'data'),'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}))
        guards.enter_context(patch('dotenv.load_dotenv',return_value=False))
        guards.enter_context(patch.dict(sys.modules,{'polars':None}))
        from loguru import logger
        logger.remove()
        import pytest
        from tau2.data_model.message import ToolCall
        from tau2.domains.airline.environment import get_environment,get_tasks
        tasks=get_tasks()
        ids=[t.id for t in tasks]
        assert len(ids)==len(set(ids))==50
        env=get_environment()
        state=env.get_db_hash()
        reply=env.get_response(ToolCall(id='local-airports',name='list_all_airports',requestor='assistant',arguments={}))
        assert not reply.error and env.get_db_hash()==state and env.get_domain_name()=='airline'
        assert {'SFO','JFK'}<={v['iata'] for v in json.loads(reply.content)}
        names=sorted(tool.name for tool in env.get_tools())
        assert env.get_tools_description('user') is None
        stream=io.StringIO()
        with tempfile.TemporaryDirectory(dir=PROJECT/'scripts') as scratch, redirect_stdout(stream), redirect_stderr(stream):
            status=pytest.main(['-q','-p','no:cacheprovider','--confcutdir='+str(tests),'--basetemp='+str(Path(scratch)/'test'),str(tests)],plugins=[record])
        if status or not record.results or set(record.results.values())!={'passed'}:
            raise RuntimeError(stream.getvalue()[-1800:])
    listed=['data/tau2/domains/airline/'+n for n in ('policy.md','db.json','tasks.json')]
    listed+=['src/tau2/domains/airline/environment.py','src/tau2/domains/airline/tools.py','tests/test_domains/test_airline/test_tools_airline.py']
    subset={k:audited['source_file_sha256'][k] for k in listed}
    assert all(digest(source/p)==h for p,h in subset.items())
    return dict(passed=True,native_commit=PIN,source_url='https://github.com/sierra-research/tau2-bench/tree/'+PIN+'/data/tau2/domains/airline',
        source_files_sha256=subset,task_count=len(ids),ordered_public_task_ids=ids,assistant_tools=names,
        user_tools=0,official_airline_tool_tests=len(record.results),read_only_tool_smoke=True,
        historical_telecom_native_commit=telecom['native_commit'],benchmark_episodes_run=0,method_success_rate=None,
        remote_calls=0,script_sha256=digest(Path(__file__)),
        transfer_scope='Airline is an additional tau2 domain. Evaluate native complete dialogues with a simulated user; Telecom device-permission rules need separate applicability checks. Reading a task identifier or passing tool tests measures infrastructure only.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence-root',type=Path,default=PROJECT.parent/'ceri-research')
    args=parser.parse_args()
    data=verify(args.evidence_root.resolve())
    out=PROJECT/'runs/tau2_airline_scope_20261118'
    out.mkdir(exist_ok=True)
    content=(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode('utf-8')
    file=out/'NATIVE_PREFLIGHT.json'
    if file.exists() and file.read_bytes()!=content:
        raise RuntimeError('Different receipt already exists at this path')
    file.write_bytes(content)
    print({k:data[k] for k in ('task_count','official_airline_tool_tests','benchmark_episodes_run','remote_calls')})
