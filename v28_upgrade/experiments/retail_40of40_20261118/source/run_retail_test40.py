"""Frozen native Retail test40: baseline versus graph development implementation."""
import sys,copy,subprocess,shutil
from pathlib import Path
import run_tau2_retail_dev as dev
from v28_rsi import retail_graph_agent as graph
live=dev.live
OUT=live.HERE/'studies/retail_test40_20261118'

def register(arms):assert not arms

def factory(tools,domain_policy,llm,llm_args,**_):
    return graph.RetailGraphAgent(tools=tools,domain_policy=domain_policy,llm=llm,llm_args=llm_args)

def configure(mode):
    dev.configure()
    from tau2.registry import registry
    if registry.get_agent_factory('ceri_retail_graph') is None:
        registry.register_agent_factory(factory,'ceri_retail_graph')
    dev.engine.METHODS=('llm_agent',) if mode=='baseline' else ('ceri_retail_graph',)
    dev.engine.CERI=()
    dev.budget.OUT=OUT/mode
    dev.budget.MAX_CALLS=4800;dev.budget.MAX_TOKENS=16_000_000;dev.budget.MAX_PEAK_NANOS=3_000_000_000

def prepare():
    from tau2.data_model.tasks import Task
    if (OUT/'PROTOCOL.json').exists():raise RuntimeError('Already frozen')
    splits=live.read(dev.DATA/'split_tasks.json')
    sample=list(splits['test']);assert len(sample)==40 and not set(sample)&set(splits['train'])
    tasks={t['id']:t for t in live.read(dev.DATA/'tasks.json')}
    for t in sample:Task.model_validate(tasks[t])
    base=live.read(dev.OUT/'PROTOCOL.json')
    sources=[Path(__file__),Path(graph.__file__),Path(dev.__file__),Path(dev.engine.__file__),Path(dev.budget.__file__),Path(live.__file__)]
    sources += [dev.DATA/n for n in ('tasks.json','split_tasks.json','db.json','policy.md')]
    for mode,arm in [('baseline','llm_agent'),('graph','ceri_retail_graph')]:
        p=copy.deepcopy(base)
        p.update(sample=sample,arms=[arm],pins={str(s.resolve()):live.sha(s) for s in sources},
            scope='Native Retail test40 end-to-end; one trial; graph agent is current development implementation, not original Telecom champion or established SOTA',
            evaluation='Official state plus required NL assertions; all models DeepSeek; graph/learning calls included in agent budget',
            learning='Graph arm starts empty; chronological earlier visible test dialogues only; no reward, hidden user scenario or reference actions passed to learner; report online adaptation separately from frozen evaluation',
            batch_call_cap=4800,batch_token_cap=16000000,peak_price_budget_usd=3)
        live.durable_save(OUT/mode/'PROTOCOL.json',p)
        for s in sources:
            if s.suffix=='.py':
                dest=OUT/mode/'SOURCE_SNAPSHOT'/s.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,dest)
    live.durable_save(OUT/'PROTOCOL.json',{'sample':sample,'n':40,'modes':['baseline','graph'],'initial_experience':'empty','budget_usd_ceiling':6,'automatic_retry':False})

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='queue':
        with (OUT/'QUEUE_LOCK').open('x') as f:f.write('single launch')
        for arm in ('baseline','graph'):
            live.durable_save(OUT/'STATUS.json',{'stage':'running','mode':arm})
            with (OUT/arm/'stdout.log').open('x') as o,(OUT/arm/'stderr.log').open('x') as e:
                r=subprocess.run([sys.executable,'-X','utf8','-B',__file__,arm],cwd=live.HERE,stdout=o,stderr=e)
            if r.returncode:
                live.durable_save(OUT/'STATUS.json',{'stage':'blocked','mode':arm,'returncode':r.returncode});sys.exit(r.returncode)
        live.durable_save(OUT/'STATUS.json',{'stage':'complete'})
    else:
        configure(mode)
        dev.engine.execute(destination=OUT/mode,revision=sys.modules[__name__])
