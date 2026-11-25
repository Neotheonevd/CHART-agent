"""No-network diagnostic: compile each graph independently and native replay."""
from types import SimpleNamespace
import run_executable_skill_trial as r
from v28_rsi.executable_repair_skills import SkillRuntime,validate_library

if __name__=='__main__':
    out=r.study('executable_skills_73')
    raw=r.read(out/'bootstrap/raw_3.json');spec=r.read(out/'TOOLS.json')
    refs=r.read(out/'EXPERIENCE.json')['experience_refs'];valid=[];rejections=[]
    for skill in raw['skills']:
        try:valid.extend(validate_library({'skills':[skill]},spec,refs)['skills'])
        except Exception as exc:rejections.append({'name':skill.get('name'),'error':str(exc)})
    r.save(out/'INDEPENDENT_GRAPH_COMPILATION.json',{'skills':valid,'rejections':rejections})
    results=[]
    for row in r.read(out/'POSITIVE_TRAIN_CASES.json'):
        model=SimpleNamespace(blocked_unknown=False,config=SimpleNamespace(max_total_tokens=400000))
        env=r.base.BoundedEnvironment(r.environment(row['task_id']),replay_cap=16,query_cap=16)
        engine=r.ProgramAgent(model,phase='repair',env=env,max_calls=0,max_queries=16,max_replays=16)
        reports=[SkillRuntime(engine).run(skill) for skill in valid]
        item={'ref':row['ref'],'success':bool(engine.incumbent['outcome'].get('success')),
              'reports':reports,'initial':engine.initial_public_diagnostics,'records':engine.records}
        results.append(item)
        print(row['ref'],item['success'],[x.get('error') for x in reports],flush=True)
    r.save(out/'NATIVE_OFFLINE_COMPILE_DIAGNOSTIC.json',results)
