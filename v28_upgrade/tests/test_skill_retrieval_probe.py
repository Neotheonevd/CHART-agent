import copy
from run_skill_retrieval_probe import select,NoModel
from test_executable_repair_skills import library,World
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.executable_repair_skills import SkillRuntime


def test_archived_effective_anchor_is_really_executed_after_newer_failures():
    seed=library();bad=[]
    for i in range(2):
        skill=copy.deepcopy(seed['skills'][0]);skill['name']='new_'+str(i)
        skill['steps'][2]['when']={'eq':[{'ref':'line.roaming_enabled'},True]};bad.append(skill)
    learned={'skills':seed['skills']+bad}
    def solve(arm):
        world=World();e=ProgramAgent(NoModel(),phase='repair',env=world,max_calls=0,max_queries=8,max_replays=4)
        for skill in select(arm,seed,learned,'Fix fixture'):
            if e.incumbent['outcome']['success']:break
            SkillRuntime(e).run(skill)
        assert e.calls==0
        return e.incumbent['outcome']['success']
    assert solve('fixed_only') and not solve('latest_two') and solve('latest_with_anchor')


def test_retrieval_policies_keep_same_two_skill_limit_and_no_archive_mutation():
    seed=library();learned=copy.deepcopy(seed);original=copy.deepcopy(learned)
    for a in ('fixed_only','latest_two','latest_with_anchor'):assert len(select(a,seed,learned,'fixture'))<=2
    assert learned==original
