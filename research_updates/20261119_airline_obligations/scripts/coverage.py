"""Before scoring, map which subsequent native turns can be reconsidered from their visible prefixes."""
from collections import Counter
import experiment as ex
import evidence


def trace(messages):
    prefix,first = [], {arm:None for arm in ex.ARMS}
    for raw in messages:
        current = evidence.slim(raw)
        if current["role"]=="assistant":
            all_reasons=evidence.detect(prefix,current)
            for arm in ex.ARMS:
                eligible=ex.policy.active(all_reasons,arm)
                if eligible and first[arm] is None:
                    first[arm]=dict(index=len(prefix),families=sorted(eligible),prefix_sha256=ex.native.digest(prefix))
        prefix.append(current)
    return first


def run():
    plan=ex.verify()
    rows=[]
    for row in plan["tasks"]:
        task=row["task"]
        path=ex.ordered.ORDERED/"cases"/task/"native.json"
        assert ex.native.sha(path)==plan["historical_native"][task]
        record=ex.native.load(path)
        assert record["simulation"]["reward_info"] is None
        rows.append(dict(task=task,arms=trace(record["simulation"]["messages"])))
    summary={}
    for arm in ex.ARMS:
        selected=[r["arms"][arm] for r in rows if r["arms"][arm]]
        summary[arm]=dict(tasks=len(selected),families=dict(Counter(k for r in selected for k in r["families"])))
    ex.seal(ex.OUT/"HISTORICAL_TRIGGER_COVERAGE_CHECK.json",dict(n=len(rows),arms=summary,per_task=rows,
        protocol=ex.native.sha(ex.OUT/"PROTOCOL.json"),code=ex.native.sha(__file__),reads_rewards=False,new_calls=0))
    print(summary)


if __name__=="__main__":
    run()
