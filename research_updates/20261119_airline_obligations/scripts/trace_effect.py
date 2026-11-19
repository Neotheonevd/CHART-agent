"""Post-score check of which interventions reached bookings, tools, and the final database."""
from collections import Counter
from unittest.mock import patch
import experiment as ex
from obligation_agent import evidence


def tool_path(record, writes_only):
    return [(c["name"],c["arguments"]) for m in record["simulation"]["messages"] for c in m.get("tool_calls") or []
            if not writes_only or c["name"] in evidence.OPERATIONS]


def diagnose():
    summary={}
    tasks={r["task"]:r for r in ex.verify()["tasks"]}
    for study in ex.STUDIES:
        rows=[]
        counts=Counter()
        for row in ex.native.load(ex.OUT/study/"RESULTS.json")["per_task"]:
            base=ex.OUT/study/"cases"/row["task"]
            control=ex.sealed_case(base,"native")
            treatment=ex.sealed_case(base,"evidence")
            iv=treatment["intervention"]
            counts["final_db_identical_all"]+=control["database_sha256"]==treatment["database_sha256"]
            if not iv: continue
            # The native agent's private state and the delivered simulation can differ in their
            # boundary message metadata. Capture the actual detector input during offline replay.
            captured=[]
            original_detect=evidence.detect
            def capture(prefix,draft):
                signals=original_detect(prefix,draft)
                if signals and draft==iv["draft"] and ex.native.digest(prefix)==iv["prefix_sha256"]:
                    assert signals==iv["reasons"] and len(prefix)==iv["before"]
                    captured.append(prefix)
                return signals
            with patch.object(evidence,"detect",capture):
                replay=ex.episode(ex.prior.task_at(tasks[row["task"]]),"evidence",base,False)
            assert all(replay[k]==treatment[k] for k in ex.CHECK)
            prefix,=captured
            successes,_=evidence.observed(prefix)
            signal=iv["reasons"].get("authorization")
            writes_since=[]
            if signal:
                writes_since=[dict(index=i,name=call["name"],argument_names=sorted(call["arguments"]))
                              for i,_,call,_ in successes if i>signal["authorization"]["index"] and call["name"] in evidence.OPERATIONS]
            draft_tools=[c["name"] for c in iv["draft"]["tool_calls"]]
            revised_tools=[c["name"] for c in iv["revision"]["tool_calls"]]
            original_words=iv["draft"]["content"]
            revised_words=iv["revision"]["content"]
            change=dict(proposal_text_changed=original_words!=revised_words,
                        immediate_tool_names_changed=draft_tools!=revised_tools,
                        whole_episode_tool_actions_changed=tool_path(control,False)!=tool_path(treatment,False),
                        whole_episode_write_actions_changed=tool_path(control,True)!=tool_path(treatment,True),
                        final_db_changed=control["database_sha256"]!=treatment["database_sha256"],
                        graph_flagged_separate_write_after_booking=bool(signal and any(w["name"]=="book_reservation" for w in writes_since)
                            and set(signal["operations"])&{"update_reservation_baggages","update_reservation_flights","update_reservation_passengers"}))
            for k,v in change.items(): counts[k]+=v
            rows.append(dict(task=row["task"],families=sorted(iv["reasons"]),draft_tools=draft_tools,revised_tools=revised_tools,
                 operations=signal["operations"] if signal else [],successful_writes_since_confirmation=writes_since,**change))
        summary[study]=dict(n=50,activated=len(rows),counts=dict(counts),per_trigger=rows,scores_sha256=ex.native.sha(ex.OUT/study/"RESULTS.json"))
    ex.seal(ex.OUT/"EFFECT_PATHS.json",dict(studies=summary,scope="Post-score mechanistic trace; no calls to the provider or reward-based intervention.",code=ex.native.sha(__file__)))
    print({k:v["counts"] for k,v in summary.items()})


if __name__=="__main__":
    diagnose()
