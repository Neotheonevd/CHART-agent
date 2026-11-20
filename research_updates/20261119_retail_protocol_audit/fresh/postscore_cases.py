"""Trace two informative Retail outcomes after the experiments are complete."""
from hashlib import sha256
import json
import os
from pathlib import Path

import run_pair as run


def digest(text):
    return sha256(text.encode()).hexdigest()


def cancel_choice(doc):
    messages=doc["messages"]
    i,call=next((i,c) for i,m in enumerate(messages) for c in m.get("tool_calls") or [] if c["name"]=="cancel_pending_order")
    j,user=next((j,m) for j,m in reversed(list(enumerate(messages[:i]))) if m["role"]=="user")
    choices=("ordered by mistake","no longer needed")
    chosen,=[x for x in choices if x in user["content"].lower()]
    expected,=[r["action"]["arguments"]["reason"] for r in doc["reward_info"]["action_checks"] if r["action"]["name"]==call["name"]]
    receipt,=[r for r in messages[i+1:] if r["role"]=="tool" and r["id"]==call["id"]]
    actual=call["arguments"]["reason"]
    assert not receipt["error"] and json.loads(receipt["content"])["cancel_reason"]==actual==chosen!=expected
    return dict(customer_turn=j,write_turn=i,explicit_customer_reason=chosen,recorded_reason=actual,expected_reason=expected,
                visible_customer_turn_sha256=digest(user["content"]),receipt_sha256=digest(receipt["content"]),
                reward=doc["reward_info"]["reward"],db_reward=doc["reward_info"]["reward_breakdown"]["DB"])


def order_path(doc):
    messages=doc["messages"]
    events=[]
    for i,message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            if call["name"] not in ("exchange_delivered_order_items","return_delivered_order_items"):
                continue
            receipt,=[r for r in messages[i+1:] if r["role"]=="tool" and r["id"]==call["id"]]
            status=None if receipt["error"] else json.loads(receipt["content"])["status"]
            events.append(dict(write_turn=i,name=call["name"],receipt_error=receipt["error"],resulting_status=status,
                               order_id_sha256=digest(call["arguments"]["order_id"]),receipt_sha256=digest(receipt["content"])))
    return dict(actions=events,reward=doc["reward_info"]["reward"],db_reward=doc["reward_info"]["reward_breakdown"]["DB"])


def main():
    components=Path(os.environ.get("COREX_RETAIL_COMPONENTS",run.ROOT/"runs/tau2_retail_component_ablation_20261119_01"))
    sample=run.verify()["sample"]
    def independent(arm, task):
        return run.read(run.OUT/arm/"full40"/run.ARMS[arm]/f"{sample.index(task):03d}"/"TRAJECTORY.json")
    def removal(name, task):
        return run.read(components/name/"cases"/task/"EXECUTION.json")
    choices={arm:cancel_choice(independent(arm,"38")) for arm in run.ARMS}
    choices["without_cancel_motive"]=cancel_choice(removal("cancel_motive","38"))
    order={"full":order_path(independent("verification","27")),"without_write_preconditions":order_path(removal("write_preconditions","27"))}
    complete,removed=order["full"]["actions"],order["without_write_preconditions"]["actions"]
    assert [(c["name"],c["receipt_error"]) for c in complete]==[("exchange_delivered_order_items",False)]
    assert [(c["name"],c["receipt_error"]) for c in removed]==[("return_delivered_order_items",False),("exchange_delivered_order_items",True)]
    assert len({c["order_id_sha256"] for c in complete+removed})==1
    run.save(components/"CASE_PATHS.json",dict(case27=order,case38=choices,
             scope="Post-score source check on synthetic Retail data. Official scores are unchanged."))
    print("Verified task 27's accepted return and rejected exchange; task 38 followed the explicit customer choice in all three traces.")


if __name__=="__main__":
    main()
