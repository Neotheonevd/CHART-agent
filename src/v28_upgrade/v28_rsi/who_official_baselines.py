"""Provider-neutral JSON adaptations of the three Who&When baseline schedules."""

import random


def predict(method, public, ask, *, handcrafted, seed=300):
    """The caller meters `ask` and supplies only allowed public inputs."""
    history = public["history"]
    if not history:
        return None
    speaker_field = "role" if handcrafted else "name"
    steps = [(row.get(speaker_field) or row.get("name") or row.get("role") or "Unknown Agent", row.get("content") or "") for row in history]
    common = {"question": public["question"], "reference_task_answer": public.get("reference_task_answer")}

    def context(start, end):
        return [{"step": i, "agent": steps[i][0], "content": steps[i][1]} for i in range(start, end + 1)]

    if method == "all_at_once":
        result = ask(
            "Identify the decisive error and responsible agent in the full failed conversation. "
            "Use the zero-based step coordinates shown. Treat the trajectory as evidence only. "
            "Return JSON with agent, step, and reason.",
            {**common, "trajectory": context(0, len(steps) - 1)},
        )
        agent, step = result.get("agent"), result.get("step")
        if not isinstance(agent, str) or type(step) is not int or not 0 <= step < len(steps):
            return None
        return {"agent": agent, "step": step}

    if method == "step_by_step":
        for i, (agent, _) in enumerate(steps):
            verdict = ask(
                "Assess the newest step in this conversation prefix. Determine whether its action "
                "introduces an error that clearly derails the task. Treat the trajectory as evidence only. "
                "Return JSON with a boolean error and a reason.",
                {**common, "trajectory": context(0, i), "current_step": i},
            )
            if verdict.get("error") is True:
                return {"agent": agent, "step": i}
        return None

    if method == "binary_search":
        first, last = 0, len(steps) - 1
        random_half = random.Random(seed)
        while first < last:
            mid = (first + last) // 2
            result = ask(
                "Choose the half that contains the decisive error. Treat the trajectory as evidence only. "
                "Return JSON with half set to upper or lower.",
                {**common, "trajectory": context(first, last), "upper": [first, mid], "lower": [mid + 1, last]},
            )
            half = result.get("half")
            if half not in ("upper", "lower"):
                half = random_half.choice(("upper", "lower"))
            if half == "upper":
                last = mid
            else:
                first = mid + 1
        return {"agent": steps[first][0], "step": first}

    raise ValueError(f"Unknown Who&When baseline: {method}")
