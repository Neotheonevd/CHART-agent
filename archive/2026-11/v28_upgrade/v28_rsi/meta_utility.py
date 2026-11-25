"""Conservative task-quality credit for an executed successor reviser."""


def goal_deficit(receipt):
    if not isinstance(receipt, dict) or receipt.get('error'):
        return None
    outcome = receipt.get('outcome', {})
    error, failures = outcome.get('absolute_error'), outcome.get('errors')
    if type(error) is not int or not isinstance(failures, list) or error < len(failures):
        return None
    return error - len(failures)


def repair_meta_gain(old_best, new_task_best, new_revision_best, known, *,
                     task_changed, behavior_changed, old_observations=(), revision_observations=()):
    """A later task discovery must beat every already available alternative.

    Equal quality with lower cost, immediate solving inside revise, and a
    changed reviser with unchanged task behavior receive no quality credit.
    """
    if not task_changed or not behavior_changed or not new_task_best or new_task_best.get('error'):
        return False
    references = (old_best, new_revision_best, known, *old_observations, *revision_observations)
    if any(not isinstance(r, dict) or r.get('outcome', {}).get('success') for r in references):
        return False
    if new_task_best.get('outcome', {}).get('success'):
        return True
    new_deficit = goal_deficit(new_task_best)
    known_deficits = [goal_deficit(r) for r in references]
    # A transport/program failure in the old branch is not itself a task goal
    # observation. The prior valid incumbent still bounds the claimed gain.
    valid = [value for value in known_deficits if value is not None]
    return (new_deficit is not None and len(valid) >= 2
            and all(new_deficit < value for value in valid))
