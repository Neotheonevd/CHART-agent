"""Choose a proposer view before any model result for this case becomes visible."""
import hashlib
from fractions import Fraction

COMPACT, EXPANDED = 'parent', 'context'
ARMS = ('compact', 'expanded', 'missing_step_only', 'learned', 'learning_removed')
CALIBRATION_PER_GROUP = 24


def stable_order(case):
    return hashlib.sha256(('ceri-source-routing-20261118-v1\0'+case).encode()).hexdigest()


def split(rows):
    groups = sorted({row['group'] for row in rows})
    calibration, evaluation = [], []
    for group in groups:
        ordered = sorted((row for row in rows if row['group']==group), key=lambda row:stable_order(row['case']))
        assert len(ordered) > CALIBRATION_PER_GROUP
        calibration.extend(ordered[:CALIBRATION_PER_GROUP])
        evaluation.extend(ordered[CALIBRATION_PER_GROUP:])
    return (sorted(calibration,key=lambda r:stable_order(r['case'])),
            sorted(evaluation,key=lambda r:stable_order(r['case'])))


def initial():
    return {feature:{route:{'n':0,'credit':0} for route in (COMPACT,EXPANDED)}
            for feature in ('all_represented','missing_original_step')}


def choose_route(arm, feature, state, training=False):
    if arm == 'compact':
        return COMPACT
    if arm == 'expanded':
        return EXPANDED
    if arm == 'missing_step_only':
        return EXPANDED if feature=='missing_original_step' else COMPACT
    if arm not in ('learned','learning_removed'):
        raise ValueError('Unknown routing arm')
    cell = state[feature]
    if training:
        return COMPACT if cell[COMPACT]['n'] <= cell[EXPANDED]['n'] else EXPANDED
    if arm == 'learning_removed' or min(item['n'] for item in cell.values()) < 2:
        return COMPACT
    # A Beta(1,1) prior on the fraction of two available evidence checks met.
    # Ties default to the shorter original proposer.
    def mean_credit(route):
        item=cell[route]
        return Fraction(item['credit']+1,2*item['n']+2)
    return EXPANDED if mean_credit(EXPANDED)>mean_credit(COMPACT) else COMPACT


def observe(state, feature, route, verified_relation, verified_handoff):
    if verified_handoff and not verified_relation:
        raise ValueError('Handoff requires a verified directed relation')
    cell=state[feature][route]
    cell['n']+=1
    cell['credit']+=int(verified_relation)+int(verified_handoff)
