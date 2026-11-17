import unittest
from analyze import paired,aggregate,official_functions,official_categories


class MetricBoundaries(unittest.TestCase):
    def test_fixed_denominator_keeps_failed_trace_and_uses_gold_pairs(self):
        calculate=official_functions(['calculate_metrics','normalize_category'])['calculate_metrics']
        categories=official_categories()
        truth=dict(errors=[dict(location='a',category='Goal Deviation'),dict(location='b',category='Goal Deviation')])
        prediction=dict(errors=[dict(location='a',category='Goal Deviation')])
        hit=calculate(truth,prediction,categories);missing=calculate(truth,dict(errors=[]),categories)
        self.assertEqual(hit['joint_accuracy'],.5)
        self.assertEqual(aggregate([hit,missing])['location_category_joint'],.25)
    def test_paired_loss_and_gain_are_not_hidden_by_equal_aggregate(self):
        result=paired([0,.5,.25],[.5,0,.25])
        self.assertEqual(result['mean_delta'],0)
        self.assertEqual((result['improved'],result['worsened'],result['unchanged']),(1,1,1))
        self.assertEqual(result['unadjusted_exact_two_sided_sign_p'],1)
    def test_all_ties_have_zero_interval(self):
        result=paired([.1,.2],[.1,.2])
        self.assertEqual(result['descriptive_paired_bootstrap95'],[0,0])
        self.assertEqual(result['unadjusted_exact_two_sided_sign_p'],1)


if __name__=='__main__':unittest.main()
