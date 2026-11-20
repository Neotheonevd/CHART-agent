import copy
import unittest
from origin_adapter import eligible,decide_origin

class Tests(unittest.TestCase):
    def setUp(self):
        self.sources={'p':{'step':1,'text':'Use the faulty formula X for the result.'},
                      'c':{'step':4,'text':'I execute the formula X provided above.'},
                      'late':{'step':6,'text':'I execute the formula X provided above.'}}
        self.receipt={'relation':'changed_input','direction':'alternative','producer':'p','producer_quote':'faulty formula X',
            'consumer':'c','consumer_quote':'execute the formula X provided above','producer_step':1,'consumer_step':4,
            'handoff':{'status':'preserved'}}
        self.packet={'candidate_steps':{'alternative':1,'incumbent':4},'reader_receipt':self.receipt,'source_windows':self.sources}
        self.raw={'alternative_status':'material','incumbent_status':'responsibility_inherited','incumbent_mode':'observed_propagation',
            'incumbent_claim':'authored the faulty formula','incumbent_span':'c','incumbent_quote':'execute the formula X provided above',
            'alternative_span':'p','alternative_quote':'faulty formula X','use_span':'c','use_quote':'execute the formula X provided above',
            'reason':'The earlier producer authored the error and the later action explicitly executed that same formula.'}
        self.incumbent={'reason':'The later actor authored the faulty formula.'}
    def decide(self):return decide_origin(self.raw,self.packet,self.receipt,self.sources,self.incumbent)
    def test_preservation_of_alternative_input_does_not_protect_later_incumbent(self):
        old=copy.deepcopy(self.receipt);paths,status=self.decide()
        self.assertEqual(status,'switch_requested');self.assertEqual(paths['finding'],'responsibility_inherited')
        self.assertEqual(self.receipt,old)
    def test_independent_later_choice_is_not_reassigned(self):
        self.raw['incumbent_mode']='independent_choice'
        self.assertEqual(self.decide()[1],'incumbent_independence_unresolved')
    def test_consumer_must_be_actual_incumbent_not_some_later_event(self):
        self.receipt.update(consumer='late',consumer_step=6)
        self.assertFalse(eligible(self.packet));self.assertEqual(self.decide()[1],'unverified_origin_transfer')
    def test_owned_new_decision_receipt_does_not_qualify(self):
        self.receipt['relation']='own_decision';self.assertFalse(eligible(self.packet))
    def test_later_alternative_or_wrong_source_never_qualifies(self):
        self.packet['candidate_steps']['alternative']=5;self.assertFalse(eligible(self.packet))
        self.packet['candidate_steps']['alternative']=1;self.receipt['producer_quote']='not in source';self.assertFalse(eligible(self.packet))
    def test_claim_must_really_be_in_incumbent_reason(self):
        self.raw['incumbent_claim']='a fabricated premise'
        self.assertEqual(self.decide()[1],'unbound_incumbent_claim')
    def test_origin_quote_cannot_replace_actual_incumbent_use(self):
        self.raw.update(use_span='p',use_quote='faulty formula X')
        self.assertEqual(self.decide()[1],'unbound_incumbent_use')

if __name__=='__main__':unittest.main()
