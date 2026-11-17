import unittest
from line_resolver import *


def receipt(name, args, data, i, error=False):
    return [dict(role='assistant', tool_calls=[dict(id=str(i), name=name, arguments=args)]),
            dict(role='tool', id=str(i), requestor='assistant', content=json.dumps(data), error=error)]


def history(number='777-222-3333'):
    return [dict(role='user', content='My phone number is '+number)] + receipt('get_customer_by_phone',
        {'phone_number': number}, {'customer_id': 'C9', 'phone_number':number, 'line_ids':['LA','LB']}, 0)


def feed(resolver, data, i=1, error=False):
    resolver.consume(str(i), dict(role='tool', requestor='assistant', id=str(i), content=json.dumps(data), error=error))


class Tests(unittest.TestCase):
    def test_missing_line_requires_observation_not_contact_identity(self):
        h=history()+receipt('get_details_by_id',{'id':'LA'},{'line_id':'LA','phone_number':'7772220000'},1)
        self.assertTrue(assess(h)['trigger']);self.assertEqual(assess(h)['observed_matches'],[])

    def test_complete_binding_is_exact_noop(self):
        h=history()
        for i,line in enumerate(('LA','LB'),1):h+=receipt('get_details_by_id',{'id':line},{'line_id':line,'phone_number':'7772223333' if line=='LB' else '7772220000'},i)
        self.assertFalse(assess(h)['trigger'])

    def test_surface_and_subject_changes(self):
        for num, observed in [('(777) 222-3333','7772223333'),('+1 777 222 4444','7772224444')]:
            r=Resolver(assess(history(num)));feed(r,{'customer_id':'C9','line_ids':['LC','LX']})
            self.assertEqual(r.request()['arguments'],{'id':'LC'})
            feed(r,{'line_id':'LC','phone_number':'7772220000'},2);feed(r,{'line_id':'LX','phone_number':observed},3)
            self.assertEqual(r.result['target_line_id'],'LX');self.assertTrue(all(x['name'] in READ_TOOLS for x in r.reads))

    def test_fresh_membership_replaces_old_list(self):
        r=Resolver(assess(history()));feed(r,{'customer_id':'C9','line_ids':['LNEW']})
        self.assertEqual(r.request()['arguments'],{'id':'LNEW'})

    def test_ambiguity_missing_and_wrong_receipt_never_resolve(self):
        for mode in ('two_matches','missing','wrong_id','error'):
            r=Resolver(assess(history()));feed(r,{'customer_id':'C9','line_ids':['LA','LB']})
            feed(r,{'line_id':'LA','phone_number':'7772223333'},2)
            data={'line_id':'LB','phone_number':'7772223333'}
            if mode=='missing':data.pop('phone_number')
            if mode=='wrong_id':data['line_id']='LX'
            feed(r,data,3,error=mode=='error')
            self.assertIsNone(r.result['target_line_id'])

    def test_unmatched_receipt_rejected(self):
        r=Resolver(assess(history()))
        with self.assertRaises(ValueError):r.consume('expected',dict(role='tool',id='other',content='{}'))

    def test_changed_customer_and_resource_cap(self):
        for data in ({'customer_id':'Cother','line_ids':['LX']},{'customer_id':'C9','line_ids':['L'+str(i) for i in range(9)]}):
            r=Resolver(assess(history()));feed(r,data);self.assertIsNone(r.request());self.assertIsNone(r.result['target_line_id'])

    def test_multiple_user_numbers_and_no_observed_lookup(self):
        self.assertFalse(assess(history()+[dict(role='user',content='Maybe 7772229999')])['trigger'])
        self.assertFalse(assess(history()[:-1])['trigger'])

    def test_private_user_tools_ignored(self):
        h=history();fake=receipt('get_details_by_id',{'id':'LB'},{'line_id':'LB','phone_number':'7772223333'},3)
        fake[0]['role']='user';fake[1]['requestor']='user'
        self.assertEqual(assess(h+fake),assess(h))

    def test_later_invalid_observation_does_not_restore_old_match(self):
        h=history()+receipt('get_details_by_id',{'id':'LA'},{'line_id':'LA','phone_number':'7772220000'},1)
        h+=receipt('get_details_by_id',{'id':'LB'},{'line_id':'LB','phone_number':'7772223333'},2)
        self.assertFalse(assess(h)['trigger'])
        h+=receipt('get_details_by_id',{'id':'LB'},{'line_id':'LX','phone_number':'7772223333'},3)
        self.assertTrue(assess(h)['trigger'])

    def test_wrong_line_success_does_not_change_identity(self):
        h=history()+receipt('enable_roaming',{'line_id':'LA'},'Roaming enabled successfully',1)
        self.assertTrue(assess(h)['trigger']);self.assertEqual(assess(h)['observed_matches'],[])


if __name__=='__main__':unittest.main()
