from datetime import datetime
import json
import unittest
import policy


CLOCK = datetime(2024, 5, 15, 15)
LEGS = [dict(flight_number='F1', date='2024-05-16')]
ORDER = dict(reservation_id='A', user_id='u', cabin='basic_economy', flights=LEGS, insurance='no',
             created_at='2024-04-30T10:00:00', passengers=[{}, {}], total_baggages=3)


def reasons(name, arguments, statuses=None, users=None, res=None):
    return policy.reasons(dict(name=name,arguments=arguments),res or {'A':(ORDER,2)},users or {},statuses or {},CLOCK)


class Contracts(unittest.TestCase):
    def test_cabin_only_and_itinerary_are_different(self):
        args = dict(reservation_id='A',cabin='business',flights=LEGS)
        self.assertEqual(reasons('update_reservation_flights',args),{})
        args['flights'] = [dict(flight_number='F2',date='2024-05-16')]
        self.assertIn('itinerary',reasons('update_reservation_flights',args))

    def test_passengers_and_bags(self):
        self.assertIn('party',reasons('update_reservation_passengers',dict(reservation_id='A',passengers=[{}])))
        self.assertIn('baggage',reasons('update_reservation_baggages',dict(reservation_id='A',total_baggages=2)))
        self.assertFalse(reasons('update_reservation_baggages',dict(reservation_id='B',total_baggages=1)))

    def test_flight_status_must_be_observed_on_exact_day(self):
        args = dict(reservation_id='A')
        self.assertFalse(reasons('cancel_reservation',args))
        self.assertFalse(reasons('cancel_reservation',args,{('F1','2024-05-17'):('landed',3)}))
        self.assertIn('departure',reasons('cancel_reservation',args,{('F1','2024-05-16'):('landed',3)}))
        self.assertIn('eligibility',reasons('cancel_reservation',args,{('F1','2024-05-16'):('available',3)}))
        self.assertFalse(reasons('cancel_reservation',args,{('F1','2024-05-16'):('cancelled',3)}))

    def test_compensation_requires_one_observed_order(self):
        args = dict(user_id='u')
        user = {'u':({'membership':'regular'},1)}
        self.assertIn('eligibility',reasons('send_certificate',args,users=user))
        self.assertFalse(reasons('send_certificate',args,users=user,res={'A':(ORDER,2),'B':(dict(ORDER,reservation_id='B'),3)}))
        self.assertFalse(reasons('send_certificate',args,users={'u':({'membership':'gold'},1)}))

    def test_each_action_only_sees_the_prefix(self):
        read=dict(role='assistant',tool_calls=[dict(id='r', name='get_reservation_details',arguments={'reservation_id':'A'})])
        reply=dict(role='tool',id='r',error=False,content=json.dumps(ORDER))
        write=dict(role='assistant',tool_calls=[dict(id='w',name='update_reservation_baggages',arguments={'reservation_id':'A','total_baggages':1})])
        self.assertFalse(policy.candidates([write,read,reply],CLOCK,repr)[0])
        found,_=policy.candidates([read,reply,write],CLOCK,repr)
        self.assertEqual(found[0]['evidence'],{'baggage':[1]})
        self.assertIsNone(policy.select(found,None)['without_baggage'])


if __name__ == '__main__':
    unittest.main()
