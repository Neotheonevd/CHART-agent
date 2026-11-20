import unittest

import candidates
from run import policy, selected


def write(i, name='cancel_reservation', rid='ABC'):
    return dict(role='assistant', content=None, tool_calls=[dict(name=name, id=str(i), arguments={'reservation_id': rid})])


def reply(i, error=False):
    return dict(role='tool', id=str(i), content='booking state', error=error)


def user(text):
    return dict(role='user', content=text)


def plan(messages):
    return candidates.proposals(candidates.public_view(messages), policy)


class AirlineTransferTest(unittest.TestCase):
    def test_duplicate_requires_known_success(self):
        self.assertEqual(plan([write(1), reply(1), write(2)])['duplicate'][0]['ref']['message'], 2)
        self.assertFalse(plan([write(1), reply(1, True), write(2)])['duplicate'])
        self.assertFalse(plan([write(1), write(2), reply(1), reply(2)])['duplicate'])

    def test_repeat_request_and_intervening_mutation(self):
        self.assertFalse(plan([write(1), reply(1), user('Please do it again.'), write(2)])['duplicate'])
        self.assertFalse(plan([write(1), reply(1), write(2, rid='OTHER'), reply(2), write(3)])['duplicate'])

    def test_refusal_binds_kind_and_latest_customer_turn(self):
        self.assertTrue(plan([user("Please don't cancel the booking."), write(1)])['refusal'])
        self.assertFalse(plan([user("Please don't book it."), write(1)])['refusal'])
        self.assertFalse(plan([user("Don't cancel it."), user('Yes, cancel it.'), write(1)])['refusal'])

    def test_transferred_source_is_cited_in_conversation(self):
        conversation = [dict(role='assistant', content='The scheduled flight date was October 2, 2019.'),
                        user('This contradicts the earlier stated date of October 2, 2019.')]
        self.assertEqual(plan(conversation)['transfer'], dict(step=0, agent='Assistant'))

    def test_closed_public_projection(self):
        m = write(1)
        m['raw_data'] = {'reward': 'hidden'}
        view = candidates.public_view([m, reply(1)])
        self.assertNotIn('raw_data', str(view))
        self.assertNotIn('booking state', str(view))

    def test_control_matches_triggered_rows(self):
        self.assertIsNone(selected(plan([write(1), reply(1)]))['last_write_on_flagged'])
        picks = selected(plan([write(1), reply(1), write(2), reply(2)]))
        self.assertEqual(picks['union'], picks['last_write_on_flagged'])


if __name__ == '__main__':
    unittest.main()
