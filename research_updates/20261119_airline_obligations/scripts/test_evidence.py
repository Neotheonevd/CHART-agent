import json
import unittest
from evidence import detect, slim


def message(role,content="",**kwargs):
    return slim(dict(role=role,content=content,**kwargs))


def call(name, key, **kwargs):
    return message("assistant",tool_calls=[dict(id=key,name=name,arguments=kwargs)])


def returned(key, value, error=False):
    return message("tool", value if isinstance(value,str) else json.dumps(value), id=key,error=error)


class EvidenceChecks(unittest.TestCase):
    def test_consent_requires_specific_offer_and_unfinished_write(self):
        end = call("transfer_to_human_agents","handoff")
        history = [message("assistant","Would you like me to proceed with cancelling this reservation?"),message("user","Yes, please cancel it.")]
        self.assertEqual(detect(history,end)["authorization"]["operations"], ["cancel_reservation"])
        self.assertFalse(detect([*history,message("user","Don't cancel it.")],end))
        self.assertFalse(detect([*history,call("cancel_reservation","c",reservation_id="ABC123"),returned("c",{"status":"cancelled"})],end))
        self.assertIn("authorization",detect([*history,call("cancel_reservation","c",reservation_id="ABC123"),returned("c","error",True)],end))
        self.assertFalse(detect([message("user","Yes, please cancel it.")],end))

    def test_read_debt_requires_real_booking_and_specific_flight_date(self):
        starting = [message("user","My flight was delayed. Please check my refund."),
                    call("get_reservation_details","read",reservation_id="ABC123"),
                    returned("read",{"reservation_id":"ABC123","flights":[{"flight_number":"HAT1","date":"2024-05-01"}]})]
        end = message("assistant","I need the flight number and date to verify that delay.")
        self.assertEqual(detect(starting,end)["status"]["unchecked"], [dict(flight_number="HAT1",date="2024-05-01")])
        wrong_date = [*starting,call("get_flight_status","s",flight_number="HAT1",date="2024-05-02"),returned("s","delayed")]
        self.assertIn("status",detect(wrong_date,end))
        self.assertFalse(detect([*starting,call("get_flight_status","s",flight_number="HAT1",date="2024-05-01"),returned("s","on time")],end))
        self.assertFalse(detect([starting[0],starting[1],returned("read",{"reservation_id":"DIFFERENT","flights":[]})],end))
        self.assertFalse(detect(starting,call("get_flight_status","p",flight_number="HAT1",date="2024-05-01")))


if __name__ == "__main__":
    unittest.main()
