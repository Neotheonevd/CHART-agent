import json
import unittest
from legacy_public_adapter import public_case


def record():
    payload = {"task": "Find the mistaken calculation", "gold_agent": "secret",
               "reference_task_answer": "secret", "candidates": [{"claim": "secret"}],
               "event_cards": [{"step": 3, "recorded_speaker": "worker",
                                "explanations": [{"claim": "secret"}],
                                "source_windows": [{"content": "used 2+2=5", "offset": 0}]}]}
    return {"case": "opaque-id", "request": {"messages": [{"role": "user", "content": json.dumps(payload)}]}}


class PublicAdapterTests(unittest.TestCase):
    def test_source_projection_drops_answers_and_explanations(self):
        projected = public_case(record())
        self.assertNotIn("secret", json.dumps(projected))
        self.assertEqual(3, projected["source_windows"][0]["step"])
        self.assertFalse(projected["metadata"]["direct_comparison_to_old_76_73_valid"])

    def test_duplicate_source_is_not_independent_evidence(self):
        value = record()
        payload = json.loads(value["request"]["messages"][0]["content"])
        payload["event_cards"].append(payload["event_cards"][0].copy())
        value["request"]["messages"][0]["content"] = json.dumps(payload)
        self.assertEqual(1, len(public_case(value)["source_windows"]))

    def test_invalid_step_does_not_silently_change_coordinates(self):
        value = record()
        payload = json.loads(value["request"]["messages"][0]["content"])
        payload["event_cards"][0]["step"] = True
        value["request"]["messages"][0]["content"] = json.dumps(payload)
        with self.assertRaises(ValueError):
            public_case(value)


if __name__ == "__main__":
    unittest.main()
