"""Synthetic counterexamples for the one-time write decision, independent of task scores."""
import json
import unittest

from scope import ADDRESS, ITEMS, pending, train_transitions


def message(role, content=None, **kwargs):
    return dict(role=role, content=content, **kwargs)


def tool(name, order, token="r", **kwargs):
    return dict(name=name, id=token, arguments=dict(order_id=order, **kwargs))


def receipt(call, record):
    return [message("assistant", tool_calls=[call]), message("tool", json.dumps(record), id=call["id"])]


class ShippingRequests(unittest.TestCase):
    def setUp(self):
        self.address = dict(address1="Alpha", city="Example", zip="12345")
        self.laptop = dict(order_id="#W1", user_id="synthetic", status="pending", items=[dict(name="Laptop")], address=self.address)
        self.watch = dict(self.laptop, order_id="#W2", items=[dict(name="Wristwatch")])
        self.one = receipt(tool("get_order_details", "#W1"), self.laptop)
        self.two = self.one + receipt(tool("get_order_details", "#W2", "watch"), self.watch)
        self.proposal = message("assistant", tool_calls=[tool(ITEMS, "#W1")])

    def test_specific_order_and_products(self):
        self.assertTrue(pending(self.two + [message("user", "For the laptop, I want it sent to my new address. For the wristwatch, keep the item.")], self.proposal))
        self.assertFalse(pending(self.two + [message("user", "Please change the shipping address for the wristwatch.")], self.proposal))
        self.assertFalse(pending(self.one + [message("user", "Change the shipping address of #W999 please.")], self.proposal))

    def test_group_or_ambiguity(self):
        self.assertFalse(pending(self.two + [message("user", "Change the shipping address please.")], self.proposal))
        self.assertTrue(pending(self.two + [message("user", "Please change the shipping address for both orders.")], self.proposal))
        shared = self.one + receipt(tool("get_order_details", "#W2", "other"), dict(self.watch, items=[dict(name="Laptop")]))
        self.assertFalse(pending(shared + [message("user", "For the laptop, change the shipping address.")], self.proposal))

    def test_confirmation_requires_customer_request(self):
        plan = [message("assistant", "For #W1, change the shipping address and the item?"), message("user", "Yes.")]
        self.assertFalse(pending(self.two + plan, self.proposal))
        req = [message("user", "I want to change the shipping address.")]
        hit = pending(self.two + req + plan, self.proposal)
        self.assertEqual(hit[0]["basis"], "confirmed_order_plan")
        self.assertFalse(pending(self.two + req + plan[:1], self.proposal))

    def test_withdrawal_profile_and_information(self):
        request = message("user", "For the laptop, change its address please.")
        self.assertFalse(pending(self.one + [request, message("user", "Keep the original shipping address for the laptop.")], self.proposal))
        self.assertFalse(pending(self.one + [message("user", "Update my default shipping address.")], self.proposal))
        self.assertFalse(pending(self.one + [message("user", "Please tell me the current shipping address for the laptop.")], self.proposal))
        self.assertFalse(pending(self.one + [message("user", "Please change the email address for the laptop.")], self.proposal))

    def test_address_already_done_or_order_closed(self):
        req = message("user", "For the laptop, change the shipping address please.")
        call = tool(ADDRESS, "#W1", "write", **self.address)
        self.assertFalse(pending(self.one + [req] + receipt(call, self.laptop), self.proposal))
        self.assertTrue(pending(self.one + [req] + [message("assistant", tool_calls=[call]), message("tool", "error", id="write", error=True)], self.proposal))
        closed = receipt(tool("get_order_details", "#W1"), dict(self.laptop, status="pending (items modified)"))
        self.assertFalse(pending(closed + [req], self.proposal))
        profile = dict(user_id="synthetic", address=self.address)
        lookup = dict(name="get_user_details", id="p", arguments={"user_id": "synthetic"})
        self.assertFalse(pending(self.one + receipt(lookup, profile) + [message("user", "For my laptop, please ship it to my default address.")], self.proposal))

    def test_unrelated_proposal_and_delayed_disclosure(self):
        self.assertFalse(pending(self.one, self.proposal))
        mentioned = self.one + [message("user", "Change the shipping address for #W1 please.")]
        self.assertFalse(pending(mentioned, message("assistant", tool_calls=[tool("get_order_details", "#W1")])))
        self.assertTrue(pending(mentioned, self.proposal))
        self.assertFalse(train_transitions([dict(kind="transition", action=ITEMS, eligible=False, fact=["pending", "closed"], sources=[{"case": "x"}])]))


if __name__ == "__main__":
    unittest.main()
