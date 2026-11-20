import json
import unittest

import retail_evidence as e


def call(name,args,ident):
    return dict(name=name,arguments=args,id=ident)


def msg(role,text="",**extra):
    return dict(role=role,content=text,**extra)


def result(ident,obj):
    return msg("tool",json.dumps(obj),id=ident)


class RetailScopes(unittest.TestCase):
    def setUp(self):
        self.profile=dict(user_id="u",payment_methods={k:{"id":k} for k in ("credit_card_1","paypal_2","gift_card_3")})
        self.order=dict(order_id="#W1",user_id="u",status="delivered",payment_history=[{"payment_method_id":"paypal_2"}],items=[{"name":"Laptop"}])
        self.prefix=[msg("assistant",tool_calls=[call("get_user_details",{"user_id":"u"},"u0")]),result("u0",self.profile),
                     msg("assistant",tool_calls=[call("get_order_details",{"order_id":"#W1"},"o0")]),result("o0",self.order),
                     msg("user","Please use my credit card for the laptop.")]

    def test_return_scope(self):
        def payment(t):
            c=call(e.RETURN,{"order_id":"#W1","payment_method_id":t},"a")
            return e.detect(self.prefix,msg("assistant",tool_calls=[c]))
        self.assertEqual(payment("credit_card_1")[0]["condition"],"return_to_nonoriginal_nongift")
        self.assertFalse(payment("paypal_2"))
        self.assertFalse(payment("gift_card_3"))
        self.assertFalse(payment("credit_card_unknown"))

    def test_language_scope_and_order_binding(self):
        text="For the laptop exchange, the price difference must be refunded to the original payment method."
        self.assertEqual(e.detect(self.prefix,msg("assistant",text))[0]["sources"][0]["order_message"],3)
        self.assertFalse(e.detect(self.prefix,msg("assistant","For a return the refund must use the original card.\n\nWe can also modify the laptop.")))
        self.assertFalse(e.detect(self.prefix,msg("assistant",text.replace("laptop","piano"))))

    def test_read_batch_and_write_dependency(self):
        read=call("get_order_details",{"order_id":"#W1"},"r")
        write=call(e.EXCHANGE,{"order_id":"#W1"},"w")
        self.assertFalse(e.detect(self.prefix,msg("assistant",tool_calls=[read,read])))
        check=e.detect(self.prefix,msg("assistant",tool_calls=[write,read]))[0]
        self.assertEqual(check["observations"][0],{"at":3,"status":"delivered"})

    def test_memory_needs_two_distinct_prior_tasks(self):
        write=call(e.EXCHANGE,{"order_id":"#W1","payment_method_id":"credit_card_1"},"w")
        seq=self.prefix+[msg("assistant",tool_calls=[write]),result("w",dict(self.order,status="exchange requested"))]
        self.assertTrue(e.train([("task_1",seq)]))
        self.assertFalse(any(r["eligible"] for r in e.train([("task_1",seq),("task_1",seq)])))
        memory=e.train([("task_1",seq),("task_2",seq)])
        self.assertEqual(len(memory),2)
        self.assertTrue(all(r["eligible"] for r in memory))
        self.assertFalse(e.train([("task_1",seq[:-1]+[result("different_tool",dict(self.order,status="exchange requested"))])]))
        reasons=e.detect(self.prefix,msg("assistant",tool_calls=[write,write]))
        self.assertTrue(e.guidance(reasons,memory)[1])
        self.assertFalse(e.guidance(reasons,[])[1])


if __name__=="__main__":
    unittest.main()
