import json
import unittest
from city_evidence import ADDRESS, ITEMS, city_names, conflicts, same_city


def receipt(name,args,record,token):
    return [dict(role="assistant",content="",tool_calls=[dict(id=token,name=name,arguments=args)]),
            dict(role="tool",id=token,content=json.dumps(record))]


def start(place="Oak Ridge"):
    profile=dict(user_id="u1",address={"city":place},payment_methods={})
    order=dict(user_id="u1",order_id="#W123",address={"city":place},items=[],status="pending")
    return receipt("get_user_details",{"user_id":"u1"},profile,"u")+receipt(
        "get_order_details",{"order_id":"#W123"},order,"o")


def write(name=ITEMS,oid="#W123",**kwargs):
    return dict(tool_calls=[dict(name=name,arguments=dict(order_id=oid,**kwargs))])


class CityTests(unittest.TestCase):
    def test_contrary_records_and_scope(self):
        text="Please send this to my River Bend address, the one already in my profile."
        user=dict(role="user",content=text)
        self.assertEqual(city_names(text),["River Bend"])
        row=conflicts(start()+[user],write())[0]
        self.assertEqual((row["customer_at"],row["profile_at"],row["order_at"]),(4,1,3))
        self.assertFalse(conflicts(start("River Bend")+[user],write()))
        self.assertFalse(conflicts(start()+[dict(role="assistant",content=text)],write()))
        self.assertFalse(conflicts(start()+[dict(role="user",content=text.replace("already in my profile","near the station"))],write()))
        self.assertFalse(conflicts(start()+[user],write(oid="#W456")))
        self.assertFalse(conflicts(start()+[user],write(ADDRESS,city="River Bend")))
        self.assertFalse(conflicts(start()+[user,dict(role="user",content="Please leave the shipping address unchanged.")],write()))
        self.assertTrue(same_city("RB","River Bend"))
        self.assertTrue(same_city("RBC","River Bend"))
        self.assertFalse(same_city("River Bank","River Bend"))

    def test_latest_receipt_and_ambiguous_destinations(self):
        user=dict(role="user",content="Please use my River Bend address on file.")
        later=receipt("modify_user_address",{"user_id":"u1","city":"River Bend"},
                      dict(user_id="u1",address={"city":"River Bend"}),"m")
        self.assertFalse(conflicts(start()+[user]+later,write()))
        self.assertFalse(conflicts(start()+[dict(role="user",content="Use my Oak Ridge address or my River Bend address on file.")],write()))
        self.assertFalse(conflicts(start()+[dict(role="user",content="Use my Shipping address on file.")],write()))


if __name__=="__main__":
    unittest.main()
