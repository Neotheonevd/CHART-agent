import json
from pathlib import Path
import sys
import unittest
from urllib.parse import quote_plus

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import browser_responsibility as nav, material_provenance as material


def message(role,content):
    return dict(role=role,content=content)


def ledger(instruction,blocked=False):
    reason="The previous page was unrelated to the required catalog." if blocked else "The requested catalog was found."
    return nav.tr.LEDGER+json.dumps({"next_speaker":{"answer":"WebSurfer"},"instruction_or_question":{"answer":instruction},
        "is_request_satisfied":{"answer":False,"reason":reason},"is_in_loop":{"answer":blocked,"reason":reason},
        "is_progress_being_made":{"answer":not blocked,"reason":reason}})


def search(arg):
    return f"I typed '{arg}' into the browser search bar.\n\nHere is a screenshot of [{arg} - Search](https://browser.invalid/search?q={quote_plus(arg)})."


def run_history(instruction,arg):
    return [message(nav.tr.THOUGHT,ledger(instruction)),message("Orchestrator (-> WebSurfer)",instruction),
            message("WebSurfer",search(arg)),message(nav.tr.THOUGHT,ledger("Find the next result.",True))]


def program_history(code,out,conclusion,question="Consult the published data for the tower count."):
    return dict(question=question,history=[message("Analyst","I wrote the calculation.\n\x60\x60\x60python\n"+code+"\n\x60\x60\x60"),
        message("Computer_terminal","exitcode: 0 (execution succeeded)\nCode output:\n"+out),message("Verifier",conclusion)])


class BrowserRequirementsTests(unittest.TestCase):
    def test_reported_command_and_destination_are_separate_physical_spans(self):
        text=search("city catalog 2006")
        page=nav.parse_page(text)
        self.assertTrue(page.echoed_search)
        for span,value in ((page.action_span,page.argument),(page.title_span,page.title),(page.url_span,page.url)):
            self.assertEqual(text[slice(*span)],value)
        self.assertIsNone(nav.parse_page("Someone wrote:\n"+text))
        self.assertFalse(nav.parse_page(text.replace("q=city","q=other")).echoed_search)

    def test_identical_incorrect_query_changes_owner_when_the_original_directive_changes(self):
        question="Find the city catalog from 2006."
        for expected,order in (("worker",2006),("planner",2013)):
            h=run_history(f"Find the city catalog {order}.","city catalog 2013")
            attempts=nav.attempts(h)
            items,_=nav.direct_evidence(h,question,attempts)
            self.assertEqual(len(items),1)
            self.assertEqual(items[0]["proof"]["side"],expected)
            self.assertEqual(items[0]["step"],2 if expected=="worker" else 1)
            self.assertEqual(h[items[0]["step"]]["content"][slice(*items[0]["evidence_span"])],"2013")

    def test_external_redirect_is_not_assigned_to_intended_click(self):
        h=run_history("Open catalog.example.org now.","catalog.example.org")
        h[2]["content"]="I clicked 'catalog.example.org'.\n\nHere is a screenshot of [Other site](https://elsewhere.invalid/catalog)."
        attempts=nav.attempts(h)
        selected,meta=nav.direct_evidence(h,"Use catalog.example.org.",attempts)
        self.assertFalse(selected)
        self.assertEqual(meta[0]["side"],"after_action")

    def test_a_subsequent_confirmed_correction_vetoes_the_earlier_scope(self):
        q="Find the city catalog 2006."
        bad=run_history(q,"city catalog 2013")
        good=run_history(q,"city catalog 2006")
        good[-1]=message(nav.tr.THOUGHT,ledger("Now read the city catalog.",False))
        # The same new ledger assesses the first reply and authorizes the corrected dispatch.
        bad[-1]=message(nav.tr.THOUGHT,ledger(q,True))
        h=bad+good[1:]
        proof=nav.trace(dict(history=h,question=q),{"reason":"The search covered an incorrect year.","agent":"WebSurfer"})
        self.assertEqual(proof["direct"][0]["repair_step"],5)
        current=dict(agent="WebSurfer",step=5)
        self.assertIsNone(nav.choose(proof,current,current,"full"))
        self.assertEqual(nav.choose(proof,current,current,"no_repair_check")["step"],2)

    def test_multiple_years_missing_field_or_negative_reference_do_not_create_conflict(self):
        self.assertNotIn("year",nav.slots("Compare the catalog for 2008 and 2011."))
        self.assertEqual(nav.slots("Use 2012 instead of 2013.")["year"][0],"2012")
        ep=nav.attempts(run_history("Read the city catalog","city catalog 2011"))[0]
        self.assertFalse(nav.flow("Read the city catalog 2010.",ep))


class MaterialTests(unittest.TestCase):
    def test_output_has_a_source_and_a_later_independent_receiver(self):
        public=program_history("# hypothetical dataset\ncounts = [20, 27]\nprint(sum(counts))","47\n","The published result is 47.")
        proof=material.trace(public,{"reason":"It fabricated 47 from hypothetical data."})
        chosen=material.choose(proof,{"agent":"Verifier","step":2},"full")
        self.assertEqual((chosen["agent"],chosen["step"]),("Analyst",0))
        self.assertEqual(public["history"][0]["content"][slice(*chosen["root_span"])],"[20, 27]")
        self.assertEqual(public["history"][2]["content"][slice(*chosen["terminal_value_spans"][0]["span"])],"47")

    def test_external_or_overwritten_data_do_not_become_constructed_results(self):
        for code in ("counts = [20,27]\ncounts = read_csv('data.csv')\nprint(sum(counts))",
                     "counts=[20,27]\nalias=counts\ncounts.append(read_csv('data.csv'))\nprint(sum(alias))",
                     "counts=[20,27]\nprint(sum(counts), file=log)"):
            p=program_history(code,"47","The result is 47.")
            self.assertFalse(material.trace(p,{"reason":"It fabricated the result."})["candidates"])

    def test_task_inputs_and_superseded_values_abstain(self):
        code="# synthetic data\ncounts=[20,27]\nprint(sum(counts))"
        task=program_history(code,"47","The value is 47.","Given 20 and 27, find their sum.")
        self.assertFalse(material.trace(task,{"reason":"It fabricated the data."})["candidates"])
        changed=program_history(code,"47","The verified published result is 65.")
        proof=material.trace(changed,{"reason":"It fabricated data."})
        self.assertIsNone(material.choose(proof,dict(agent="Analyst",step=2),"full"))
        self.assertIsNotNone(material.choose(proof,dict(agent="Analyst",step=2),"without_outcome_check"))

    def test_utf8_column_and_print_assignment_use_original_character_offsets(self):
        p=program_history("# simulated data\n助数=[20,27]\nprint(sum(助数))","47","The recorded result is 47.")
        row=material.trace(p,{"reason":"hypothetical data"})["candidates"][0]
        text=p["history"][0]["content"]
        self.assertEqual(text[slice(*row["print_span"])],"print(sum(助数))")
        self.assertEqual(text[slice(*row["root_span"])],"[20,27]")


if __name__=="__main__":
    unittest.main()
