import copy
from pathlib import Path
import statistics
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import arithmetic_evidence as ar
from draft_rsi import result_origins as policy


def msg(who, text):
    return {"role":who,"content":text}


def code(who, body, introduction="", output="", status=0):
    fence=chr(96)*3
    return [msg(who,introduction+"\n"+fence+"python\n"+body+"\n"+fence),
            msg("Computer_terminal",f"exitcode: {status} (execution recorded)\nCode output:\n"+output)]


def dataset(history,question="Using the published records, report the reading."):
    return dict(question=question,history=history)


def infer(public, current, arm="full"):
    seed=dict(reason="The analyst fabricated the data used in the calculation.")
    proof=policy.trace(public,seed)
    return policy.choose(proof,public["history"],current,arm),proof


class ArithmeticTests(unittest.TestCase):
    def test_bound_numeric_operators_and_perturbations(self):
        vectors=[12,15,23,40]
        source="from statistics import stdev as sd\nimport numpy as np\nv=[12,15,23,40]\nprint(f'{sd(v):.3f}')\nprint(f'{np.std(v,ddof=0):.3f}')"
        output=f"{statistics.stdev(vectors):.3f}\n{statistics.pstdev(vectors):.3f}"
        results=ar.verify(source,output)
        self.assertEqual(len(results),2)
        for r in results:
            span,values,index=r["roots"][0]
            self.assertEqual(source[slice(*span)],"[12,15,23,40]")
            self.assertIn(index, (0,3))
            self.assertEqual(tuple(vectors),values)
            self.assertEqual(output[slice(*r["value_span"])],r["value"])
        self.assertFalse(ar.verify(source,output.replace(output[:2],"99",1)))

    def test_unsupported_bindings_and_observationally_constant_outputs(self):
        for source,output in (
            ("v=[12,15]\nprint(sum(v)-sum(v))","0"),
            ("v=[12,15]\nimport other as np\nprint(np.mean(v))","13.5"),
            ("v=[12,15]\nu=v\nu.append(20)\nprint(sum(v))","47"),
            ("v=[12,15]\nv=read('unavailable')\nprint(sum(v))","27"),
            ("v=[12,15]\nprint(sum(v),file=output)","27"),
            ("v=[12,15]\nprint(sum(v))","27\nUnexpected second line")):
            self.assertFalse(ar.verify(source,output),source)

    def test_origin_moves_when_the_calculator_received_the_literal_values(self):
        run=code("Calculator","v=[20,27,38]\nprint(sum(v))",output="85")
        h=[msg("Collector","I supplied hypothetical readings of 20, 27 and 38."),*run,msg("Verifier","85")]
        current=dict(agent="Verifier",step=3)
        choice,proof=infer(dataset(h),current)
        self.assertEqual((choice["agent"],choice["step"]),("Collector",0))
        self.assertEqual(proof["paths"][0]["final_step"],3)
        other,_=infer(dataset(h),current,"credit_calculation")
        self.assertEqual((other["agent"],other["step"]),("Calculator",1))
        self.assertIsNone(infer(dataset(h,"Given 20, 27 and 38, add them."),current)[0])
        self.assertIsNone(infer(dataset([*h[:-1],msg("Verifier","The incorrect value was 85. The verified answer is 92.")]),current)[0])


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.create="import pandas as pd\nd={'price':[310,470,590],'day':[12,13,14]}\nt=pd.DataFrame(d)\nt.to_csv('case.csv',index=False)"
        self.read="import pandas as pd\nq='case.csv'\nt=pd.read_csv(q)\nprint('Price:',t['price'].min())"
        self.author="The following table contains simulated observations."
        self.writer=code("Collector",self.create,self.author)
        self.reader=code("Calculator",self.read,output="Price: 310")
        self.final=msg("Reviewer","The recorded answer is $310.")

    def test_cross_file_registration_and_changed_path(self):
        h=[*self.writer,*self.reader,self.final]
        current=dict(agent="Reviewer",step=4)
        choice,p=infer(dataset(h),current)
        self.assertEqual((choice["agent"],choice["step"]),("Collector",0))
        root=p["paths"][0]["roots"][0]
        for ref in (root["source"],root["writer"],root["reader"]):
            a,b=ref["span"]
            self.assertEqual(policy.tr.digest(h[ref["step"]]["content"][a:b]),ref["sha256"])
        renamed=copy.deepcopy(h)
        renamed[2]["content"]=renamed[2]["content"].replace("case.csv","archive/case.csv")
        self.assertFalse(infer(dataset(renamed),current)[1]["paths"])

    def test_readonly_external_fields_and_overwritten_files_cannot_inherit_an_old_origin(self):
        for step in (code("Other","import pandas as pd\ns=pd.read_csv('external.csv')\ns.to_csv('case.csv',index=False)"),
                     code("Other","out=open('case.csv','w')\nout.write('new content')",status=1),
                     code("Other","import pandas as pd\nt=pd.DataFrame({'price':[81,92]})\nt.to_csv('case.csv',mode='a')")):
            h=[*self.writer,*step,*self.reader,self.final]
            self.assertFalse(infer(dataset(h),dict(agent="Reviewer",step=6))[1]["paths"])
        source=self.create.replace("'day':[12,13,14]","'day':read_from_unknown()")
        read=self.read.replace("'price'","'day'")
        h=[*code("Collector",source,self.author),*code("Calculator",read,output="Price: 310"),self.final]
        self.assertFalse(infer(dataset(h),dict(agent="Reviewer",step=4))[1]["paths"])

    def test_a_failed_candidate_is_a_separate_competing_step(self):
        failed=code("Collector",self.create,self.author,"failure",status=1)
        h=[*failed,*self.writer,*self.reader,self.final]
        place=dict(agent="Collector",step=0)
        self.assertEqual(infer(dataset(h),place)[0]["step"],2)
        self.assertEqual(infer(dataset(h),place,"credit_first_attempt")[0]["step"],0)
        h=[*failed,*code("Other","f=open('case.csv','w')"),*self.writer,*self.reader,self.final]
        self.assertEqual(infer(dataset(h),place,"credit_first_attempt")[0]["step"],4)

    def test_in_memory_csv_is_distinct_from_opening_an_external_table(self):
        source="import pandas as pd\nfrom io import StringIO\ndata='price\\n400\\n580'\nt=pd.read_csv(StringIO(data))\nprint(f'Price: {t[\"price\"].min()}')"
        h=[*code("Collector",source,self.author,"Price: 400"),msg("Reviewer","The computed figure was 400.")]
        self.assertEqual(infer(dataset(h),dict(agent="Reviewer",step=2))[0]["step"],0)
        self.assertIsNone(infer(dataset(h,"Use the supplied CSV.\nprice\n400\n580"),dict(agent="Reviewer",step=2))[0])
        h[0]["content"]=h[0]["content"].replace("StringIO(data)","'actual.csv'")
        self.assertFalse(infer(dataset(h),dict(agent="Reviewer",step=2))[1]["paths"])

    def test_comparison_of_filtered_rows_uses_the_filter_field(self):
        spec="import pandas as pd\nimport numpy as np\nt=pd.DataFrame({'temp':np.random.uniform(60,100,50)})\nt.to_csv('values.csv',index=False)"
        calc="import pandas as pd\nt=pd.read_csv('values.csv')\na=t[t['temp']>92].shape[0]\nb=t.shape[0]\nr=a/b*100\nprint(f'{r:.2f}%')"
        h=[*code("Origin",spec,self.author),*code("Stats",calc,output="32.00%"),msg("Reviewer","The answer is 32 percent.")]
        got,p=infer(dataset(h),dict(agent="Reviewer",step=4))
        self.assertEqual(got["agent"],"Origin")
        self.assertEqual(p["paths"][0]["roots"][0]["kind"],"random_column")
        h[4]=msg("Reviewer","The answer is 32 records.")
        self.assertIsNone(infer(dataset(h),dict(agent="Reviewer",step=4))[0])


if __name__=="__main__":
    unittest.main()
