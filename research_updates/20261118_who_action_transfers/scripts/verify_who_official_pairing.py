"""Exercise the collaborator-export interface on independent existing official prediction files."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile

import compare_who_official_exports as export

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_proposal_recall_20261118")))
import recall_study as trial

s=export.s


def refuses(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Expected an invalid cohort or export to be rejected")


def main():
    rows=trial.verify()
    earlier=s.ROOT/"runs/who_operation_recurrence184_20261118_01"
    assert s.load(earlier/"DONE.json")["score_sha256"]==s.sha(earlier/"SCORES.json")
    cert=export.identity(rows)
    for item in (cert+[cert[0]],cert[1:]):
        refuses(lambda:export.check_identity(cert,item))
    changed=deepcopy(cert)
    changed[0]["public_content_sha256"]="0"*64
    refuses(lambda:export.check_identity(cert,changed))
    by_group=lambda run,arm:{g:run/f"OFFICIAL_{arm}_{g}.txt" for g in export.GROUPS}
    with s.offline():
        selfcheck=export.compare(by_group(s.OUT,"retained80"),s.OUT,"retained80",cert)
        independent=export.compare(by_group(earlier,"cross79"),s.OUT,"retained80")
        same=selfcheck["groups"]["all"]["paired"]
        assert same["ties"]==184 and not same["wins"] and not same["losses"]
        assert selfcheck["public_identity"]=="supplied_and_matched" and independent["public_identity"]=="not_supplied"
        truth={v["case"]:v["arms"]["cross79"] for v in s.load(earlier/"SCORES.json")["per_case"]}
        assert all(all(r["arms"]["incoming"][k]==truth[r["case"]][k] for k in ("actor","step","joint"))
                   for r in independent["per_case"])
        parser,_=export.official.parser()
        with tempfile.TemporaryDirectory(dir=trial.OUT) as scratch:
            folder=Path(scratch)
            ag,hc=folder/"algorithm.txt",folder/"hand.txt"
            hc.write_text("Prediction for 1.json:\nAgent Name: Worker\nStep Number: 2\n",encoding="utf8")
            ag.write_text("Prediction for 1.json:\nIncomplete record\n",encoding="utf8")
            books={export.GROUPS[0]:ag,export.GROUPS[1]:hc}
            records,coverage=export.decode(parser,books,rows)
            assert records[export.GROUPS[0],"1.json"]==({},True) and records[export.GROUPS[1],"1.json"][0]
            assert coverage[export.GROUPS[0]]["unparsed"]==1 and coverage[export.GROUPS[0]]["absent"]==125
            for bad in ("Prediction for 1.json:\nPrediction for 1.json:\n",
                        "Prediction for unlisted.json:\n", "Nonempty incompatible format"):
                ag.write_text(bad,encoding="utf8")
                refuses(lambda:export.decode(parser,books,rows))
    s.save(trial.OUT/"PUBLIC_CASE_IDENTITIES.json",cert)
    s.save(trial.OUT/"PAIRING_VERIFIED.json",dict(passed=True,earlier_run=earlier.name,
        tests=["same published case predictions","independent 79/184 historical export rescored case by case",
               "repeated numeric filenames across groups","all abstentions and missing blocks stay in denominator",
               "duplicate/unknown header and incompatible format fail","mismatched identity, missing and repeated case fail"],
        cohort_file_sha256=s.sha(trial.OUT/"PUBLIC_CASE_IDENTITIES.json"),historical_reference_kind="our own frozen cross79 control",
        compared=independent["groups"]["all"],partner_prediction_files_received=False,remote_calls=0))
    print(independent["groups"]["all"])


if __name__=="__main__":
    main()
