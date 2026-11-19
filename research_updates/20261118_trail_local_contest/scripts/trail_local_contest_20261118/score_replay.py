"""Normalize only accepted-pair audit tuples to their on-disk JSON representation."""

import argparse
from pathlib import Path
import socket
from unittest.mock import patch

import open_trial as trial


def run(out):
    p = trial.verify(out)
    sealed = trial.load(out/"PREDICTIONS_FROZEN.json")
    assert trial.sha(out/"PREDICTIONS.json") == sealed["predictions"]
    saved = trial.load(out/"PREDICTIONS.json")
    predict = trial.predict

    def replay(directory, row):
        result = predict(directory,row)
        for arm in result.values():
            for accepted in arm["activity"]["accepted"]:
                location, category = accepted["pair"]
                assert isinstance(accepted["pair"],tuple) and isinstance(location,str) and isinstance(category,str)
                accepted["pair"] = [location,category]
        return result

    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline scoring")):
        for row in p["cases"]:
            assert replay(out,row) == saved[row["case"]]
        amendment = dict(runner_sha256=trial.sha(Path(__file__)), original_code=trial.sources(),
                         original_prediction_sha256=sealed["predictions"],original_protocol_sha256=sealed["protocol"],
                         cases_checked=p["n"],arm_records_checked=p["n"]*len(p["arms"]),
                         scope="Compare the two-string accepted-pair tuple in audit metadata to its on-disk JSON list. Every original prediction, citation, raw model response, usage count, and official scorer is preserved. No provider request.")
        path = out/"SCORING_AMENDMENT.json"
        if path.exists():
            assert trial.load(path) == amendment
        else:
            assert not (out/"SCORES.json").exists()
            trial.save(path,amendment)
        with patch.object(trial,"predict",replay):
            trial.score(out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",choices=trial.RUNS,default="disjoint")
    run(trial.RUNS[parser.parse_args().fold])
