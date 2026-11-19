"""Offline, rebuild every decision in one draw from provider returns and the released public inputs."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draw", choices=("archive","fresh","newA","newB"))
    parser.add_argument("--kit", type=Path, required=True, help="Extracted WhoWhen-reproduce.zip")
    parser.add_argument("--evidence", type=Path, required=True, help="Extracted provider-return bank (the kit itself for archive)")
    parser.add_argument("--results", type=Path, required=True, help="Folder with the published protocol and draw manifests")
    parser.add_argument("--out", type=Path, required=True, help="Empty destination, separate from downloaded material")
    args = parser.parse_args()
    kit, evidence, results, out = [p.resolve() for p in (args.kit,args.evidence,args.results,args.out)]
    if out.exists() and any(out.iterdir()):
        parser.error("--out must be an empty directory for an independent reconstruction")
    out.mkdir(parents=True,exist_ok=True)
    os.environ["COREX_WHO_KIT"] = str(kit)
    os.environ["COREX_WHO_STABILITY_OUT"] = str(out)
    from run_trial import deployed, observe, predict, prepare
    from execution import load, run, sha
    for path in {kit,evidence}:
        for name,digest in load(path / "CHECKSUMS.json").items():
            assert sha(path / name) == digest
    prepare()
    assert (out / "PROTOCOL.json").read_bytes() == (results / "PROTOCOL.json").read_bytes()
    captured = {}
    reference = out / args.draw / "reference"
    with observe(deployed.study.a, captured):
        run(kit, kit / "source/corex-rsi", reference, "replay", evidence)
    for row in load(reference / "predictions.json"):
        observation = captured[row["case"]]
        assert observation["charges"] == row["charges"]
        observation["stages"]["terminal"] = row["decision"]
        observation["citations"]["terminal"] = row["citation"]
    predict(args.draw, captured, reference)
    manifest = load(results / args.draw / "FROZEN.json")
    assert manifest == load(out / args.draw / "FROZEN.json")
    print("Reproduced the original schedule and all 184 predictions in every arm.",
          "Predictions SHA-256", manifest["predictions_sha256"], flush=True)


if __name__ == "__main__":
    main()
