"""Run the bounded offline engineering checks and legacy integrity audit."""
import hashlib
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    output = root / "validation"
    output.mkdir(exist_ok=True)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(root), "test_*.py", str(root))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (output / "offline_tests.log").write_text(stream.getvalue(), encoding="utf-8")
    audit = subprocess.run([sys.executable, "-X", "utf8", str(root.parent / "audit_legacy.py")],
                           text=True, encoding="utf-8", capture_output=True, check=False)
    legacy = json.loads(audit.stdout) if audit.returncode == 0 else {"status": "failed", "error_type": "audit_failed"}
    (output / "legacy_integrity.json").write_text(json.dumps(legacy, ensure_ascii=False, indent=2), encoding="utf-8")
    sources = []
    for name in ("rsi_sources.json", "attribution_sources.json"):
        sources.extend(json.loads((root / "research" / name).read_text(encoding="utf-8"))["sources"])
    inline = (root / "research" / "inline_rsi_review.md").read_text(encoding="utf-8")
    arxiv_ids = set(re.findall(r"(?:html/|pdf/|abs/)(\d{4}\.\d{4,5})", inline))
    for source in sources:
        arxiv_ids.update(re.findall(r"(?:html/|pdf/|abs/)(\d{4}\.\d{4,5})", source.get("url", "")))
    # Recovery-Bench is reviewed from its official repository, not counted as an arXiv paper.
    source_index = {"date": "2026-11-03", "structured_records": len(sources),
                    "reviewed_arxiv_ids_including_inline": sorted(arxiv_ids),
                    "sources": sources,
                    "inline_review": "research/inline_rsi_review.md",
                    "scope": "targeted primary literature review; not an exhaustive census"}
    (output / "source_index.json").write_text(json.dumps(source_index, ensure_ascii=False, indent=2), encoding="utf-8")
    protocol = json.loads((root / "experiment_protocol.json").read_text(encoding="utf-8"))
    report = {
        "status": "offline_engineering_validation_only",
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "all_tests_passed": result.wasSuccessful(),
        "legacy_locked_files": len(legacy.get("files", [])),
        "legacy_all_match": legacy.get("all_locked_files_match", False),
        "structured_primary_sources": len(sources),
        "distinct_arxiv_papers_with_inline": len(arxiv_ids),
        "paid_calls_by_this_script": 0,
        "pilot_status": protocol["pilot"]["status"],
        "scope": "Neither mocked tests nor scripted fixtures establish actual RSI benefit. See separate real-run receipts.",
    }
    (output / "offline_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.name == "file_manifest.json":
            continue
        files[str(path.relative_to(root)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "file_manifest.json").write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if result.wasSuccessful() and report["legacy_all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
