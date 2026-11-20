"""Extend exact-body lookup with both physically recorded proposal contracts and their descendants."""
from pathlib import Path
import proposal_entry as p
from archive_exchange import Sources


ROOT=p.b.B.ARCHIVE/"runs/who_proposer_context184_20261117_01"


class ProposalSources(Sources):
    def __init__(self):
        super().__init__()
        prior=p.b.load(ROOT/"OFFLINE_AUDIT.json")
        assert prior["passed"] and prior["n"]==184 and prior["unknown"]==0
        assert prior["protocol_sha256"]==p.b.sha(ROOT/"PROTOCOL.json")
        assert prior["predictions_sha256"]==p.b.sha(ROOT/"PREDICTIONS.json")
        protocol=p.b.load(ROOT/"PROTOCOL.json")
        origin_source=next(v for k,v in protocol["code"].items() if k.replace("\\","/").endswith("who_proposal_context_20261117/context.py"))
        assert p.b.sha(p.HERE/"original_windows.py")==origin_source
        checked=set()
        for row in prior["requests"].values():
            path=Path(row["origin"]).resolve()
            if not path.is_relative_to(p.b.B.ARCHIVE.resolve()/"runs"):
                raise ValueError("Unexpected source journal")
            ledger=p.b.load(path/"api.json")
            receipt,=ledger["receipts"]
            if (ledger["calls"]!=1 or ledger["unknown_reserved_tokens"] or ledger["blocked_unknown"] or
                    receipt["status"]!="COMPLETE" or receipt.get("budget_overrun") or receipt["http_status"]!=200 or
                    receipt["dry_run"] or receipt["automatic_retry"] or receipt["request_hash"]!=row["request_hash"] or
                    ledger["used_tokens"]!=row["tokens"] or receipt["usage"]["total_tokens"]!=row["tokens"]):
                raise ValueError("Ineligible physical proposal transaction")
            found=self.index[receipt["request_hash"]]
            prior_path=found.get(receipt["response_sha256"])
            if prior_path is not None and prior_path[0]!=path:
                other=prior_path[1]
                assert other["response_id"]==receipt["response_id"] and other["usage"]==receipt["usage"]
            found[receipt["response_sha256"]]=(path,receipt)
            checked.add(path)
        self.additional_lines=len(prior["requests"])
        self.proposal_journals=len(checked)
