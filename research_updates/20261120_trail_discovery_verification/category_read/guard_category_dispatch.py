"""Check provider availability and stop batch dispatch on a shared provider failure."""
import argparse
import json
import os
from pathlib import Path
from threading import Condition
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from unittest.mock import patch

import run_category_read as trial


class ProviderUnavailable(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def available():
    request = Request("https://api.deepseek.com/user/balance",
                      headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]})
    try:
        with build_opener(NoRedirect()).open(request, timeout=20) as response:
            ready = json.load(response)["is_available"]
    except HTTPError as exc:
        raise ProviderUnavailable(f"DeepSeek balance check returned HTTP {exc.code}") from None
    except (URLError, TimeoutError, TypeError, ValueError, KeyError):
        raise ProviderUnavailable("DeepSeek balance check could not establish account availability") from None
    if type(ready) is not bool:
        raise ProviderUnavailable("DeepSeek balance check returned an unexpected result")
    return ready


def http_status(directory):
    files = list((directory / "slot_00").glob("attempt_*/api.json"))
    if len(files) == 1:
        rows = trial.io.read(files[0])["receipts"]
        if len(rows) == 1:
            return rows[0].get("http_status")
    return None


class DispatchGate:
    def __init__(self, dispatch, read_http_status=http_status):
        self.dispatch = dispatch
        self.status = read_http_status
        self.condition = Condition()
        self.opening = False
        self.started_successfully = False
        self.blocked = None

    def trip(self, detail):
        self.blocked = self.blocked or detail
        self.condition.notify_all()

    def __call__(self, mode, box, payload, remaining):
        if mode == "replay":
            return self.dispatch(mode, box, payload, remaining)
        assert mode == "live"
        with self.condition:
            self.condition.wait_for(lambda: self.blocked or not self.opening or self.started_successfully)
            if self.blocked:
                raise ProviderUnavailable(self.blocked)
            starting = not self.started_successfully
            if starting:
                self.opening = True
        try:
            raw, meter = self.dispatch(mode, box, payload, remaining)
            code = self.status(box) if meter["status"] != "complete" else None
        except BaseException:
            with self.condition:
                self.trip("DeepSeek batch stopped after the transport raised")
            raise
        with self.condition:
            if code in (401, 402, 403, 429) or (starting and meter["status"] != "complete"):
                self.trip(f"DeepSeek batch stopped after HTTP {code}" if code is not None
                          else "DeepSeek opening request has no complete receipt")
                raise ProviderUnavailable(self.blocked)
            if starting:
                self.started_successfully = True
                self.opening = False
                self.condition.notify_all()
        return raw, meter


def run(dest, workers, usd_cap):
    source_api = trial.io.enable_wire
    def guarded_api(live):
        api = source_api(live)
        if not live:
            return api
        if not available():
            raise ProviderUnavailable("DeepSeek reports that the account cannot make API calls")
        return SimpleNamespace(p=api.p, s=api.s, completion=api.completion, dispatch=DispatchGate(api.dispatch))

    with patch.object(trial.io, "enable_wire", guarded_api):
        trial.run(dest, True, workers, usd_cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "live"))
    parser.add_argument("--dest", type=Path, default=trial.OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--usd-cap", type=float)
    args = parser.parse_args()
    if args.action == "status":
        trial.io.enable_wire(True)
        print(json.dumps({"is_available": available()}))
    else:
        run(args.dest.resolve(), args.workers, args.usd_cap)
