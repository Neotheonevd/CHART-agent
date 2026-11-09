"""No network retry: discard only the broken pool for future requests."""
import urllib.request
import urllib.error
import pytest
import requests
from v28_rsi import pooled_http


def test_transport_error_is_single_attempt_and_discards_broken_session(monkeypatch):
    class Broken:
        calls = 0
        closed = False
        def request(self, *args, **kwargs):
            self.calls += 1
            raise requests.ConnectionError('offline fixture')
        def close(self): self.closed = True
    session = Broken()
    from types import SimpleNamespace
    monkeypatch.setattr(pooled_http, '_local', SimpleNamespace(session=session))
    with pytest.raises(urllib.error.URLError):
        pooled_http.urlopen(urllib.request.Request('https://offline.invalid/fixture'), 1)
    assert session.calls == 1 and session.closed
    assert not hasattr(pooled_http._local, 'session')
