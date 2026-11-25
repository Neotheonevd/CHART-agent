"""Keep HTTPS connections per worker, with zero automatic HTTP retries.

The existing durable provider still prepares, reserves, dispatches once and
accounts for the response. This adapter only replaces urllib's close-per-call
socket handling; it neither rewrites model bodies nor resends a failed call.
"""
import threading
import urllib.error
import urllib.request

import requests
from requests.adapters import HTTPAdapter


_local = threading.local()


def _discard_session():
    """A broken transfer must not contaminate later DIFFERENT requests.

    Never retries the failed request; its durable UNKNOWN reservation remains.
    """
    session = getattr(_local, 'session', None)
    if session is not None:
        try:
            session.close()
        finally:
            delattr(_local, 'session')


def _session():
    if not hasattr(_local,'session'):
        session=requests.Session()
        session.mount('https://',HTTPAdapter(max_retries=0,pool_connections=2,pool_maxsize=2))
        _local.session=session
    return _local.session


class _Response:
    def __init__(self,response):
        self.response=response
        self.status=response.status_code
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.response.close()
    def read(self):
        try:
            return self.response.content
        except requests.RequestException as exc:
            _discard_session()
            raise urllib.error.URLError(exc) from None


def urlopen(request,timeout):
    if not isinstance(request,urllib.request.Request):
        raise ValueError('Explicit Request is required by the pooled adapter')
    try:
        response=_session().request(request.get_method(),request.full_url,
            data=request.data,headers=dict(request.header_items()),
            timeout=timeout,allow_redirects=False)
        if not 200<=response.status_code<300:
            code=response.status_code
            response.close()
            raise urllib.error.HTTPError(request.full_url,code,'HTTP request failed',None,None)
        return _Response(response)
    except requests.RequestException as exc:
        _discard_session()
        raise urllib.error.URLError(exc) from None


def install():
    urllib.request.urlopen=urlopen
