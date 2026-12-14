"""Tests for GHSService — headers, paging, the DPAE path and its test flag,
error mapping. HTTP is faked at the httpx.AsyncClient seam."""

from unittest.mock import patch

import pytest

from sunset.services.ghs import GHSError, GHSService


class FakeResp:
    def __init__(self, status_code=200, json_body=None, headers=None):
        self.status_code = status_code
        self._json = json_body if json_body is not None else {}
        self.headers = headers or {}

    def json(self):
        return self._json


class FakeClient:
    def __init__(self, handler):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def request(self, method, url, headers=None, params=None, json=None):
        return self._handler(method, url, headers, params, json)


def _svc(handler, **kw):
    svc = GHSService("k", **kw)
    return svc, patch.object(GHSService, "_http_client", lambda self: FakeClient(handler))


def _rows(n, start=0):
    return [
        {"matricule": f"M{start + i}", "__meta": {"date_maj": f"s{start + i}"}}
        for i in range(n)
    ]


async def test_key_header_and_status():
    seen = {}

    def handler(method, url, headers, params, json):
        seen.update(url=url, key=headers["x-ghs-api-key"])
        return FakeResp(json_body={"status": True})

    svc, p = _svc(handler)
    with p:
        assert await svc.status() is True
    assert seen == {"url": "https://cloud.ghs.fr/api/v1/status", "key": "k"}


async def test_list_all_walks_the_pages_by_change_stamp():
    cursors = []

    def handler(method, url, headers, params, json):
        cursors.append(params["from"])
        if params["from"] == "init":
            return FakeResp(json_body={"salaries": _rows(200)})
        return FakeResp(json_body={"salaries": _rows(3, 200)})

    svc, p = _svc(handler)
    with p:
        rows = await svc.employees()
    assert len(rows) == 203 and cursors == ["init", "s199"]


async def test_find_employees_sends_only_given_filters():
    seen = {}

    def handler(method, url, headers, params, json):
        seen.update(params)
        return FakeResp(json_body={"salaries": _rows(1)})

    svc, p = _svc(handler)
    with p:
        await svc.find_employees(last_name="Test")
    assert seen == {"from": "init", "limit": 200, "nom": "Test"}


async def test_hiring_declaration_path_and_explicit_test_flag():
    seen = {}

    def handler(method, url, headers, params, json):
        seen.update(method=method, url=url, body=json)
        return FakeResp(json_body={"id": "abc"})

    svc, p = _svc(handler, client_code="CODE")
    with p:
        out = await svc.declare_hiring({"salaries": [], "test": False}, test=True)
    assert out == {"id": "abc"}
    assert seen["url"] == "https://cloud.ghs.fr/api/declarations/dpae/CODE/"
    assert seen["body"]["test"] is True
    with pytest.raises(GHSError):
        await GHSService("k").hiring_declaration("abc")


async def test_errors_refused_fields_and_retryable():
    def refused(method, url, headers, params, json):
        return FakeResp(
            400,
            {
                "err": {
                    "name": "ValidationError",
                    "details": {
                        "body": [
                            {
                                "message": "not allowed to be empty",
                                "path": ["salaries", 0, "personne", "nom"],
                            }
                        ]
                    },
                }
            },
        )

    svc, p = _svc(refused, client_code="CODE")
    with p, pytest.raises(GHSError) as e:
        await svc.declare_hiring({}, test=True)
    assert e.value.status_code == 400 and not e.value.retryable
    assert e.value.details[0]["path"][-1] == "nom"

    svc, p = _svc(lambda *a: FakeResp(500, {"err": {"name": "ResponseError"}}), client_code="CODE")
    with p, pytest.raises(GHSError) as e:
        await svc.hiring_declaration("abc")
    assert e.value.retryable
