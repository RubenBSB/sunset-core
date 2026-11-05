"""Tests for WebPushService: the push really encrypted and signed (decrypted
back with the receiver's key, as a browser would), dead subscriptions told
apart from failures, and graceful degradation without keys. No network: the
HTTP call is replaced."""

import asyncio
import base64
import json
import os

import http_ece
import pytest
import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from sunset.services.webpush import (
    PushResult,
    WebPushService,
    generate_vapid_keys,
    push_endpoint_allowed,
)


class _Response:
    def __init__(self, status_code: int):
        self.status_code = status_code
        self.reason = "Gone" if status_code == 410 else ""
        self.text = ""
        self.headers = {}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _svc(enabled: bool = True) -> WebPushService:
    svc = WebPushService()
    public, private = generate_vapid_keys()
    svc.public_key = public if enabled else ""
    svc.private_key = private if enabled else ""
    svc.subject = "mailto:ops@example.com" if enabled else ""
    return svc


@pytest.fixture
def browser():
    """A browser's side of a subscription: its key pair and auth secret."""
    key = ec.generate_private_key(ec.SECP256R1())
    auth = os.urandom(16)
    public = key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )
    subscription = {
        "endpoint": "https://web.push.apple.com/QGuQyavXutnMH",
        "keys": {"p256dh": _b64(public), "auth": _b64(auth)},
    }
    return key, auth, subscription


def test_generated_keys_have_the_browser_format():
    public, private = generate_vapid_keys()
    assert len(_unb64(public)) == 65 and _unb64(public)[0] == 4
    assert len(_unb64(private)) == 32


def test_disabled_without_keys(browser):
    svc = _svc(enabled=False)
    assert svc.is_enabled() is False
    result = asyncio.run(svc.send(browser[2], {"title": "Hi"}))
    assert result is PushResult.FAILED


def test_push_is_encrypted_for_the_browser_and_signed(monkeypatch, browser):
    key, auth, subscription = browser
    sent = []
    monkeypatch.setattr(
        requests.Session,
        "post",
        lambda self, url, **kw: sent.append((url, kw)) or _Response(201),
    )
    svc = _svc()
    payload = {"title": "Deposit received", "url": "/events/42"}
    result = asyncio.run(svc.send(subscription, payload, topic="deposit-42"))
    assert result is PushResult.SENT

    url, kw = sent[0]
    assert url == subscription["endpoint"]
    headers = kw["headers"]
    assert headers["Topic"] == "deposit-42" and headers["Urgency"] == "normal"
    assert headers["Authorization"].startswith("vapid t=")
    assert svc.public_key in headers["Authorization"]
    plain = http_ece.decrypt(
        kw["data"], private_key=key, auth_secret=auth, version="aes128gcm"
    )
    assert json.loads(plain) == payload


def test_each_push_is_signed_for_its_own_push_service(monkeypatch, browser):
    """The claims are not shared: a push to Google after one to Apple is
    signed for Google."""
    sent = []
    monkeypatch.setattr(
        requests.Session,
        "post",
        lambda self, url, **kw: sent.append(kw) or _Response(201),
    )
    svc = _svc()
    google = {**browser[2], "endpoint": "https://fcm.googleapis.com/fcm/send/abc"}
    asyncio.run(svc.send(browser[2], "one"))
    asyncio.run(svc.send(google, "two"))

    def audience(kw) -> str:
        token = kw["headers"]["Authorization"].split("t=")[1].split(",")[0]
        claims = json.loads(_unb64(token.split(".")[1]))
        return claims["aud"]

    assert audience(sent[0]) == "https://web.push.apple.com"
    assert audience(sent[1]) == "https://fcm.googleapis.com"


@pytest.mark.parametrize(
    "status, expected",
    [
        (410, PushResult.GONE),
        (404, PushResult.GONE),
        (500, PushResult.FAILED),
        (403, PushResult.FAILED),
    ],
)
def test_dead_subscriptions_are_told_apart(monkeypatch, browser, status, expected):
    monkeypatch.setattr(
        requests.Session, "post", lambda self, url, **kw: _Response(status)
    )
    assert asyncio.run(_svc().send(browser[2], "x")) is expected


@pytest.mark.parametrize(
    "endpoint, allowed",
    [
        ("https://web.push.apple.com/QGuQyavXutnMH", True),
        ("https://fcm.googleapis.com/fcm/send/abc", True),
        ("https://updates.push.services.mozilla.com/wpush/v2/abc", True),
        ("https://wns2-par02p.notify.windows.com/w/?token=abc", True),
        ("http://fcm.googleapis.com/fcm/send/abc", False),
        ("https://127.0.0.1\\@fcm.googleapis.com/x", False),
        ("https://user@fcm.googleapis.com/x", False),
        ("https://fcm.googleapis.com:8443/x", False),
        ("https://fcm.googleapis.com.evil.io/x", False),
        ("https://169.254.169.254/latest/meta-data", False),
        ("https://FCM.googleapis.com/x", True),  # hosts ignore case
    ],
)
def test_only_push_services_are_reached(endpoint, allowed):
    assert push_endpoint_allowed(endpoint) is allowed


def test_an_endpoint_off_the_push_services_is_never_posted_to(monkeypatch, browser):
    sent = []
    monkeypatch.setattr(
        requests.Session,
        "post",
        lambda self, url, **kw: sent.append(url) or _Response(201),
    )
    sub = {**browser[2], "endpoint": "https://127.0.0.1\\@fcm.googleapis.com/x"}
    assert asyncio.run(_svc().send(sub, "x")) is PushResult.FAILED
    assert sent == []
