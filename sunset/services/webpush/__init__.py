"""Web Push: notifications to browsers and installed web apps, iPhone
home-screen apps included (iOS 16.4+), through the standard Push API signed
with VAPID. No Apple or Google developer account: each browser's push service
is reached directly at the subscription the page handed over.

Config (environment variable or Secret Manager key):
    VAPID_PUBLIC_KEY   the applicationServerKey the page subscribes with
                       (base64url, uncompressed P-256 point)
    VAPID_PRIVATE_KEY  its private half (base64url, raw 32 bytes)
    VAPID_SUBJECT      a contact the push services can reach,
                       "mailto:ops@acme.com" or an https URL; Apple refuses
                       a push without a real one

Generate a pair once with `python -m sunset.services.webpush`, and never
change it afterwards: every subscription is bound to the public key it was
made with.

Degrades gracefully: without keys it logs and returns FAILED, never raises.

Usage:
    from sunset.services import PushResult, WebPushService

    result = await WebPushService.get_instance().send(
        {"endpoint": "...", "keys": {"p256dh": "...", "auth": "..."}},
        {"title": "Deposit received", "body": "...", "url": "/events/42"},
    )
    if result is PushResult.GONE:
        ...  # the browser dropped this subscription: delete it
"""

import asyncio
import base64
import json
import logging
import re
from enum import Enum
from typing import Any, Mapping, Optional, Union
from urllib.parse import urlparse

from sunset.services.secrets import get_secrets

logger = logging.getLogger(__name__)

# What a push service answers for a subscription that will never work again.
GONE_STATUSES = {404, 410}

# The push services of Chrome, Edge, Firefox and Safari (iPhone included).
# The server posts to whatever endpoint a page hands over: any other host is
# refused, so a subscription can't point it at an internal address.
PUSH_HOSTS = re.compile(
    r"^(fcm\.googleapis\.com|android\.googleapis\.com|"
    r"updates\.push\.services\.mozilla\.com|(?:[a-z0-9-]+\.)*push\.apple\.com|"
    r"[a-z0-9-]+\.notify\.windows\.com)$"
)


def generate_vapid_keys() -> tuple[str, str]:
    """A new (public, private) VAPID pair, base64url without padding."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )
    private = key.private_numbers().private_value.to_bytes(32, "big")
    return _b64(public), _b64(private)


def push_endpoint_allowed(endpoint: str) -> bool:
    """True for an https URL on a known push service, with nothing that two
    URL parsers could read differently (credentials, backslashes, a port)."""
    if any(c in endpoint for c in "\\@") or any(ord(c) <= 32 for c in endpoint):
        return False
    url = urlparse(endpoint)
    host = url.hostname or ""
    return (
        url.scheme == "https"
        and url.netloc.lower() == host
        and bool(PUSH_HOSTS.match(host))
    )


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _host(subscription: Mapping[str, Any]) -> str:
    """The push service of a subscription, for logs: the endpoint itself is a
    credential (anyone holding it can push to the device)."""
    return urlparse(str(subscription.get("endpoint", ""))).netloc or "?"


class PushResult(str, Enum):
    SENT = "sent"
    # The subscription is dead (app removed, permission revoked): delete it.
    GONE = "gone"
    # Anything else (no keys, push service down, refused): keep it, try later.
    FAILED = "failed"


class WebPushService:
    _instance = None

    def __init__(self):
        secrets = get_secrets()
        self.public_key = secrets.get_secret("VAPID_PUBLIC_KEY", "") or ""
        self.private_key = secrets.get_secret("VAPID_PRIVATE_KEY", "") or ""
        self.subject = secrets.get_secret("VAPID_SUBJECT", "") or ""

    @classmethod
    def get_instance(cls) -> "WebPushService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_enabled(self) -> bool:
        """True when the keys and the contact are all configured."""
        return bool(self.public_key and self.private_key and self.subject)

    async def send(
        self,
        subscription: Mapping[str, Any],
        payload: Union[Mapping[str, Any], str],
        *,
        ttl: int = 86400,
        urgency: str = "normal",
        topic: Optional[str] = None,
        timeout: float = 5,
    ) -> PushResult:
        """Encrypt and deliver one message to one subscription.

        `payload` is what the service worker's `push` event reads (a mapping
        goes as JSON); keep it under 3 KB. `ttl` is how long, in seconds, the
        push service keeps it for a device that is offline. `urgency` is
        `very-low`, `low`, `normal` or `high`. A pending push with the same
        `topic` (URL-safe, 32 characters at most) is replaced by this one.
        An endpoint off the known push services is refused (FAILED).

        Runs the blocking HTTP call off the event loop, for `timeout` seconds
        at most. Never raises.
        """
        if not self.is_enabled():
            logger.warning(
                "WebPushService: VAPID keys or subject not configured, push to %s not sent.",
                _host(subscription),
            )
            return PushResult.FAILED
        if not push_endpoint_allowed(str(subscription.get("endpoint", ""))):
            logger.warning(
                "WebPushService: %s is not a push service.", _host(subscription)
            )
            return PushResult.FAILED
        data = payload if isinstance(payload, str) else json.dumps(payload)
        headers = {"Urgency": urgency}
        if topic:
            headers["Topic"] = topic
        try:
            await asyncio.to_thread(
                self._send_sync, dict(subscription), data, ttl, headers, timeout
            )
            return PushResult.SENT
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in GONE_STATUSES:
                return PushResult.GONE
            # The error's text can hold the endpoint, a credential: never log it.
            logger.warning(
                "WebPushService: push to %s failed (%s, %s).",
                _host(subscription),
                status,
                type(e).__name__,
            )
            return PushResult.FAILED

    def _send_sync(
        self,
        subscription: dict,
        data: str,
        ttl: int,
        headers: dict,
        timeout: float,
    ) -> None:
        import requests
        from pywebpush import webpush

        # A redirect would take the post off the push service's host.
        with requests.Session() as session:
            session.max_redirects = 0
            # A fresh claims dict on every push: pywebpush writes the push
            # service's origin (`aud`) into it, so a shared one would sign
            # every later push for the first service it met.
            webpush(
                subscription,
                data=data,
                vapid_private_key=self.private_key,
                vapid_claims={"sub": self.subject},
                ttl=ttl,
                headers=headers,
                timeout=timeout,
                requests_session=session,
            )
