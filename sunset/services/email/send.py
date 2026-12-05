"""Async outbound email via Resend, SendGrid, Amazon SES v2 or a local log.

Provider SDKs are imported lazily and blocking calls run off the event loop.
``send`` preserves the historical boolean API; ``send_message`` exposes provider
message IDs and distinguishes transient failures for a caller-managed queue.
"""

import asyncio
import logging
from dataclasses import dataclass
from threading import Lock
from typing import Optional
from urllib.error import HTTPError, URLError
from uuid import uuid4

from sunset.services.secrets import get_secrets

logger = logging.getLogger(__name__)

_sender: "Optional[EmailSendService]" = None
_RETRYABLE_CODES = {
    "Throttling",
    "ThrottlingException",
    "TooManyRequests",
    "TooManyRequestsException",
    "ServiceUnavailable",
    "ServiceUnavailableException",
    "RequestTimeout",
    "RequestTimeoutException",
}


def get_email_sender() -> "EmailSendService":
    """Get the transactional email sender singleton."""
    global _sender
    if _sender is None:
        _sender = EmailSendService()
    return _sender


def _retryable_status(status) -> bool:
    try:
        status = int(status)
    except (TypeError, ValueError):
        return False
    return status == 429 or 500 <= status < 600


def _retryable_error(error: Exception, engine: str) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    if isinstance(error, URLError) and not isinstance(error, HTTPError):
        return True
    if engine == "resend" and not isinstance(error, ImportError):
        import httpx
        from requests.exceptions import ConnectionError as RequestsConnectionError
        from requests.exceptions import Timeout

        if isinstance(error, (httpx.TransportError, RequestsConnectionError, Timeout)):
            return True
    if engine == "ses" and not isinstance(error, ImportError):
        from botocore.exceptions import ClientError, HTTPClientError
        from botocore.exceptions import ConnectionError as BotoConnectionError

        if isinstance(error, (BotoConnectionError, HTTPClientError)):
            return True
        if isinstance(error, ClientError):
            code = error.response.get("Error", {}).get("Code")
            return code in _RETRYABLE_CODES or _retryable_status(
                error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            )
    return _retryable_status(
        getattr(error, "status_code", None) or getattr(error, "code", None)
    )


@dataclass
class SendResult:
    """Provider acceptance, not proof of delivery. Retry policy belongs to callers."""

    ok: bool
    message_id: str | None = None
    retryable: bool = False
    error: str | None = None


class EmailSendService:
    _instance = None

    def __init__(self, engine: str | None = None):
        """`engine` overrides EMAIL_ENGINE, e.g. a bulk sender on SES next to a
        transactional sender on Resend in the same project."""
        secrets = get_secrets()
        self.engine = (
            engine or secrets.get_secret("EMAIL_ENGINE", "resend") or "resend"
        ).lower()
        self.from_email = secrets.get_secret("EMAIL_FROM", "onboarding@resend.dev")
        self.resend_api_key = secrets.get_secret("RESEND_API_KEY", "")
        self.sendgrid_api_key = secrets.get_secret("SENDGRID_API_KEY", "")
        self.ses_region = secrets.get_secret("AWS_REGION", "") or secrets.get_secret(
            "SES_REGION", ""
        )
        self.ses_configuration_set = secrets.get_secret("SES_CONFIGURATION_SET", "")
        self._ses_client = None
        self._ses_client_lock = Lock()

    @classmethod
    def get_instance(cls) -> "EmailSendService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _api_key(self) -> str:
        return (
            self.sendgrid_api_key if self.engine == "sendgrid" else self.resend_api_key
        )

    def is_enabled(self) -> bool:
        """SES needs a region; log always works; other engines need an API key."""
        if self.engine == "log":
            return True
        if self.engine == "ses":
            return bool(self.ses_region)
        return self.engine in ("resend", "sendgrid") and bool(self._api_key())

    async def send(
        self,
        *,
        to: str,
        subject: str,
        html: str,
        from_email: Optional[str] = None,
        text: Optional[str] = None,
    ) -> bool:
        """Send one email, preserving the original signature and boolean result."""
        result = await self.send_message(
            to=to, subject=subject, html=html, from_email=from_email, text=text
        )
        return result.ok

    async def send_message(
        self,
        *,
        to: str,
        subject: str,
        html: str,
        text: str | None = None,
        from_email: str | None = None,
        reply_to: str | None = None,
        headers: dict[str, str] | None = None,
        configuration_set: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> SendResult:
        """Send to one recipient without raising provider/configuration errors.

        ``configuration_set`` and ``tags`` apply to SES only. None selects the
        configured default set; an empty string disables it for this message.
        No automatic retry: a network timeout may follow provider acceptance.
        Async task cancellation still propagates normally.
        """
        try:
            if not self.is_enabled():
                error = f"Moteur email {self.engine!r} inconnu ou non configuré"
                logger.warning("EmailSendService: %s", error)
                return SendResult(ok=False, error=error)
            return await asyncio.to_thread(
                self._send_sync,
                from_email or self.from_email,
                to,
                subject,
                html,
                text,
                reply_to,
                headers,
                configuration_set,
                tags,
            )
        except Exception as error:
            logger.error(
                "EmailSendService: échec de l'envoi à %s via %s: %s",
                to,
                self.engine,
                error,
            )
            return SendResult(
                ok=False,
                retryable=_retryable_error(error, self.engine),
                error=str(error),
            )

    def _send_sync(
        self,
        sender: str,
        to: str,
        subject: str,
        html: str,
        text: str | None,
        reply_to: str | None,
        headers: dict[str, str] | None,
        configuration_set: str | None,
        tags: dict[str, str] | None,
    ) -> SendResult:
        if self.engine == "log":
            message_id = f"log-{uuid4()}"
            logger.info(
                "Email simulé %s: from=%s to=%s subject=%s reply_to=%s headers=%s "
                "configuration_set=%s tags=%s html=%s text=%s",
                message_id,
                sender,
                to,
                subject,
                reply_to,
                headers,
                configuration_set,
                tags,
                html,
                text,
            )
            return SendResult(ok=True, message_id=message_id)
        if self.engine == "ses":
            import boto3
            from botocore.config import Config

            # Reuse connections across a bulk send, with safe first-use creation.
            with self._ses_client_lock:
                if self._ses_client is None:
                    self._ses_client = boto3.client(
                        "sesv2",
                        region_name=self.ses_region,
                        config=Config(retries={"total_max_attempts": 1}),
                    )
            body = {"Html": {"Data": html, "Charset": "UTF-8"}}
            if text is not None:
                body["Text"] = {"Data": text, "Charset": "UTF-8"}
            simple = {
                "Subject": {"Data": subject, "Charset": "UTF-8"},
                "Body": body,
            }
            if headers:
                simple["Headers"] = [
                    {"Name": name, "Value": value} for name, value in headers.items()
                ]
            payload = {
                "FromEmailAddress": sender,
                "Destination": {"ToAddresses": [to]},
                "Content": {"Simple": simple},
            }
            if reply_to:
                payload["ReplyToAddresses"] = [reply_to]
            selected_set = (
                self.ses_configuration_set
                if configuration_set is None
                else configuration_set
            )
            if selected_set:
                payload["ConfigurationSetName"] = selected_set
            if tags:
                payload["EmailTags"] = [
                    {"Name": name, "Value": value} for name, value in tags.items()
                ]
            response = self._ses_client.send_email(**payload)
            return SendResult(ok=True, message_id=response.get("MessageId"))
        if self.engine == "resend":
            import resend

            resend.api_key = self.resend_api_key
            payload = {"from": sender, "to": [to], "subject": subject, "html": html}
            if text is not None:
                payload["text"] = text
            if reply_to:
                payload["reply_to"] = reply_to
            if headers:
                payload["headers"] = headers
            response = resend.Emails.send(payload)
            return SendResult(ok=True, message_id=(response or {}).get("id"))
        if self.engine == "sendgrid":
            from sendgrid import SendGridAPIClient
            from sendgrid.helpers.mail import Header, Mail

            message = Mail(
                from_email=sender,
                to_emails=to,
                subject=subject,
                html_content=html,
                plain_text_content=text,
            )
            if reply_to:
                message.reply_to = reply_to
            for name, value in (headers or {}).items():
                message.header = Header(name, value)
            response = SendGridAPIClient(self.sendgrid_api_key).send(message)
            ok = response.status_code in (200, 201, 202)
            message_id = next(
                (
                    value
                    for name, value in (response.headers or {}).items()
                    if name.lower() == "x-message-id"
                ),
                None,
            )
            return SendResult(
                ok=ok,
                message_id=message_id if ok else None,
                retryable=not ok and _retryable_status(response.status_code),
                error=None if ok else f"SendGrid HTTP {response.status_code}",
            )
        raise ValueError(f"EMAIL_ENGINE inconnu : {self.engine!r}")
