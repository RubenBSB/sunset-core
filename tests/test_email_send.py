"""Tests for EmailSendService — engine dispatch + graceful degradation.

Attributes are set directly on a constructed instance so the tests exercise the
send/dispatch logic without coupling to secret resolution (get_secret is cached).
"""

import asyncio
import builtins
import logging
from http.client import IncompleteRead, RemoteDisconnected
from socket import gaierror
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.error import URLError
from uuid import UUID

import boto3
import httpx
import pytest
import requests
from botocore.exceptions import (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    HTTPClientError,
    NoCredentialsError,
    ParamValidationError,
    PartialCredentialsError,
    ReadTimeoutError,
)
from botocore.stub import Stubber
from urllib3.exceptions import (
    MaxRetryError,
    NameResolutionError,
    NewConnectionError,
    ProtocolError,
)
from urllib3.exceptions import ReadTimeoutError as UrllibReadTimeoutError

from sunset.services.email.send import Attachment, EmailSendService, SendResult


def _svc(**overrides) -> EmailSendService:
    svc = EmailSendService()
    svc.engine = overrides.get("engine", "resend")
    svc.from_email = overrides.get("from_email", "Acme <hi@acme.co>")
    svc.resend_api_key = overrides.get("resend_api_key", "")
    svc.sendgrid_api_key = overrides.get("sendgrid_api_key", "")
    svc.ses_region = overrides.get("ses_region", "")
    svc.ses_configuration_set = overrides.get("ses_configuration_set", "")
    return svc


def test_disabled_without_key():
    svc = _svc(engine="resend", resend_api_key="")
    assert svc.is_enabled() is False
    # No key → no send attempt, returns False (never raises).
    assert asyncio.run(svc.send(to="a@b.co", subject="s", html="<p>x</p>")) is False


def test_resend_dispatch(monkeypatch):
    import resend

    sent = {}
    monkeypatch.setattr(
        resend.Emails, "send", lambda payload: sent.update(payload) or {"id": "e1"}
    )
    svc = _svc(
        engine="resend", resend_api_key="re_test", from_email="Acme <hi@acme.co>"
    )
    ok = asyncio.run(svc.send(to="x@y.co", subject="Hi", html="<p>hello</p>"))
    assert ok is True
    assert sent["from"] == "Acme <hi@acme.co>"
    assert sent["to"] == ["x@y.co"]
    assert sent["subject"] == "Hi"
    assert sent["html"] == "<p>hello</p>"


def test_from_override(monkeypatch):
    import resend

    sent = {}
    monkeypatch.setattr(resend.Emails, "send", lambda payload: sent.update(payload))
    svc = _svc(engine="resend", resend_api_key="re_test")
    asyncio.run(
        svc.send(
            to="x@y.co", subject="Hi", html="<p>h</p>", from_email="Other <o@acme.co>"
        )
    )
    assert sent["from"] == "Other <o@acme.co>"


def test_unknown_engine_returns_false():
    svc = _svc(engine="mailgun", resend_api_key="re_test")
    assert asyncio.run(svc.send(to="x@y.co", subject="s", html="<p>x</p>")) is False


@pytest.fixture
def ses(monkeypatch):
    # Explicit dummy credentials guarantee that tests never consult AWS metadata.
    client = boto3.client(
        "sesv2",
        region_name="eu-west-3",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )
    calls = []

    def make_client(service, **kwargs):
        calls.append((service, kwargs))
        return client

    monkeypatch.setattr(boto3, "client", make_client)
    svc = _svc(engine="ses", ses_region="eu-west-3")
    with Stubber(client) as stub:
        yield svc, stub, calls
        stub.assert_no_pending_responses()
    client.close()


def _ses_payload():
    return {
        "FromEmailAddress": "Acme <hi@acme.co>",
        "Destination": {"ToAddresses": ["a@b.co"]},
        "Content": {
            "Simple": {
                "Subject": {"Data": "Actualités", "Charset": "UTF-8"},
                "Body": {"Html": {"Data": "<p>Bonjour</p>", "Charset": "UTF-8"}},
            }
        },
    }


def _send_message(svc, **kwargs):
    return asyncio.run(
        svc.send_message(
            to="a@b.co", subject="Actualités", html="<p>Bonjour</p>", **kwargs
        )
    )


def test_ses_full_payload_and_message_id(ses):
    svc, stub, calls = ses
    svc.ses_configuration_set = "default-set"
    headers = {
        "List-Unsubscribe": "<https://example.com/n/u/token>",
        "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
    }
    payload = _ses_payload()
    payload["FromEmailAddress"] = "Équipe <news@example.com>"
    payload["ReplyToAddresses"] = ["reply@example.com"]
    payload["ConfigurationSetName"] = "newsletter"
    payload["EmailTags"] = [{"Name": "newsletter_id", "Value": "42"}]
    simple = payload["Content"]["Simple"]
    simple["Headers"] = [{"Name": k, "Value": v} for k, v in headers.items()]
    simple["Body"]["Text"] = {"Data": "Bonjour", "Charset": "UTF-8"}
    stub.add_response("send_email", {"MessageId": "ses-123"}, payload)
    assert _send_message(
        svc,
        text="Bonjour",
        from_email="Équipe <news@example.com>",
        reply_to="reply@example.com",
        headers=headers,
        configuration_set="newsletter",
        tags={"newsletter_id": "42"},
    ) == SendResult(ok=True, message_id="ses-123")
    assert calls[0][0] == "sesv2"
    assert calls[0][1]["region_name"] == "eu-west-3"
    assert calls[0][1]["config"].retries == {"total_max_attempts": 1}
    assert set(calls[0][1]) == {"region_name", "config"}


def test_ses_default_set_override_and_client_reuse(ses):
    svc, stub, calls = ses
    svc.ses_configuration_set = "default-set"
    payload = _ses_payload()
    payload["ConfigurationSetName"] = "default-set"
    stub.add_response("send_email", {"MessageId": "first"}, payload)
    stub.add_response("send_email", {"MessageId": "second"}, _ses_payload())
    assert _send_message(svc).message_id == "first"
    assert _send_message(svc, configuration_set="").message_id == "second"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "code,status,retryable",
    [
        ("TooManyRequestsException", 429, True),
        ("Throttling", 400, True),
        ("ThrottlingException", 400, True),
        ("TooManyRequests", 400, True),
        ("ServiceUnavailable", 503, True),
        ("ServiceUnavailableException", 400, True),
        ("RequestTimeout", 400, False),
        ("RequestTimeoutException", 400, False),
        ("InternalFailure", 500, True),
        ("MessageRejected", 400, False),
        ("MailFromDomainNotVerifiedException", 400, False),
        ("AccountSuspendedException", 400, False),
        ("SendingPausedException", 400, False),
        ("BadRequestException", 400, False),
        ("NotFoundException", 404, False),
        ("AccessDeniedException", 403, False),
    ],
)
def test_ses_provider_errors(ses, code, status, retryable):
    svc, stub, _ = ses
    stub.add_client_error(
        "send_email",
        service_error_code=code,
        service_message="Envoi refusé",
        http_status_code=status,
        expected_params=_ses_payload(),
    )
    result = _send_message(svc)
    assert result.ok is False
    assert result.message_id is None
    assert result.retryable is retryable
    assert result.uncertain is False
    assert code in result.error


@pytest.mark.parametrize(
    "error", [NoCredentialsError(), ValueError("Configuration invalide")]
)
def test_ses_errors_before_send_are_definitive(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(boto3, "client", fail)
    svc = _svc(engine="ses", ses_region="eu-west-3")
    assert _send_message(svc) == SendResult(ok=False, error=str(error))


@pytest.mark.parametrize(
    "aws_region,ses_region,expected",
    [
        ("eu-west-3", "eu-west-1", "eu-west-3"),
        ("", "eu-west-1", "eu-west-1"),
        ("", "", ""),
    ],
)
def test_ses_configuration(monkeypatch, aws_region, ses_region, expected):
    config = {
        "EMAIL_ENGINE": "SES",
        "AWS_REGION": aws_region,
        "SES_REGION": ses_region,
        "SES_CONFIGURATION_SET": "events",
    }
    monkeypatch.setattr(
        "sunset.services.email.send.get_secrets",
        lambda: SimpleNamespace(
            get_secret=lambda name, default: config.get(name, default)
        ),
    )
    svc = EmailSendService()
    assert svc.ses_region == expected
    assert svc.ses_configuration_set == "events"
    assert svc.is_enabled() is bool(expected)
    assert svc._ses_client is None


def test_ses_missing_region_and_missing_sdk(monkeypatch):
    svc = _svc(engine="ses")
    assert _send_message(svc).ok is False
    original_import = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name in ("boto3", "botocore"):
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    svc.ses_region = "eu-west-3"
    result = _send_message(svc)
    assert result == SendResult(ok=False, error="boto3")
    # Other engines work even when the optional AWS SDK is unavailable.
    svc.engine = "log"
    assert _send_message(svc).ok


def test_log_never_sends_and_has_unique_ids(monkeypatch, caplog):
    original_import = builtins.__import__

    def no_provider(name, *args, **kwargs):
        assert name not in ("boto3", "resend", "sendgrid")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_provider)
    svc = _svc(engine="log", resend_api_key="configured-but-unused")
    with caplog.at_level(logging.INFO):
        result = _send_message(svc, text="Bonjour")
        second = _send_message(svc)
    assert svc.is_enabled()
    assert (
        result.ok
        and not result.retryable
        and not result.uncertain
        and result.error is None
    )
    assert result.message_id.startswith("log-")
    UUID(result.message_id[4:])
    assert result.message_id != second.message_id
    assert all(value in caplog.text for value in ("a@b.co", "Actualités", "Bonjour"))


@pytest.mark.parametrize("engine", ["resend", "sendgrid", "ses", "log"])
@pytest.mark.parametrize("ok", [False, True])
def test_send_delegates_with_original_signature(monkeypatch, engine, ok):
    svc = _svc(engine=engine)
    send_message = AsyncMock(return_value=SendResult(ok=ok))
    monkeypatch.setattr(svc, "send_message", send_message)
    assert (
        asyncio.run(
            svc.send(to="a@b.co", subject="s", html="h", text="t", from_email="x@y.co")
        )
        is ok
    )
    send_message.assert_awaited_once_with(
        to="a@b.co",
        subject="s",
        html="h",
        text="t",
        from_email="x@y.co",
        attachments=None,
        cc=None,
    )


def test_resend_message_options(monkeypatch):
    import resend

    sent = {}
    monkeypatch.setattr(
        resend.Emails, "send", lambda p: sent.update(p) or {"id": "re-1"}
    )
    svc = _svc(resend_api_key="test")
    result = _send_message(
        svc, text="Bonjour", reply_to="reply@example.com", headers={"X-Test": "value"}
    )
    assert result == SendResult(ok=True, message_id="re-1")
    assert sent["reply_to"] == "reply@example.com"
    assert sent["headers"] == {"X-Test": "value"}
    assert sent["text"] == "Bonjour"


def test_attachments_and_copies_reach_every_engine(monkeypatch, ses, caplog):
    import resend
    import sendgrid

    pdf = Attachment("rider.pdf", b"%PDF-1.4 rider", "application/pdf")
    encoded = "JVBERi0xLjQgcmlkZXI="
    copy = ["producer@example.com"]

    sent = {}
    monkeypatch.setattr(
        resend.Emails, "send", lambda p: sent.update(p) or {"id": "re-1"}
    )
    assert _send_message(_svc(resend_api_key="test"), attachments=[pdf], cc=copy).ok
    assert sent["cc"] == copy
    assert sent["attachments"] == [
        {"filename": "rider.pdf", "content": encoded, "content_type": "application/pdf"}
    ]

    def send(self, message):
        sent.update(message.get())
        return SimpleNamespace(status_code=202, headers={})

    monkeypatch.setattr(sendgrid.SendGridAPIClient, "send", send)
    svc = _svc(engine="sendgrid", sendgrid_api_key="test")
    assert asyncio.run(
        svc.send(to="a@b.co", subject="s", html="<p>x</p>", attachments=[pdf], cc=copy)
    )
    assert sent["personalizations"][0]["cc"] == [{"email": copy[0]}]
    assert sent["attachments"] == [
        {
            "content": encoded,
            "type": "application/pdf",
            "filename": "rider.pdf",
            "disposition": "attachment",
        }
    ]

    svc, stub, _ = ses
    payload = _ses_payload()
    payload["Content"]["Simple"]["Attachments"] = [
        {
            "FileName": "rider.pdf",
            "ContentType": "application/pdf",
            "ContentDisposition": "ATTACHMENT",
            "RawContent": b"%PDF-1.4 rider",
        }
    ]
    payload["Destination"]["CcAddresses"] = copy
    stub.add_response("send_email", {"MessageId": "ses-1"}, payload)
    assert _send_message(svc, attachments=[pdf], cc=copy).ok

    with caplog.at_level(logging.INFO):
        assert _send_message(_svc(engine="log"), attachments=[pdf], cc=copy).ok
    assert "cc=['producer@example.com']" in caplog.text
    assert "('rider.pdf', 'application/pdf', 14)" in caplog.text


@pytest.mark.parametrize(
    "status,retryable", [(202, False), (400, False), (429, True), (503, True)]
)
def test_sendgrid_message_options_and_status(monkeypatch, status, retryable):
    import sendgrid

    sent = {}

    def send(self, message):
        sent.update(message.get())
        return SimpleNamespace(status_code=status, headers={"X-Message-Id": "sg-1"})

    monkeypatch.setattr(sendgrid.SendGridAPIClient, "send", send)
    svc = _svc(engine="sendgrid", sendgrid_api_key="test")
    result = _send_message(
        svc,
        text="Bonjour",
        reply_to="reply@example.com",
        headers={
            "List-Unsubscribe": "<https://example.com/u>",
            "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
        },
    )
    assert result.ok is (status == 202)
    assert result.retryable is retryable
    assert result.uncertain is False
    assert result.message_id == ("sg-1" if status == 202 else None)
    assert bool(result.error) is (status != 202)
    assert sent["reply_to"] == {"email": "reply@example.com"}
    assert sent["headers"]["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"
    assert sent["headers"]["List-Unsubscribe"] == "<https://example.com/u>"
    assert {"type": "text/plain", "value": "Bonjour"} in sent["content"]


@pytest.mark.parametrize("engine", ["resend", "sendgrid"])
@pytest.mark.parametrize(
    "status,retryable",
    [(400, False), (403, False), (422, False), (429, True), (500, True), (503, True)],
)
def test_provider_exceptions(monkeypatch, engine, status, retryable):
    if engine == "resend":
        import resend
        from resend.exceptions import ResendError

        error = ResendError(
            code=status, error_type="test", message="Échec", suggested_action=""
        )
        target = resend.Emails
    else:
        import sendgrid
        from python_http_client.exceptions import HTTPError

        error = HTTPError(status, "Échec", b"", {})
        target = sendgrid.SendGridAPIClient

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(target, "send", fail)
    svc = _svc(engine=engine, resend_api_key="test", sendgrid_api_key="test")
    result = _send_message(svc)
    assert result.ok is False
    assert result.retryable is retryable
    assert result.uncertain is False
    assert result.error


@pytest.fixture
def provider_error(monkeypatch):
    """Raise at the actual SDK send boundary and count attempts."""

    def run(engine, error):
        attempts = []

        def fail(*args, **kwargs):
            attempts.append((args, kwargs))
            raise error

        svc = _svc(
            engine=engine,
            resend_api_key="test",
            sendgrid_api_key="test",
            ses_region="eu-west-3",
        )
        if engine == "ses":
            svc._ses_client = SimpleNamespace(send_email=fail)
        elif engine == "resend":
            import resend

            monkeypatch.setattr(resend.Emails, "send", fail)
        else:
            import sendgrid

            monkeypatch.setattr(sendgrid.SendGridAPIClient, "send", fail)
        result = _send_message(svc)
        assert len(attempts) == 1
        assert not result.ok
        assert result.message_id is None
        assert result.error == str(error)
        assert not (result.retryable and result.uncertain)
        return result

    return run


@pytest.mark.parametrize("engine", ["ses", "resend", "sendgrid"])
@pytest.mark.parametrize(
    "error,retryable,uncertain",
    [
        (ConnectionRefusedError("Connexion refusée"), True, False),
        (gaierror("Résolution DNS impossible"), True, False),
        (TimeoutError("Délai dépassé"), False, True),
        (asyncio.TimeoutError("Délai asyncio dépassé"), False, True),
        (ConnectionError("Connexion interrompue"), False, True),
        (ConnectionResetError("Connexion coupée"), False, True),
        (BrokenPipeError("Écriture interrompue"), False, True),
        (IncompleteRead(b"partial response", 200), False, True),
        (RemoteDisconnected("Réponse interrompue"), False, True),
        (RuntimeError("Erreur inattendue après l'appel"), False, True),
        (ValueError("Réponse illisible"), False, True),
    ],
)
def test_common_sdk_errors(provider_error, engine, error, retryable, uncertain):
    result = provider_error(engine, error)
    assert result.retryable is retryable
    assert result.uncertain is uncertain


@pytest.mark.parametrize(
    "error,retryable,uncertain",
    [
        (EndpointConnectionError(endpoint_url="https://ses.example.com"), True, False),
        (ConnectTimeoutError(endpoint_url="https://ses.example.com"), True, False),
        (ReadTimeoutError(endpoint_url="https://ses.example.com"), False, True),
        (ConnectionClosedError(endpoint_url="https://ses.example.com"), False, True),
        (HTTPClientError(error="Réponse illisible"), False, True),
        (NoCredentialsError(), False, False),
        (PartialCredentialsError(provider="env", cred_var="secret"), False, False),
        (ParamValidationError(report="Adresse invalide"), False, False),
    ],
)
def test_ses_sdk_errors(provider_error, error, retryable, uncertain):
    result = provider_error("ses", error)
    assert result.retryable is retryable
    assert result.uncertain is uncertain


@pytest.mark.parametrize(
    "error,retryable,uncertain",
    [
        (httpx.ConnectError("Connexion refusée"), True, False),
        (httpx.ConnectTimeout("Connexion expirée"), True, False),
        (httpx.ReadTimeout("Lecture expirée"), False, True),
        (httpx.RemoteProtocolError("Connexion fermée"), False, True),
        (httpx.WriteTimeout("Écriture expirée"), False, True),
        (httpx.ReadError("Lecture interrompue"), False, True),
        (requests.ConnectTimeout("Connexion expirée"), True, False),
        (requests.ReadTimeout("Lecture expirée"), False, True),
        (requests.Timeout("Délai dépassé"), False, True),
        (requests.ConnectionError("Origine inconnue"), False, True),
        (requests.ConnectionError(ConnectionRefusedError()), True, False),
        (
            requests.ConnectionError(NewConnectionError(None, "Connexion refusée")),
            True,
            False,
        ),
        (
            requests.ConnectionError(
                MaxRetryError(
                    None, "/emails", NewConnectionError(None, "Connexion refusée")
                )
            ),
            True,
            False,
        ),
        (
            requests.ConnectionError(
                MaxRetryError(
                    None,
                    "/emails",
                    NameResolutionError("resend.example.com", None, gaierror()),
                )
            ),
            True,
            False,
        ),
        (
            requests.ConnectionError(
                ProtocolError("Connexion coupée", ConnectionResetError())
            ),
            False,
            True,
        ),
        (
            requests.ConnectionError(
                UrllibReadTimeoutError(None, "/emails", "Lecture expirée")
            ),
            False,
            True,
        ),
        (
            requests.ConnectionError(
                MaxRetryError(
                    None,
                    "/emails",
                    UrllibReadTimeoutError(None, "/emails", "Lecture expirée"),
                )
            ),
            False,
            True,
        ),
        (requests.exceptions.ChunkedEncodingError("Réponse tronquée"), False, True),
    ],
)
def test_resend_transport_errors(provider_error, error, retryable, uncertain):
    result = provider_error("resend", error)
    assert result.retryable is retryable
    assert result.uncertain is uncertain


@pytest.mark.parametrize(
    "reason,retryable,uncertain",
    [
        (ConnectionRefusedError("Connexion refusée"), True, False),
        (gaierror("Résolution DNS impossible"), True, False),
        (TimeoutError("Délai dépassé"), False, True),
        (ConnectionResetError("Connexion coupée"), False, True),
        (IncompleteRead(b"partial", 200), False, True),
        ("Origine inconnue", False, True),
    ],
)
def test_sendgrid_url_errors(provider_error, reason, retryable, uncertain):
    result = provider_error("sendgrid", URLError(reason))
    assert result.retryable is retryable
    assert result.uncertain is uncertain


def test_send_result_rejects_conflicting_flags():
    with pytest.raises(ValueError, match="incertain"):
        SendResult(ok=False, retryable=True, uncertain=True)


@pytest.mark.parametrize("engine", ["ses", "resend", "sendgrid"])
def test_send_returns_false_for_uncertain_result(monkeypatch, engine):
    svc = _svc(engine=engine)
    monkeypatch.setattr(
        svc,
        "send_message",
        AsyncMock(return_value=SendResult(ok=False, uncertain=True)),
    )
    assert asyncio.run(svc.send(to="a@b.co", subject="s", html="h")) is False


@pytest.mark.parametrize("engine", ["ses", "resend", "sendgrid"])
def test_response_parsing_errors_are_uncertain(monkeypatch, engine):
    svc = _svc(
        engine=engine,
        ses_region="eu-west-3",
        resend_api_key="test",
        sendgrid_api_key="test",
    )
    malformed = object()
    if engine == "ses":
        svc._ses_client = SimpleNamespace(send_email=lambda **kw: malformed)
    elif engine == "resend":
        import resend

        monkeypatch.setattr(resend.Emails, "send", lambda *a: malformed)
    else:
        import sendgrid

        monkeypatch.setattr(sendgrid.SendGridAPIClient, "send", lambda *a: malformed)
    result = _send_message(svc)
    assert not result.ok
    assert not result.retryable
    assert result.uncertain


def test_engine_argument_overrides_environment(monkeypatch):
    monkeypatch.setenv("EMAIL_ENGINE", "resend")
    from sunset.services.email.send import EmailSendService

    assert EmailSendService(engine="log").engine == "log"
    assert EmailSendService(engine="log").is_enabled()
