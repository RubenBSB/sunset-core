"""Resumable uploads: what the bucket answers to a piece tells where the file stands."""

from unittest.mock import MagicMock, patch

import pytest

# The storage service needs the `gcp` extra: skipped where it is not installed.
pytest.importorskip("google.cloud.storage")

from sunset.services.storage import StorageService  # noqa: E402


def _service() -> StorageService:
    # The singleton reaches for credentials when built: take the bare object.
    return object.__new__(StorageService)


def _answer(status: int, held: str | None = None) -> MagicMock:
    response = MagicMock(status_code=status)
    response.headers = {"Range": held} if held else {}
    return response


def test_a_piece_is_sent_with_its_place_in_the_file():
    with patch("sunset.services.storage.requests.put") as put:
        put.return_value = _answer(308, "bytes=0-9")
        held = _service().upload_chunk("https://session", b"0123456789", 0, 25)

    assert held == 10
    assert put.call_args.kwargs["headers"] == {"Content-Range": "bytes 0-9/25"}


def test_the_last_piece_completes_the_file():
    with patch("sunset.services.storage.requests.put") as put:
        put.return_value = _answer(200)
        assert _service().upload_chunk("https://session", b"x" * 5, 20, 25) == 25


def test_a_bucket_holding_nothing_asks_from_the_start():
    with patch("sunset.services.storage.requests.put") as put:
        put.return_value = _answer(308)
        assert _service().upload_chunk("https://session", b"x" * 5, 0, 25) == 0


def test_a_move_to_the_bucket_a_file_is_in_is_refused():
    service = _service()
    service.bucket_name = "hot"
    try:
        service.move_file("gs://hot/a/b.mp4", "hot")
    except ValueError as error:
        assert "already in hot" in str(error)
    else:
        raise AssertionError("the move would have deleted the file")
