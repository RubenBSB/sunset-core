"""GHS API client — the French payroll software for live entertainment
(sPAIEctacle), reached through GHS's cloud relay.

Two families of calls:

- the payroll file (`/api/v1/…`): companies, funds, employees, contracts,
  pay slips. The relay tunnels to the customer's own payroll file, so a call
  can fail while that file is closed (`GHSError.retryable`).
- the hiring declarations (`/api/declarations/dpae/{client_code}/…`): GHS files
  the DPAE at Urssaf on the employer's behalf. `test=True` checks the
  declaration without filing it.

Lists are incremental: GHS returns rows changed since a cursor (`from`), each
row carrying its own change stamp. `list_all` walks the pages.

Payloads hold personal data (names, social security numbers, IBAN): this
client never logs a body.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

__all__ = ["GHSService", "GHSError"]

_BASE_URL = "https://cloud.ghs.fr/api"
_PAGE = 200
_MAX_PAGES = 500


def _stamp(row: dict[str, Any]) -> Optional[str]:
    """The change stamp GHS puts on a row, the cursor of the next page."""
    meta = row.get("__meta")
    return meta.get("date_maj") if isinstance(meta, dict) else None


class GHSError(Exception):
    """Raised when a GHS call fails. `retryable` is True when asking again
    later can succeed (relay or Urssaf not ready), False when the request
    itself was refused. `details` is GHS's own list of refused fields."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        *,
        retryable: bool = False,
        details: Optional[list[dict[str, Any]]] = None,
    ):
        self.status_code = status_code
        self.retryable = retryable
        self.details = details or []
        super().__init__(message)


class GHSService:
    """Async GHS client (payroll file reads, DPAE filing)."""

    def __init__(
        self,
        api_key: str,
        *,
        client_code: Optional[str] = None,
        base_url: str = _BASE_URL,
        timeout: float = 60.0,
    ):
        self._key = api_key
        self._client_code = client_code
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout)

    def _headers(self) -> dict[str, str]:
        return {
            "x-ghs-api-key": self._key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json: Optional[dict[str, Any]] = None,
    ) -> Any:
        """One GHS request. A rate limit is waited out twice; every other
        failure raises, the body never logged."""
        url = f"{self._base}{path}"
        for _ in range(3):
            try:
                async with self._http_client() as client:
                    resp = await client.request(
                        method, url, headers=self._headers(), params=params, json=json
                    )
            except httpx.HTTPError as exc:
                raise GHSError(
                    f"GHS unreachable: {type(exc).__name__}", retryable=True
                ) from exc
            if resp.status_code == 429:
                await asyncio.sleep(float(resp.headers.get("Retry-After", "1")))
                continue
            if resp.status_code >= 400:
                raise self._error(method, path, resp)
            return resp.json()
        raise GHSError("GHS rate limit", status_code=429, retryable=True)

    @staticmethod
    def _error(method: str, path: str, resp: Any) -> GHSError:
        details: list[dict[str, Any]] = []
        name = ""
        try:
            err = (resp.json() or {}).get("err") or {}
            name = err.get("name") or err.get("message") or ""
            body = (err.get("details") or {}).get("body") or []
            details = [
                {"path": d.get("path") or [], "message": d.get("message") or ""}
                for d in body
                if isinstance(d, dict)
            ]
        except Exception:
            pass
        logger.warning("GHS %s %s -> %s %s", method, path, resp.status_code, name)
        return GHSError(
            f"GHS error {resp.status_code}{': ' + name if name else ''}",
            status_code=resp.status_code,
            retryable=resp.status_code >= 500,
            details=details,
        )

    # -- payroll file ---------------------------------------------------

    async def status(self) -> bool:
        """Whether the API is switched on for this key."""
        data = await self._request("GET", "/v1/status")
        return bool(isinstance(data, dict) and data.get("status"))

    async def list_page(
        self, resource: str, *, since: str = "init", limit: int = _PAGE, **filters: Any
    ) -> list[dict[str, Any]]:
        """One page of a list (`societes`, `caisses`, `salaries`, `contrats`,
        `paies`, `analytiques`), rows changed since `since`."""
        params = {"from": since, "limit": limit}
        params.update({k: v for k, v in filters.items() if v is not None})
        data = await self._request("GET", f"/v1/{resource}/", params=params)
        rows = data.get(resource) if isinstance(data, dict) else None
        return rows if isinstance(rows, list) else []

    async def list_all(
        self, resource: str, *, since: str = "init", **filters: Any
    ) -> list[dict[str, Any]]:
        """Every row of a list changed since `since`, page after page."""
        out: list[dict[str, Any]] = []
        cursor = since
        for _ in range(_MAX_PAGES):
            rows = await self.list_page(resource, since=cursor, **filters)
            out.extend(rows)
            last = _stamp(rows[-1]) if rows else None
            if len(rows) < _PAGE or not last or last == cursor:
                break
            cursor = last
        return out

    async def companies(self) -> list[dict[str, Any]]:
        return await self.list_all("societes")

    async def funds(self) -> list[dict[str, Any]]:
        """The social funds of the file; they carry the Urssaf and the
        occupational-health codes a DPAE needs."""
        return await self.list_all("caisses")

    async def employees(self, *, since: str = "init") -> list[dict[str, Any]]:
        return await self.list_all("salaries", since=since)

    async def find_employees(
        self,
        *,
        last_name: Optional[str] = None,
        first_name: Optional[str] = None,
        email: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Employees by exact last name, first name or email."""
        return await self.list_all(
            "salaries", nom=last_name, prenom=first_name, mail=email
        )

    async def contracts(
        self, *, employee: Optional[str] = None, since: str = "init"
    ) -> list[dict[str, Any]]:
        return await self.list_all("contrats", since=since, matricule=employee)

    # -- hiring declarations ---------------------------------------------

    def _dpae_path(self, suffix: str = "") -> str:
        if not self._client_code:
            raise GHSError("GHS client code missing")
        return f"/declarations/dpae/{self._client_code}/{suffix}"

    async def declare_hiring(
        self, declaration: dict[str, Any], *, test: bool
    ) -> dict[str, Any]:
        """File a DPAE (`declarant`, `societe`, `salaries`). `test` is
        explicit on purpose: False files for real at Urssaf."""
        body = {**declaration, "test": bool(test)}
        return await self._request("POST", self._dpae_path(), json=body)

    async def hiring_declaration(self, declaration_id: str) -> dict[str, Any]:
        """A filed DPAE and where Urssaf's answer stands. Raises a retryable
        error while Urssaf's return is not ready."""
        return await self._request("GET", self._dpae_path(declaration_id))
