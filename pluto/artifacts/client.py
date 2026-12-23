"""Requests to the server's ``/api/artifacts`` endpoints, from the training process.

The sync process sends queued logs and uses through its own uploader; this is
only for the calls that need an answer now (resolving a ref) or try once
before falling back to the queue.
"""

from typing import Any, Dict, Optional

import httpx

from ..iface import RETRYABLE_STATUS_CODES, _server_error_message
from .version import ArtifactError


class ArtifactRequestError(ArtifactError):
    """The server answered with an error (a 4xx or 5xx)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def permanent(self) -> bool:
        """A 4xx other than a timeout or rate limit: resending cannot succeed."""
        return (
            400 <= self.status_code < 500
            and self.status_code not in RETRYABLE_STATUS_CODES
        )


class ArtifactClient:
    def __init__(self, http: httpx.Client, url_api: str, headers: Dict[str, str]):
        self._http = http
        self._base = f'{url_api.rstrip("/")}/api/artifacts'
        self._headers = {**headers, 'Content-Type': 'application/json'}

    def resolve(
        self, project: str, ref: str, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        params = {'projectName': project, 'ref': ref}
        body = self._request('GET', '/resolve', params=params, timeout=timeout)
        return _version(body)

    def use(
        self, run_id: int, target: Dict[str, Any], timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        body = {'runId': run_id, 'target': target}
        result = self._request('POST', '/use', json=body, timeout=timeout)
        _version(result)
        verification = result.get('verification')
        if verification is not None and not (
            isinstance(verification, dict)
            and verification.get('status') in _VERIFICATION_STATUSES
        ):
            raise ArtifactRequestError('the server sent an unknown verification', 502)
        return result

    def log(
        self, body: Dict[str, Any], timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        return self._request('POST', '/log', json=body, timeout=timeout)

    def _request(
        self,
        method: str,
        path: str,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        response = self._http.request(
            method,
            f'{self._base}{path}',
            headers=self._headers,
            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
            **kwargs,
        )
        if response.is_success:
            try:
                body = response.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                raise ArtifactRequestError('the server sent no JSON object', 502)
            return body
        message = _server_error_message(response) or f'HTTP {response.status_code}'
        raise ArtifactRequestError(message, response.status_code)


_VERIFICATION_STATUSES = ('MATCHED', 'CHANGED', 'MISSING', 'UNVERIFIED')


def _version(body: Dict[str, Any]) -> Dict[str, Any]:
    """The ``version`` of a 2xx body, with the id the SDK needs; a retryable
    request error (handled like an outage) if it is missing or malformed."""
    version = body.get('version')
    if not isinstance(version, dict):
        raise ArtifactRequestError("the server response has no 'version'", 502)
    if not isinstance(version.get('id'), str) or not version['id']:
        raise ArtifactRequestError("the server's version has no id", 502)
    return version
