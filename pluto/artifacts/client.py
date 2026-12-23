"""Requests to the server's ``/api/artifacts`` endpoints, from the training process.

The sync process sends queued logs and uses through its own uploader; this is
only for the calls that need an answer now (resolving a ref) or try once
before falling back to the queue.
"""

from typing import Any, Dict, Optional

import httpx

from .version import ArtifactError


class ArtifactRequestError(ArtifactError):
    """The server answered with an error (a 4xx or 5xx)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def permanent(self) -> bool:
        """A 4xx other than a timeout or rate limit: resending cannot succeed."""
        return 400 <= self.status_code < 500 and self.status_code not in (408, 429)


class ArtifactClient:
    def __init__(self, http: httpx.Client, url_api: str, headers: Dict[str, str]):
        self._http = http
        self._base = f'{url_api.rstrip("/")}/api/artifacts'
        self._headers = {**headers, 'Content-Type': 'application/json'}

    def resolve(
        self, project: str, ref: str, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        params = {'projectName': project, 'ref': ref}
        return self._request('GET', '/resolve', params=params, timeout=timeout)[
            'version'
        ]

    def use(
        self, run_id: int, target: Dict[str, Any], timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        body = {'runId': run_id, 'target': target}
        return self._request('POST', '/use', json=body, timeout=timeout)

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
            return response.json()
        raise ArtifactRequestError(_error_message(response), response.status_code)


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f'HTTP {response.status_code}'
    error = body.get('error') if isinstance(body, dict) else None
    return str(error) if error else f'HTTP {response.status_code}'
