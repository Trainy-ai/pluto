"""Bodies for ``/api/artifacts/log`` and ``/use``.

Shared by the training process and the sync process.
"""

import operator
import re
from typing import Any, Dict, List, Optional

from .entries import observe
from .version import ArtifactError

# Mirrors the server's validation, so a bad name fails at the call instead of
# later in the sync process, where it could only be logged.
_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_RESERVED_ALIAS_RE = re.compile(r'^(latest|v\d+)$')
MAX_ALIASES = 20


class NothingAtPath(ArtifactError):
    """``log_artifact(uri=...)`` found no file or object at the path."""


def check_name(value: str, what: str, max_length: int) -> None:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > max_length
        or not _NAME_RE.fullmatch(value)
    ):
        raise ValueError(
            f"{what} must be 1-{max_length} letters, digits, '.', '_' or '-', "
            f'starting with a letter or digit; got {value!r}'
        )


def check_step(step: Any) -> Optional[int]:
    """A non-negative integer, including a NumPy or tensor integer, as an int."""
    if step is None:
        return None
    try:
        value = None if isinstance(step, bool) else operator.index(step)
    except TypeError:
        value = None
    if value is None or value < 0:
        raise ValueError(f'step must be a non-negative integer, got {step!r}')
    return int(value)


def check_aliases(aliases: Optional[List[str]]) -> List[str]:
    if aliases is None:
        return []
    if isinstance(aliases, str):
        aliases = [aliases]
    if len(aliases) > MAX_ALIASES:
        raise ValueError(f'at most {MAX_ALIASES} aliases')
    for alias in aliases:
        check_name(alias, 'alias', 128)
        if _RESERVED_ALIAS_RE.fullmatch(alias):
            raise ValueError(f"'latest' and 'v<N>' are reserved; got alias {alias!r}")
    return list(aliases)


def log_body(run_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    """The ``/log`` body for a ``log_artifact``; reads the entries at the path now."""
    body: Dict[str, Any] = {
        'runId': run_id,
        'name': payload['name'],
        'type': payload['type'],
    }
    if 'config' in payload:
        body['config'] = payload['config']
    else:
        seen = observe(payload['uri'])
        if seen.entries == []:
            raise NothingAtPath(f'nothing found at {seen.root_uri}')
        reference: Dict[str, Any] = {'uri': seen.root_uri}
        if seen.entries:
            reference['entries'] = seen.entries
        body['reference'] = reference
    for key in ('step', 'aliases', 'metadata', 'description'):
        if payload.get(key) is not None:
            body[key] = payload[key]
    return body


def path_target(
    uri: str,
    entries: Optional[List[Dict[str, Any]]],
    name: Optional[str] = None,
    type: Optional[str] = None,
) -> Dict[str, Any]:
    """A ``/use`` target by path.

    ``entries`` is what was found there; omitted when unknown or empty.
    """
    target: Dict[str, Any] = {'uri': uri}
    if entries:
        target['entries'] = entries
    if name is not None:
        target['name'] = name
    if type is not None:
        target['type'] = type
    return target
