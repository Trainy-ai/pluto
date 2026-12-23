"""The value ``run.log_artifact`` and ``run.use_artifact`` return."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ArtifactError(Exception):
    """Base class for artifact errors."""


class ArtifactResolveError(ArtifactError):
    """A ref like ``"llama-sft:best"`` is unknown, or Pluto was unreachable."""


class ArtifactChangedError(ArtifactError):
    """The content at an artifact's path no longer matches what was logged.

    Raised by ``run.use_artifact(..., on_mismatch="error")`` before anything is loaded.
    """

    def __init__(self, message: str, version: 'ArtifactVersion') -> None:
        super().__init__(message)
        self.version = version


@dataclass
class ArtifactVersion:
    """One version of an artifact: a path (reference) or a config.

    Fields the server has not confirmed yet are ``None``: ``log_artifact``
    returns before the sync process has sent it, and a ``use_artifact(uri=...)``
    made while Pluto is unreachable is queued.
    """

    name: Optional[str]
    type: Optional[str]
    #: The logged path: a file, a directory or an object prefix. ``None`` for a config.
    uri: Optional[str] = None
    #: The parsed config, for a config artifact.
    config: Any = None
    #: Version number (``v3`` is ``3``).
    version: Optional[int] = None
    id: Optional[str] = None
    project: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    #: Training step the version was produced at, if given.
    step: Optional[int] = None
    #: The run that logged it: ``{'id', 'sqid', 'name', 'projectName', ...}``.
    produced_by: Optional[Dict[str, Any]] = None
    #: ``use_artifact`` only: ``'matched'``, ``'changed'``, ``'missing'`` or
    #: ``'unverified'``.
    verification: Optional[str] = None
    #: Which objects changed, were removed or were added, when ``'changed'``.
    verification_detail: Optional[Dict[str, List[str]]] = None
    #: The recorded objects: ``[{'uri', 'size', 'crc32c', 'generation'}, ...]``.
    entries: Optional[List[Dict[str, Any]]] = None
    digest: Optional[str] = None
    #: True when every recorded object has a CRC32C, so changes can be detected.
    verifiable: Optional[bool] = None
    metadata: Optional[Dict[str, Any]] = None

    @property
    def kind(self) -> str:
        return 'config' if self.uri is None else 'reference'

    @classmethod
    def from_server(
        cls,
        version: Dict[str, Any],
        verification: Optional[Dict[str, Any]] = None,
    ) -> 'ArtifactVersion':
        # Tolerant of a malformed body: every field is read with .get(), and
        # the two that are transformed are checked first, so a conversion can
        # never raise outside the request's error handling.
        verification = verification if isinstance(verification, dict) else {}
        status = verification.get('status')
        aliases = version.get('aliases')
        detail = verification.get('detail')
        return cls(
            name=version.get('artifactName'),
            type=version.get('type'),
            uri=version.get('rootUri'),
            config=version.get('configJson'),
            version=version.get('version'),
            id=version.get('id'),
            project=version.get('projectName'),
            aliases=[a for a in aliases if isinstance(a, str)]
            if isinstance(aliases, list)
            else [],
            step=version.get('producedAtStep'),
            produced_by=version.get('producedBy'),
            verification=status.lower() if isinstance(status, str) else None,
            verification_detail=detail if isinstance(detail, dict) else None,
            entries=version.get('entries'),
            digest=version.get('digest'),
            verifiable=version.get('verifiable'),
            metadata=version.get('metadata'),
        )

    def __str__(self) -> str:
        label = (
            f'{self.name}:v{self.version}'
            if self.version is not None
            else f'{self.name}'
        )
        return f'{label} ({self.uri})' if self.uri else label
