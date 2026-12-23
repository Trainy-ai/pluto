"""Artifact lineage: record which paths and configs a run used and produced.

See ``Op.log_artifact`` and ``Op.use_artifact``. Checksums (CRC32C) are read or
computed in the user's process; Pluto's server never reads their storage.
"""

from .version import (
    ArtifactChangedError,
    ArtifactError,
    ArtifactResolveError,
    ArtifactVersion,
)

__all__ = [
    'ArtifactChangedError',
    'ArtifactError',
    'ArtifactResolveError',
    'ArtifactVersion',
]
