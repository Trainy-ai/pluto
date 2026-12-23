"""What is at a path now: the entries a reference version records.

Each entry is ``{uri, size, crc32c?, generation?}``. The checksum comes from
whichever source needs no extra read of remote bytes:

1. Local files (including shared filesystems): computed from the bytes.
2. ``gs://`` objects: read from the object's metadata through a storage client
   the job already has (``google-cloud-storage``, else ``gcsfs``), with the
   job's own credentials. Metadata only: nothing is downloaded or written.
3. Anything else (``s3://``, ``hf://``, no client installed): not collected.
   The version is still logged, path-only, and shows as unverified.

Pluto's server never reads the user's storage; this runs in the user's process.
"""

import logging
import os
import stat
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .checksum import crc32c_of_file

logger = logging.getLogger(f'{__name__.split(".")[0]}')
tag = 'Artifacts'

# The server's limit per version (MAX_REFERENCE_ENTRIES).
MAX_ENTRIES = 10_000

Entry = Dict[str, Any]


@dataclass
class Observation:
    """The entries found at a path, or ``None`` when they could not be read."""

    root_uri: str
    # None: nothing could be read (no client, unsupported scheme, too many
    # objects). [] means the path was read and holds nothing.
    entries: Optional[List[Entry]]
    note: str = ''


def is_local(uri: str) -> bool:
    return '://' not in uri


def normalize_uri(uri: str) -> str:
    """Local paths become absolute, which is what the server accepts."""
    uri = os.fspath(uri)
    if not uri.strip():
        raise ValueError('uri must not be empty')
    if uri.startswith('file://'):
        uri = uri[len('file://') :]
    if is_local(uri):
        trailing = uri.endswith(os.sep) or uri.endswith('/')
        uri = os.path.abspath(os.path.expanduser(uri))
        if trailing and not uri.endswith('/'):
            uri += '/'
    return uri


def observe(uri: str, gcs_client: Any = None) -> Observation:
    """Collect the entries at ``uri`` (a file, a directory or an object prefix)."""
    root = normalize_uri(uri)
    try:
        if is_local(root):
            return _observe_local(root)
        if root.startswith('gs://'):
            return _observe_gcs(root, gcs_client)
    except Exception as e:  # never let a lineage read break the caller
        logger.warning(f'{tag}: could not read {root}: {e}')
        return Observation(root, None, f'could not read: {e}')
    return Observation(root, None, 'no checksum source for this scheme')


def _observe_local(root: str) -> Observation:
    # Only a missing path is "nothing there". Any other stat error (permission,
    # EIO, a stale NFS handle) raises, so the path is recorded unverified.
    try:
        mode = os.stat(root).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return Observation(root, [])
    if stat.S_ISREG(mode):
        return Observation(root, [_local_entry(root)])
    if not stat.S_ISDIR(mode):
        return Observation(root, [])
    entries: List[Entry] = []
    # Anything that would make the listing partial raises, so the path is
    # recorded unverified rather than as a subset that could falsely match: an
    # unreadable subdirectory, a broken link, a directory reached twice through
    # links (a cycle). Linked directories, such as shards on another volume,
    # are followed.
    seen = {os.path.realpath(root)}
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=True):
        for dirname in dirnames:
            real = os.path.realpath(os.path.join(dirpath, dirname))
            if real in seen:
                raise OSError(
                    f'{os.path.join(dirpath, dirname)} links to a directory '
                    f'already listed'
                )
            seen.add(real)
        dirnames.sort()
        for filename in sorted(filenames):
            if len(entries) >= MAX_ENTRIES:
                return _too_many(root)
            path = os.path.join(dirpath, filename)
            if stat.S_ISREG(os.stat(path).st_mode):  # raises for a broken link
                entries.append(_local_entry(path))
    return Observation(root, entries)


def _raise(error: OSError) -> None:
    raise error


def _local_entry(path: str) -> Entry:
    return {
        'uri': path,
        'size': os.path.getsize(path),
        'crc32c': crc32c_of_file(path),
    }


def _observe_gcs(root: str, client: Any) -> Observation:
    bucket_name, _, name = root[len('gs://') :].partition('/')
    if client is None:
        client = _gcs_client()
    if client is None:
        try:
            import gcsfs  # type: ignore[import-not-found]
        except ImportError:
            return Observation(
                root,
                None,
                'install google-cloud-storage or gcsfs to record checksums',
            )
        return _observe_gcsfs(root, gcsfs.GCSFileSystem(), bucket_name, name)

    bucket = client.bucket(bucket_name)
    if name and not name.endswith('/'):
        # An exact object if there is one; a bare prefix would also match
        # `model.pt.backup`. Otherwise a directory written without its slash.
        blob = bucket.get_blob(name)
        if blob is not None:
            return Observation(root, [_gcs_entry(bucket_name, blob)])
        name += '/'
    entries: List[Entry] = []
    for blob in client.list_blobs(bucket_name, prefix=name):
        if blob.name.endswith('/'):
            continue  # zero-byte "directory" placeholders
        if len(entries) >= MAX_ENTRIES:
            return _too_many(root)
        entries.append(_gcs_entry(bucket_name, blob))
    return Observation(root, entries)


def _gcs_entry(bucket_name: str, blob: Any) -> Entry:
    entry: Entry = {'uri': f'gs://{bucket_name}/{blob.name}', 'size': blob.size}
    if blob.crc32c:
        entry['crc32c'] = blob.crc32c
    if blob.generation is not None:
        entry['generation'] = str(blob.generation)
    return entry


def _observe_gcsfs(root: str, fs: Any, bucket_name: str, name: str) -> Observation:
    path = f'{bucket_name}/{name}'
    if name and not name.endswith('/') and fs.isfile(path):
        return Observation(root, [_gcsfs_entry(fs.info(path))])
    entries: List[Entry] = []
    # One directory at a time with ls(), so a huge prefix stops at the cap.
    # Not walk(): it skips listing errors unless told otherwise (and some
    # fsspec versions drop on_error below the top), giving a partial listing.
    # Only a missing top is "nothing there".
    top = path.rstrip('/')
    directories = [top]
    while directories:
        directory = directories.pop()
        try:
            listing = fs.ls(directory, detail=True)
        except FileNotFoundError:
            if directory == top:
                return Observation(root, [])
            raise
        for info in listing:
            item = str(info['name']).rstrip('/')
            if info.get('type') == 'directory':
                if item != directory:
                    directories.append(item)
                continue
            if str(info['name']).endswith('/'):
                continue  # zero-byte "directory" placeholders
            if len(entries) >= MAX_ENTRIES:
                return _too_many(root)
            entries.append(_gcsfs_entry(info))
    return Observation(root, entries)


def _gcsfs_entry(info: Dict[str, Any]) -> Entry:
    entry: Entry = {'uri': f'gs://{info["name"]}', 'size': int(info.get('size') or 0)}
    if info.get('crc32c'):
        entry['crc32c'] = info['crc32c']
    if info.get('generation') is not None:
        entry['generation'] = str(info['generation'])
    return entry


def _gcs_client() -> Any:
    try:
        from google.cloud import storage  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        return storage.Client()
    except Exception as e:  # e.g. no default credentials on this machine
        logger.debug(f'{tag}: no GCS client: {e}')
        return None


def _too_many(root: str) -> Observation:
    note = f'more than {MAX_ENTRIES} objects; recorded by path only'
    logger.warning(f'{tag}: {root}: {note}')
    return Observation(root, None, note)
