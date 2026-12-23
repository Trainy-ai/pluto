"""CRC32C in the format Google Cloud Storage reports it.

GCS stores a CRC32C for every object, including composite objects that have no
MD5, so a value computed here from local bytes can later be compared with an
object's metadata without downloading it.
"""

import base64
from typing import BinaryIO

import google_crc32c

# Large enough to keep the C implementation busy, small enough to keep memory flat.
_CHUNK_BYTES = 8 * 1024 * 1024


def encode_crc32c(value: int) -> str:
    """Base64 of the 4-byte big-endian value: ``'yZRlqg=='`` for ``b'hello world'``."""
    return base64.b64encode(value.to_bytes(4, 'big')).decode('ascii')


def crc32c_of_stream(stream: BinaryIO) -> str:
    checksum = google_crc32c.Checksum()
    while True:
        chunk = stream.read(_CHUNK_BYTES)
        if not chunk:
            break
        checksum.update(chunk)
    return encode_crc32c(int.from_bytes(checksum.digest(), 'big'))


def crc32c_of_file(path: str) -> str:
    """CRC32C of a local file, read in chunks."""
    with open(path, 'rb') as f:
        return crc32c_of_stream(f)


def crc32c_of_bytes(data: bytes) -> str:
    return encode_crc32c(google_crc32c.value(data))


__all__ = ['crc32c_of_bytes', 'crc32c_of_file', 'crc32c_of_stream', 'encode_crc32c']
