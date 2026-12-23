"""Config artifacts: a YAML/JSON file or a dict, sent as text for the server to parse.

The server canonicalizes the parsed value, so a YAML file and its JSON
equivalent, reordered keys or comments all give the same version.
"""

import json
import math
import os
from typing import Any, Dict, Mapping, Optional, Union

from ..util import config_json_default, to_native_config

# The server's limits (MAX_CONFIG_BYTES, MAX_METADATA_BYTES).
MAX_CONFIG_BYTES = 1024 * 1024
MAX_METADATA_BYTES = 64 * 1024

ConfigSource = Union[str, 'os.PathLike[str]', Mapping[str, Any]]

_FORMATS = {'.yaml': 'yaml', '.yml': 'yaml', '.json': 'json'}


def config_input(config: ConfigSource) -> Dict[str, str]:
    """``{format, text}`` for the API.

    A path is read now, so a later edit cannot change what was used.
    """
    if isinstance(config, Mapping):
        try:
            text = json.dumps(
                _plain(to_native_config(config)),
                sort_keys=True,
                allow_nan=False,
                default=config_json_default,
            )
        except ValueError as e:
            raise ValueError(
                f'config= has a value JSON cannot represent (NaN or Infinity): {e}'
            ) from e
        fmt = 'json'
    else:
        path = os.fspath(config)
        fmt = _FORMATS.get(os.path.splitext(path)[1].lower(), '')
        if not fmt:
            raise ValueError(
                f'config= must be a dict or a .yaml/.yml/.json file, got {path!r}'
            )
        with open(path, encoding='utf-8') as f:
            text = f.read()
    if len(text.encode('utf-8')) > MAX_CONFIG_BYTES:
        raise ValueError('config= is larger than 1 MB')
    return {'format': fmt, 'text': text}


def metadata_input(metadata: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """``metadata=`` as plain JSON: a copy, safe to queue and to return.

    NumPy and tensor scalars become numbers. A non-finite float, such as a NaN
    loss, becomes its string (``'nan'``): metadata only describes the version,
    so it should not stop the checkpoint from being recorded.
    """
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise ValueError(f'metadata= must be a dict, got {type(metadata).__name__}')
    text = json.dumps(
        _plain(to_native_config(metadata), finite_only=False),
        allow_nan=False,
        default=config_json_default,
    )
    if len(text.encode('utf-8')) > MAX_METADATA_BYTES:
        raise ValueError('metadata= is larger than 64 KB')
    return json.loads(text)


def _plain(value: Any, finite_only: bool = True) -> Any:
    """JSON-native values: any mapping (not only dict) becomes a dict, sent as
    JSON rather than its repr, and a NumPy or tensor scalar becomes a number."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v, finite_only) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, finite_only) for v in value]
    if getattr(value, 'ndim', None) == 0 and callable(getattr(value, 'item', None)):
        value = value.item()
    if not finite_only and isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def sent_value(sent: Dict[str, str]) -> Any:
    """The parsed value of a JSON config input: a copy, so later edits to the
    caller's dict do not show up in the returned version. ``None`` for YAML,
    which only the server parses."""
    return json.loads(sent['text']) if sent['format'] == 'json' else None
