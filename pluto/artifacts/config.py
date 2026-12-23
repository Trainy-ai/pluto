"""Config artifacts: a YAML/JSON file or a dict, sent as text for the server to parse.

The server canonicalizes the parsed value, so a YAML file and its JSON
equivalent, reordered keys or comments all give the same version.
"""

import json
import os
from typing import Any, Dict, Mapping, Union

# The server's limit (MAX_CONFIG_BYTES).
MAX_CONFIG_BYTES = 1024 * 1024

ConfigSource = Union[str, 'os.PathLike[str]', Mapping[str, Any]]

_FORMATS = {'.yaml': 'yaml', '.yml': 'yaml', '.json': 'json'}


def config_input(config: ConfigSource) -> Dict[str, str]:
    """``{format, text}`` for the API.

    A path is read now, so a later edit cannot change what was used.
    """
    if isinstance(config, Mapping):
        text = json.dumps(config, sort_keys=True, default=str)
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
