"""Unit tests for artifact lineage: checksums, entries, payloads and the run methods.

No server: HTTP goes through httpx.MockTransport, storage through fakes.
"""

import json
import logging
import os
import sys
import time
import types
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import httpx
import pytest

from pluto.artifacts import ArtifactChangedError, ArtifactResolveError, ArtifactVersion
from pluto.artifacts import entries as entries_mod
from pluto.artifacts.checksum import crc32c_of_bytes, crc32c_of_file
from pluto.artifacts.config import config_input
from pluto.artifacts.entries import normalize_uri, observe
from pluto.artifacts.payloads import (
    NothingAtPath,
    check_aliases,
    check_name,
    log_body,
    path_target,
)
from pluto.op import Op
from pluto.sync.process import _sync_records_batch, _SyncUploader
from pluto.sync.store import RecordType, SyncStatus, SyncStore

HELLO_CRC = 'yZRlqg=='  # CRC32C of b'hello world', as GCS reports it


# ---------------------------------------------------------------- checksums


def test_crc32c_matches_the_gcs_format():
    assert crc32c_of_bytes(b'hello world') == HELLO_CRC
    assert crc32c_of_bytes(b'') == 'AAAAAA=='


def test_crc32c_of_a_file_is_read_in_chunks(tmp_path, monkeypatch):
    path = tmp_path / 'blob'
    data = os.urandom(3 * 1024 + 7)
    path.write_bytes(data)
    monkeypatch.setattr('pluto.artifacts.checksum._CHUNK_BYTES', 1024)
    assert crc32c_of_file(str(path)) == crc32c_of_bytes(data)


# ---------------------------------------------------------------- local paths


def test_observe_a_local_file_and_directory(tmp_path):
    (tmp_path / 'ckpt').mkdir()
    (tmp_path / 'ckpt' / 'b.bin').write_bytes(b'hello world')
    (tmp_path / 'ckpt' / 'sub').mkdir()
    (tmp_path / 'ckpt' / 'sub' / 'a.bin').write_bytes(b'')

    one = observe(str(tmp_path / 'ckpt' / 'b.bin'))
    assert one.entries == [
        {'uri': str(tmp_path / 'ckpt' / 'b.bin'), 'size': 11, 'crc32c': HELLO_CRC}
    ]

    many = observe(str(tmp_path / 'ckpt'))
    assert [e['uri'] for e in many.entries] == [
        str(tmp_path / 'ckpt' / 'b.bin'),
        str(tmp_path / 'ckpt' / 'sub' / 'a.bin'),
    ]
    assert all('crc32c' in e for e in many.entries)


def test_a_missing_local_path_is_empty_not_unknown(tmp_path):
    seen = observe(str(tmp_path / 'nope'))
    assert seen.entries == []


def test_relative_paths_become_absolute_and_keep_a_trailing_slash(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    assert normalize_uri('ckpt') == str(tmp_path / 'ckpt')
    assert normalize_uri('ckpt/') == str(tmp_path / 'ckpt') + '/'
    assert normalize_uri('file:///data/x') == '/data/x'
    assert normalize_uri('gs://b/x/') == 'gs://b/x/'


def test_more_objects_than_the_server_accepts_is_path_only(tmp_path, monkeypatch):
    monkeypatch.setattr(entries_mod, 'MAX_ENTRIES', 2)
    for i in range(3):
        (tmp_path / f'{i}.bin').write_bytes(b'x')
    seen = observe(str(tmp_path))
    assert seen.entries is None
    assert 'path only' in seen.note


def test_schemes_without_a_checksum_source_are_unknown():
    seen = observe('s3://bucket/ckpt/')
    assert seen.root_uri == 's3://bucket/ckpt/'
    assert seen.entries is None


# ---------------------------------------------------------------- GCS


class _Blob(SimpleNamespace):
    pass


class _FakeGcs:
    """The parts of google.cloud.storage.Client that observe() uses."""

    def __init__(self, objects: Dict[str, bytes]):
        self.objects = objects
        self.listed: List[str] = []

    def bucket(self, name):
        return SimpleNamespace(get_blob=lambda key: self._blob(key))

    def list_blobs(self, bucket, prefix):
        self.listed.append(prefix)
        return [self._blob(k) for k in sorted(self.objects) if k.startswith(prefix)]

    def _blob(self, key):
        if key not in self.objects:
            return None
        data = self.objects[key]
        crc = crc32c_of_bytes(data) if data else None
        return _Blob(name=key, size=len(data), crc32c=crc, generation=7)


def test_gcs_exact_object_does_not_match_its_siblings():
    gcs = _FakeGcs({'ckpt/model.pt': b'hello world', 'ckpt/model.pt.backup': b'x'})
    seen = observe('gs://b/ckpt/model.pt', gcs_client=gcs)
    assert seen.entries == [
        {
            'uri': 'gs://b/ckpt/model.pt',
            'size': 11,
            'crc32c': HELLO_CRC,
            'generation': '7',
        }
    ]
    assert gcs.listed == []


def test_gcs_prefix_lists_objects_and_skips_directory_placeholders():
    gcs = _FakeGcs({'ckpt/': b'', 'ckpt/a': b'hello world', 'ckpt/b': b'hello world'})
    seen = observe('gs://b/ckpt/', gcs_client=gcs)
    assert [e['uri'] for e in seen.entries] == ['gs://b/ckpt/a', 'gs://b/ckpt/b']


def test_gcs_directory_without_its_slash_is_listed():
    gcs = _FakeGcs({'ckpt/a': b'hello world'})
    seen = observe('gs://b/ckpt', gcs_client=gcs)
    assert gcs.listed == ['ckpt/']
    assert [e['uri'] for e in seen.entries] == ['gs://b/ckpt/a']


def test_gcs_without_any_client_is_path_only(monkeypatch):
    monkeypatch.setattr(entries_mod, '_gcs_client', lambda: None)
    monkeypatch.setitem(sys.modules, 'gcsfs', None)  # import raises ImportError
    seen = observe('gs://b/ckpt/')
    assert seen.entries is None
    assert 'google-cloud-storage or gcsfs' in seen.note


def test_gcs_through_gcsfs(monkeypatch):
    infos = {
        'b/ckpt/a': {
            'name': 'b/ckpt/a',
            'size': 11,
            'crc32c': HELLO_CRC,
            'type': 'file',
        },
        'b/ckpt/sub': {'name': 'b/ckpt/sub', 'size': 0, 'type': 'directory'},
    }
    fs = MagicMock()
    fs.isfile.return_value = False
    fs.find.return_value = infos
    monkeypatch.setattr(entries_mod, '_gcs_client', lambda: None)
    monkeypatch.setitem(
        sys.modules, 'gcsfs', types.SimpleNamespace(GCSFileSystem=lambda: fs)
    )
    seen = observe('gs://b/ckpt/')
    assert seen.entries == [{'uri': 'gs://b/ckpt/a', 'size': 11, 'crc32c': HELLO_CRC}]


# ---------------------------------------------------------------- configs and payloads


def test_config_input_from_dict_yaml_and_json(tmp_path):
    assert config_input({'b': 1, 'a': 2}) == {
        'format': 'json',
        'text': '{"a": 2, "b": 1}',
    }
    (tmp_path / 'mix.yaml').write_text('seed: 1\n')
    assert config_input(tmp_path / 'mix.yaml') == {
        'format': 'yaml',
        'text': 'seed: 1\n',
    }
    (tmp_path / 'mix.json').write_text('{"seed": 1}')
    assert config_input(str(tmp_path / 'mix.json'))['format'] == 'json'
    with pytest.raises(ValueError, match='yaml/.yml/.json'):
        config_input(str(tmp_path / 'mix.txt'))
    (tmp_path / 'big.json').write_text('"' + 'x' * (1024 * 1024) + '"')
    with pytest.raises(ValueError, match='1 MB'):
        config_input(str(tmp_path / 'big.json'))


def test_names_and_aliases_are_checked_like_the_server():
    check_name('llama-sft.v2_a', 'name', 255)
    for bad in ['', '-x', 'has space', 'a/b', 'x' * 256]:
        with pytest.raises(ValueError):
            check_name(bad, 'name', 255)
    assert check_aliases('best') == ['best']
    assert check_aliases(None) == []
    for reserved in (['latest'], ['v3']):
        with pytest.raises(ValueError, match='reserved'):
            check_aliases(reserved)
    with pytest.raises(ValueError, match='at most 20'):
        check_aliases([f'a{i}' for i in range(21)])


def test_log_body_reads_the_entries_at_the_path(tmp_path):
    (tmp_path / 'w').write_bytes(b'hello world')
    payload = {
        'name': 'ckpt',
        'type': 'checkpoint',
        'uri': str(tmp_path),
        'step': 5,
        'aliases': None,
        'metadata': None,
        'description': None,
    }
    body = log_body(42, payload)
    assert body == {
        'runId': 42,
        'name': 'ckpt',
        'type': 'checkpoint',
        'reference': {
            'uri': str(tmp_path),
            'entries': [{'uri': str(tmp_path / 'w'), 'size': 11, 'crc32c': HELLO_CRC}],
        },
        'step': 5,
    }
    with pytest.raises(NothingAtPath):
        log_body(42, {**payload, 'uri': str(tmp_path / 'missing')})
    config = {'format': 'json', 'text': '{}'}
    assert (
        log_body(42, {'name': 'mix', 'type': 'm', 'config': config})['config'] == config
    )


def test_path_target_omits_unknown_or_empty_entries():
    assert path_target('gs://b/x/', None) == {'uri': 'gs://b/x/'}
    assert path_target('gs://b/x/', [], 'n', 't') == {
        'uri': 'gs://b/x/',
        'name': 'n',
        'type': 't',
    }


# ---------------------------------------------------------------- sync process


def _uploader(handler) -> _SyncUploader:
    uploader = _SyncUploader(
        {
            '_auth': 'k',
            '_op_id': 42,
            'url_artifacts': 'https://api.test/api/artifacts',
            'sync_process_retry_max': 2,
            'sync_process_retry_backoff': 0.0,
        },
        logging.getLogger('test'),
    )
    uploader._client = httpx.Client(transport=httpx.MockTransport(handler))
    return uploader


def test_the_sync_process_logs_with_entries_and_abandons_a_permanent_4xx(tmp_path):
    (tmp_path / 'ckpt').mkdir()
    (tmp_path / 'ckpt' / 'w').write_bytes(b'hello world')
    sent: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append({'path': request.url.path, **body})
        if body.get('name') == 'clash':
            return httpx.Response(
                409, json={'error': 'Artifact exists with another type'}
            )
        return httpx.Response(200, json={'created': True, 'version': {}})

    store = SyncStore(str(tmp_path / 'sync.db'))
    base = {'type': 'checkpoint', 'uri': str(tmp_path / 'ckpt'), 'step': 3}
    store.enqueue('r', RecordType.ARTIFACT, {'name': 'ok', **base}, 1)
    store.enqueue('r', RecordType.ARTIFACT, {'name': 'clash', **base}, 2)
    store.enqueue(
        'r',
        RecordType.ARTIFACT,
        {'name': 'gone', **base, 'uri': str(tmp_path / 'x')},
        3,
    )
    store.enqueue('r', RecordType.ARTIFACT_USE, {'target': {'uri': 'gs://b/in/'}}, 4)

    synced = _sync_records_batch(
        store, _uploader(handler), logging.getLogger('test'), 5
    )

    assert synced == 2
    assert sent[0]['path'] == '/api/artifacts/log'
    assert sent[0]['reference']['entries'][0]['crc32c'] == HELLO_CRC
    assert sent[0]['step'] == 3
    assert sent[-1] == {
        'path': '/api/artifacts/use',
        'runId': 42,
        'target': {'uri': 'gs://b/in/'},
    }
    rows = store.conn.execute(
        'SELECT status, error_message FROM sync_queue ORDER BY id'
    ).fetchall()
    statuses = [SyncStatus(r[0]) for r in rows]
    assert statuses == [
        SyncStatus.COMPLETED,
        SyncStatus.ABANDONED,  # 409: the server will never accept it
        SyncStatus.ABANDONED,  # nothing at the path
        SyncStatus.COMPLETED,
    ]
    assert 'another type' in rows[1][1]
    assert store.get_pending_records(limit=10, max_retries=5) == []


def test_a_server_outage_keeps_the_artifact_queued(tmp_path):
    store = SyncStore(str(tmp_path / 'sync.db'))
    store.enqueue(
        'r',
        RecordType.ARTIFACT,
        {'name': 'mix', 'type': 'm', 'config': {'format': 'json', 'text': '{}'}},
        1,
    )
    uploader = _uploader(lambda request: httpx.Response(503))
    assert _sync_records_batch(store, uploader, logging.getLogger('test'), 5) == 0
    row = store.conn.execute('SELECT status FROM sync_queue').fetchone()
    assert SyncStatus(row[0]) == SyncStatus.FAILED  # retried on the next pass


# ---------------------------------------------------------------- run methods


VERSION = {
    'id': '17',
    'artifactName': 'llama-sft',
    'projectName': 'pretrain',
    'type': 'checkpoint',
    'version': 3,
    'rootUri': None,
    'aliases': ['best'],
    'producedAtStep': 180000,
    'producedBy': {'id': 9, 'name': 'sft-v3'},
    'digest': 'abc',
    'verifiable': True,
    'entries': None,
    'configJson': None,
}


def _run(handler=None, sync_manager=None, mode='perf') -> Op:
    """An Op with just what the artifact methods read; no server, no sync process."""
    run = Op.__new__(Op)
    run.settings = SimpleNamespace(
        mode=mode, project='pretrain', _op_id=42, url_api='https://api.test'
    )
    run._sync_manager = sync_manager
    run._iface = None
    if handler is not None:
        run._iface = SimpleNamespace(
            client_api=httpx.Client(transport=httpx.MockTransport(handler)),
            headers={'Authorization': 'Bearer k'},
        )
    return run


def test_log_artifact_queues_without_blocking(tmp_path):
    sync = MagicMock()
    run = _run(sync_manager=sync)
    pending = run.log_artifact(
        'llama-sft', 'checkpoint', uri=tmp_path, step=7, aliases=['best']
    )
    payload = sync.enqueue_artifact.call_args.args[0]
    assert payload['uri'] == str(tmp_path)
    assert payload['aliases'] == ['best']
    assert (
        pending.version is None and pending.uri == str(tmp_path) and pending.step == 7
    )

    run.log_artifact('pretrain-mix', 'dataset-mixture', config={'seed': 1})
    assert sync.enqueue_artifact.call_args.args[0]['config'] == {
        'format': 'json',
        'text': '{"seed": 1}',
    }


def test_log_artifact_rejects_bad_input_at_the_call():
    run = _run(sync_manager=MagicMock())
    with pytest.raises(ValueError, match='exactly one'):
        run.log_artifact('a', 'checkpoint')
    with pytest.raises(ValueError, match='exactly one'):
        run.log_artifact('a', 'checkpoint', uri='/x', config={})
    with pytest.raises(ValueError):
        run.log_artifact('has space', 'checkpoint', uri='/x')
    with pytest.raises(ValueError, match='reserved'):
        run.log_artifact('a', 'checkpoint', uri='/x', aliases=['latest'])


def test_noop_mode_records_nothing():
    sync = MagicMock()
    run = _run(sync_manager=sync, mode='noop')
    assert run.log_artifact('a', 'checkpoint', uri='/x').name == 'a'
    sync.enqueue_artifact.assert_not_called()


def _resolve_then_use(
    version: Dict[str, Any], verification: Dict[str, Any], seen: List[Any]
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/resolve'):
            seen.append(dict(request.url.params))
            return httpx.Response(200, json={'version': version})
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={'created': False, 'version': version, 'verification': verification},
        )

    return handler


def test_use_by_ref_resolves_checks_and_records(tmp_path):
    (tmp_path / 'w').write_bytes(b'hello world')
    version = {**VERSION, 'rootUri': str(tmp_path)}
    seen: List[Any] = []
    run = _run(_resolve_then_use(version, {'status': 'MATCHED', 'detail': None}, seen))

    ckpt = run.use_artifact('llama-sft:best')

    assert seen[0] == {'projectName': 'pretrain', 'ref': 'llama-sft:best'}
    assert seen[1] == {
        'runId': 42,
        'target': {
            'versionId': '17',
            'observed': [{'uri': str(tmp_path / 'w'), 'size': 11, 'crc32c': HELLO_CRC}],
        },
    }
    assert isinstance(ckpt, ArtifactVersion)
    assert (ckpt.uri, ckpt.step, ckpt.version, ckpt.verification) == (
        str(tmp_path),
        180000,
        3,
        'matched',
    )
    assert ckpt.produced_by == {'id': 9, 'name': 'sft-v3'}


def test_a_changed_input_warns_or_raises(tmp_path, caplog):
    version = {**VERSION, 'rootUri': str(tmp_path)}
    changed = {
        'status': 'CHANGED',
        'detail': {
            'changed': ['gs://b/w'],
            'removed': [],
            'added': [],
            'rewritten': [],
        },
    }
    run = _run(_resolve_then_use(version, changed, []))
    with caplog.at_level(logging.WARNING):
        assert run.use_artifact('llama-sft:best').verification == 'changed'
    assert 'changed since it was logged: gs://b/w' in caplog.text
    with pytest.raises(ArtifactChangedError) as excinfo:
        run.use_artifact('llama-sft:best', on_mismatch='error')
    assert excinfo.value.version.version == 3


def test_an_unknown_or_unreachable_ref_raises():
    run = _run(lambda r: httpx.Response(404, json={'error': 'Artifact not found'}))
    with pytest.raises(ArtifactResolveError, match='Artifact not found'):
        run.use_artifact('nope:best')

    def down(request):
        raise httpx.ConnectError('refused', request=request)

    with pytest.raises(ArtifactResolveError, match='unreachable'):
        _run(down).use_artifact('llama-sft:best')
    with pytest.raises(ArtifactResolveError, match='not connected'):
        _run(None).use_artifact('llama-sft:best')


def test_use_by_uri_sends_what_is_there_now(tmp_path):
    (tmp_path / 'w').write_bytes(b'hello world')
    version = {**VERSION, 'rootUri': str(tmp_path)}
    seen: List[Any] = []
    run = _run(_resolve_then_use(version, {'status': 'MATCHED', 'detail': None}, seen))
    used = run.use_artifact(uri=tmp_path)
    assert seen[0]['target'] == {
        'uri': str(tmp_path),
        'entries': [{'uri': str(tmp_path / 'w'), 'size': 11, 'crc32c': HELLO_CRC}],
    }
    assert used.version == 3


def test_use_by_uri_is_queued_when_pluto_is_slow_or_down(tmp_path):
    def slow(request):
        raise httpx.ReadTimeout('slow', request=request)

    sync = MagicMock()
    run = _run(slow, sync_manager=sync)
    started = time.monotonic()
    pending = run.use_artifact(uri='gs://b/ckpt/', type='checkpoint')
    assert time.monotonic() - started < 5
    assert pending.version is None and pending.uri == 'gs://b/ckpt/'
    assert sync.enqueue_artifact_use.call_args.args[0] == {
        'target': {'uri': 'gs://b/ckpt/', 'type': 'checkpoint'}
    }


def test_use_of_an_unregistered_path_warns_and_is_not_queued(caplog):
    sync = MagicMock()
    run = _run(
        lambda r: httpx.Response(
            404, json={'error': 'No artifact version is logged at this path'}
        ),
        sync_manager=sync,
    )
    with caplog.at_level(logging.WARNING):
        run.use_artifact(uri='gs://b/unknown/')
    assert 'No artifact version is logged at this path' in caplog.text
    sync.enqueue_artifact_use.assert_not_called()


def test_use_of_a_config_registers_it(tmp_path):
    (tmp_path / 'mix.yaml').write_text('seed: 1\n')
    version = {**VERSION, 'type': 'dataset-mixture', 'configJson': {'seed': 1}}
    seen: List[Any] = []
    run = _run(_resolve_then_use(version, {'status': 'MATCHED', 'detail': None}, seen))
    mix = run.use_artifact(
        'pretrain-mix', type='dataset-mixture', config=tmp_path / 'mix.yaml'
    )
    assert seen[0]['target'] == {
        'name': 'pretrain-mix',
        'type': 'dataset-mixture',
        'config': {'format': 'yaml', 'text': 'seed: 1\n'},
    }
    assert mix.config == {'seed': 1} and mix.kind == 'config'
    with pytest.raises(ValueError, match='name and type'):
        run.use_artifact(config={'seed': 1})
