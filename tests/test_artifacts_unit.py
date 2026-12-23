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


@pytest.fixture(autouse=True)
def _no_real_storage(monkeypatch):
    """No test reaches real GCS, or gcsfs unless a test adds it."""
    monkeypatch.setattr(entries_mod, '_gcs_client', lambda: None)
    monkeypatch.setitem(sys.modules, 'gcsfs', None)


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


def test_gcs_without_any_client_is_path_only():
    seen = observe('gs://b/ckpt/')  # the autouse fixture removes both clients
    assert seen.entries is None
    assert 'google-cloud-storage or gcsfs' in seen.note


def _gcsfs(monkeypatch, tree):
    """A fake gcsfs whose ls() returns tree[path], or raises it if an exception."""
    fs = MagicMock()
    fs.isfile.return_value = False
    listed: List[str] = []

    def ls(path, detail):
        listed.append(path)
        result = tree.get(path, FileNotFoundError(path))
        if isinstance(result, Exception):
            raise result
        return result

    fs.ls.side_effect = ls
    monkeypatch.setitem(
        sys.modules, 'gcsfs', types.SimpleNamespace(GCSFileSystem=lambda: fs)
    )
    return listed


def _obj(name, size=1, **extra):
    return {'name': name, 'size': size, 'type': 'file', **extra}


def _dir(name):
    return {'name': name, 'size': 0, 'type': 'directory'}


def test_gcs_through_gcsfs(monkeypatch):
    a = _obj('b/ckpt/a', 11, crc32c=HELLO_CRC)
    _gcsfs(
        monkeypatch,
        {
            'b/ckpt': [_obj('b/ckpt/'), a, _dir('b/ckpt/sub')],  # with a placeholder
            'b/ckpt/sub': [_obj('b/ckpt/sub/c', 2)],
        },
    )
    seen = observe('gs://b/ckpt/')
    assert seen.entries == [
        {'uri': 'gs://b/ckpt/a', 'size': 11, 'crc32c': HELLO_CRC},
        {'uri': 'gs://b/ckpt/sub/c', 'size': 2},
    ]


def test_gcsfs_missing_prefix_is_empty_but_a_failing_subdirectory_is_unverified(
    monkeypatch,
):
    _gcsfs(monkeypatch, {})
    assert observe('gs://b/nothing/').entries == []

    _gcsfs(
        monkeypatch,
        {
            'b/ckpt': [_obj('b/ckpt/a'), _dir('b/ckpt/sub')],
            'b/ckpt/sub': PermissionError('403 sub'),
        },
    )
    seen = observe('gs://b/ckpt/')
    assert seen.entries is None  # not the partial listing [a]
    assert '403 sub' in seen.note


def test_gcsfs_stops_listing_at_the_cap(monkeypatch):
    monkeypatch.setattr(entries_mod, 'MAX_ENTRIES', 2)
    tree: Dict[str, Any] = {'b/ckpt': [_dir(f'b/ckpt/{i}') for i in range(100)]}
    for i in range(100):
        tree[f'b/ckpt/{i}'] = [_obj(f'b/ckpt/{i}/x')]
    listed = _gcsfs(monkeypatch, tree)
    assert observe('gs://b/ckpt/').entries is None
    assert len(listed) == 4  # the top and three directories, not all 101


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


# ---------------------------------------------------------------- review fixes


def test_an_empty_uri_is_rejected_not_read_as_the_working_directory():
    for empty in ('', '  '):
        with pytest.raises(ValueError, match='empty'):
            normalize_uri(empty)


def test_an_unreadable_subdirectory_makes_the_path_unverified(tmp_path, monkeypatch):
    (tmp_path / 'ok.bin').write_bytes(b'x')

    def walk(root, onerror=None, **kwargs):
        yield str(tmp_path), [], ['ok.bin']
        onerror(PermissionError('denied: sub'))

    monkeypatch.setattr(entries_mod.os, 'walk', walk)
    seen = observe(str(tmp_path))
    assert seen.entries is None  # not a partial listing that could match
    assert 'denied' in seen.note


def test_config_input_from_other_mappings_and_without_nan():
    from collections import OrderedDict
    from types import MappingProxyType

    nested = MappingProxyType({'opt': OrderedDict(lr=0.1), 'steps': (1, 2)})
    assert json.loads(config_input(nested)['text']) == {
        'opt': {'lr': 0.1},
        'steps': [1, 2],
    }
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='NaN or Infinity'):
            config_input({'lr': bad})


def test_a_trailing_newline_does_not_pass_as_a_name():
    with pytest.raises(ValueError):
        check_name('ckpt\n', 'name', 255)
    with pytest.raises(ValueError):
        check_aliases(['best\n'])


def test_a_missing_artifacts_url_keeps_the_record_instead_of_dropping_it(tmp_path):
    store = SyncStore(str(tmp_path / 'sync.db'))
    config = {'format': 'json', 'text': '{}'}
    payload = {'name': 'mix', 'type': 'm', 'config': config}
    store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    uploader = _uploader(lambda request: httpx.Response(200, json={}))
    uploader.url_artifacts = ''  # e.g. a `pluto sync` that did not pass it
    assert _sync_records_batch(store, uploader, logging.getLogger('test'), 5) == 0
    row = store.conn.execute('SELECT status FROM sync_queue').fetchone()
    assert SyncStatus(row[0]) == SyncStatus.FAILED


def test_abandoned_artifacts_are_reported_and_the_run_is_not_synced(tmp_path, caplog):
    from pluto.sync.process import SyncProcessManager

    store = SyncStore(str(tmp_path / 'sync.db'))
    payload = {'name': 'ckpt', 'type': 't', 'uri': '/x'}
    rid = store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    store.mark_abandoned([rid], 'Artifact exists with another type')
    assert [r.payload['name'] for r in store.get_abandoned_records('r')] == ['ckpt']

    manager = SyncProcessManager.__new__(SyncProcessManager)
    manager.store, manager.run_id, manager.db_path = store, 'r', store.db_path
    with caplog.at_level(logging.ERROR):
        assert manager._report_abandoned_records()
    assert '1 artifact record(s) were permanently abandoned' in caplog.text
    assert "'ckpt'" in caplog.text


def test_an_auth_failure_is_queued_not_dropped():
    sync = MagicMock()
    run = _run(
        lambda r: httpx.Response(401, json={'error': 'Unauthorized'}),
        sync_manager=sync,
    )
    run.use_artifact(uri='gs://b/ckpt/')
    sync.enqueue_artifact_use.assert_called_once()


def test_server_errors_keep_their_specific_reason():
    def handler(request):
        body = {'error': 'Unauthorized', 'message': 'API key has expired'}
        return httpx.Response(403, json=body)

    with pytest.raises(ArtifactResolveError, match='API key has expired'):
        _run(handler).use_artifact('llama-sft:best')


def test_without_a_sync_process_log_and_use_go_through_a_thread(monkeypatch):
    threads: List[Any] = []
    monkeypatch.setattr(
        Op, '_in_background', lambda self, fn, *a: threads.append((fn, a))
    )
    sent: List[Any] = []

    def handler(request):
        sent.append(request.url.path)
        if request.url.path.endswith('/use') and len(sent) == 1:
            raise httpx.ConnectError('down', request=request)
        return httpx.Response(200, json={'created': True, 'version': VERSION})

    run = _run(handler)  # no sync manager: legacy mode
    run.log_artifact('mix', 'm', config={'a': 1})
    assert sent == []  # returned before anything was sent
    run.use_artifact(uri='gs://b/in/')
    for fn, args in threads:
        fn(*args)
    assert sent == [
        '/api/artifacts/use',  # the quick attempt, which failed
        '/api/artifacts/log',
        '/api/artifacts/use',  # retried once from the thread
    ]


def test_a_database_error_while_queueing_does_not_end_training(caplog):
    import sqlite3

    sync = MagicMock()
    sync.enqueue_artifact.side_effect = sqlite3.OperationalError('database is locked')
    sync.enqueue_artifact_use.side_effect = sqlite3.OperationalError('locked')
    run = _run(lambda r: httpx.Response(503), sync_manager=sync)
    with caplog.at_level(logging.WARNING):
        run.log_artifact('ckpt', 'checkpoint', uri='gs://b/ckpt/')
        run.use_artifact(uri='gs://b/in/')  # 503 -> queued -> locked
    assert 'was not recorded: database is locked' in caplog.text


def test_the_returned_config_is_a_snapshot_of_what_was_sent():
    config = {'seed': 1}
    pending = _run(sync_manager=MagicMock()).log_artifact('mix', 'm', config=config)
    config['seed'] = 2
    assert pending.config == {'seed': 1}


def test_a_success_without_a_version_is_queued_not_raised():
    sync = MagicMock()
    run = _run(lambda r: httpx.Response(200, json={}), sync_manager=sync)
    run.use_artifact('mix', type='m', config={'a': 1})
    sync.enqueue_artifact_use.assert_called_once()
    with pytest.raises(ArtifactResolveError, match="no 'version'"):
        run.use_artifact('mix:latest')


def test_a_retryable_failure_keeps_stop_from_marking_the_run_synced(tmp_path, caplog):
    from pluto.sync.process import SyncProcessManager

    store = SyncStore(str(tmp_path / 'sync.db'))
    store.register_run('r', 'proj', 42)
    payload = {'name': 'ckpt', 'type': 't', 'uri': '/x'}
    rid = store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    store.mark_failed([rid], 'HTTP 503')
    assert store.get_pending_count('r') == 0  # why a separate check is needed

    manager = SyncProcessManager.__new__(SyncProcessManager)
    manager.store, manager.run_id, manager.db_path = store, 'r', store.db_path
    manager.settings = {'sync_process_retry_max': 5}
    manager._started = True
    manager._terminate_process = lambda timeout: None
    with caplog.at_level(logging.WARNING):
        assert manager.stop(timeout=1) is False
    assert 'not sent yet' in caplog.text and 'pluto sync' in caplog.text
    synced = store.conn.execute("SELECT fully_synced FROM runs WHERE run_id = 'r'")
    assert synced.fetchone()[0] == 0


def test_the_shutdown_drain_does_not_report_success_after_a_failed_retry(
    tmp_path, caplog
):
    from pluto.sync.process import _flush_remaining

    store = SyncStore(str(tmp_path / 'sync.db'))
    config = {'format': 'json', 'text': '{}'}
    rid = store.enqueue(
        'r', RecordType.ARTIFACT, {'name': 'm', 'type': 't', 'config': config}, 1
    )
    store.mark_failed([rid], 'HTTP 503')
    uploader = _uploader(lambda request: httpx.Response(503))
    log = logging.getLogger('test-drain')
    with caplog.at_level(logging.INFO, logger='test-drain'):
        _flush_remaining(store, uploader, log, timeout=6.0, max_retries=10)
    assert 'All records synced successfully' not in caplog.text
    assert 'NOT uploaded' in caplog.text


# ------------------------------------------------- second review (ae74ba1)


def test_numpy_scalars_are_numbers_and_numpy_nan_is_still_rejected():
    np = pytest.importorskip('numpy')
    assert json.loads(
        config_input({'seed': np.int64(1), 'lr': np.float32(0.5)})['text']
    ) == {
        'lr': 0.5,
        'seed': 1,
    }
    with pytest.raises(ValueError, match='NaN or Infinity'):
        config_input({'lr': np.float32('nan')})


def test_metadata_and_step_are_queued_as_plain_json():
    np = pytest.importorskip('numpy')
    sync = MagicMock()
    run = _run(sync_manager=sync)
    metadata = {'loss': np.float32(0.25), 'val': float('nan'), 'tags': ('a',)}
    pending = run.log_artifact(
        'ckpt', 'checkpoint', uri='gs://b/ckpt/', step=np.int64(100), metadata=metadata
    )
    payload = sync.enqueue_artifact.call_args.args[0]
    json.dumps(payload, allow_nan=False)  # what store.enqueue does, minus NaN
    assert payload['step'] == 100 and isinstance(payload['step'], int)
    assert payload['metadata'] == {'loss': 0.25, 'val': 'nan', 'tags': ['a']}
    metadata['loss'] = 1.0
    pending.metadata['val'] = 'changed'
    assert payload['metadata']['val'] == 'nan'  # independent of both


def test_bad_step_and_metadata_fail_at_the_call():
    run = _run(sync_manager=MagicMock())
    for step in (-1, 1.5, '10', True):
        with pytest.raises(ValueError, match='step'):
            run.log_artifact('ckpt', 'checkpoint', uri='/x', step=step)
    with pytest.raises(ValueError, match='metadata'):
        run.log_artifact('ckpt', 'checkpoint', uri='/x', metadata=['not', 'a dict'])
    with pytest.raises(ValueError, match='64 KB'):
        run.log_artifact('ckpt', 'checkpoint', uri='/x', metadata={'x': 'y' * 70_000})


def test_linked_directories_are_followed_and_cycles_make_it_unverified(tmp_path):
    shards = tmp_path / 'volume' / 'shards'
    shards.mkdir(parents=True)
    (shards / 's0.bin').write_bytes(b'hello world')
    ds = tmp_path / 'ds'
    ds.mkdir()
    (ds / 'index.json').write_bytes(b'{}')
    os.symlink(shards, ds / 'shards')
    uris = [e['uri'] for e in observe(str(ds)).entries]
    assert uris == [str(ds / 'index.json'), str(ds / 'shards' / 's0.bin')]

    os.symlink(ds, ds / 'loop')
    seen = observe(str(ds))
    assert seen.entries is None and 'already listed' in seen.note


def test_a_broken_link_makes_the_path_unverified(tmp_path):
    (tmp_path / 'a.bin').write_bytes(b'x')
    os.symlink(tmp_path / 'gone.bin', tmp_path / 'b.bin')
    assert observe(str(tmp_path)).entries is None


def test_a_use_pluto_did_not_answer_is_reported_unverified(caplog):
    def down(request):
        raise httpx.ConnectError('down', request=request)

    run = _run(down, sync_manager=MagicMock())
    with caplog.at_level(logging.WARNING):
        used = run.use_artifact(uri='gs://b/in/', on_mismatch='error')
    assert used.verification == 'unverified'
    assert "on_mismatch='error' could not stop" in caplog.text

    def resolve_only(request):
        if request.url.path.endswith('/resolve'):
            return httpx.Response(200, json={'version': VERSION})
        return httpx.Response(503)

    used = _run(resolve_only, sync_manager=MagicMock()).use_artifact('llama-sft:best')
    assert used.version == VERSION['version'] and used.verification == 'unverified'


def test_teardown_waits_for_legacy_artifact_sends(caplog):
    import threading

    run = _run()
    release = threading.Event()
    done: List[bool] = []

    def send():
        release.wait(5)
        done.append(True)

    run._in_background(send)
    threading.Timer(0.2, release.set).start()
    run._join_artifact_threads(timeout=5)
    assert done == [True]

    stuck = threading.Event()
    run._in_background(stuck.wait, 5)
    with caplog.at_level(logging.WARNING):
        run._join_artifact_threads(timeout=0.1)
    assert '1 artifact record(s) were still being sent' in caplog.text
    stuck.set()


# ------------------------------------------------- CodeRabbit follow-ups


def test_malformed_success_bodies_are_request_errors_not_crashes():
    sync = MagicMock()

    def bad_resolve(request):
        return httpx.Response(200, json={'version': {}})

    with pytest.raises(ArtifactResolveError, match='no id'):
        _run(bad_resolve, sync_manager=sync).use_artifact('llama-sft:best')

    def bad_status(request):
        body = {'version': VERSION, 'verification': {'status': 1}}
        return httpx.Response(200, json=body)

    used = _run(bad_status, sync_manager=sync).use_artifact(uri='gs://b/in/')
    assert used.verification == 'unverified'  # handled like an outage
    sync.enqueue_artifact_use.assert_called_once()


def test_a_ref_use_rejected_for_good_is_not_queued(caplog):
    def handler(request):
        if request.url.path.endswith('/resolve'):
            return httpx.Response(200, json={'version': VERSION})
        return httpx.Response(409, json={'error': 'Run is not in this project'})

    sync = MagicMock()
    with caplog.at_level(logging.WARNING):
        used = _run(handler, sync_manager=sync).use_artifact('llama-sft:best')
    sync.enqueue_artifact_use.assert_not_called()
    assert 'was not recorded: Run is not in this project' in caplog.text
    assert used.verification == 'unverified'
    reason = used.verification_detail['reason'][0]
    assert reason.startswith('Pluto rejected it') and 'in time' not in reason


def test_a_ref_use_that_fails_says_it_will_be_retried(caplog):
    def handler(request):
        if request.url.path.endswith('/resolve'):
            return httpx.Response(200, json={'version': VERSION})
        return httpx.Response(503)

    sync = MagicMock()
    with caplog.at_level(logging.WARNING):
        _run(handler, sync_manager=sync).use_artifact('llama-sft:best')
    sync.enqueue_artifact_use.assert_called_once()
    assert 'failed and will be retried' in caplog.text
    assert 'recorded later' not in caplog.text


def test_a_legacy_retry_without_a_connection_warns(caplog):
    run = _run()
    run.settings._op_id = None
    with caplog.at_level(logging.WARNING):
        run._use_now({'uri': 'gs://b/in/'})
    assert 'not recorded: this run is not connected' in caplog.text


def test_a_root_that_cannot_be_read_is_unverified_not_empty(tmp_path, monkeypatch):
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if str(path) == str(tmp_path / 'ckpt'):
            raise PermissionError('denied: ckpt')
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(entries_mod.os, 'stat', stat)
    seen = observe(str(tmp_path / 'ckpt'))
    assert seen.entries is None and 'denied' in seen.note
    assert observe(str(tmp_path / 'missing')).entries == []
    (tmp_path / 'file').write_bytes(b'x')
    assert observe(str(tmp_path / 'file' / 'below')).entries == []  # NotADirectoryError


def test_pluto_sync_does_not_report_success_with_unsent_or_abandoned_artifacts(
    tmp_path, monkeypatch
):
    from pluto.sync import process as process_mod

    def run_sync(handler):
        monkeypatch.setattr(
            process_mod, '_SyncUploader', lambda settings, log: _uploader(handler)
        )
        settings = {'sync_process_retry_max': 2, 'sync_process_retry_backoff': 0.0}
        return process_mod.retry_sync(store.db_path, settings, timeout=5)

    store = SyncStore(str(tmp_path / 'sync.db'))
    config = {'format': 'json', 'text': '{}'}
    payload = {'name': 'm', 'type': 't', 'config': config}
    store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    assert run_sync(lambda request: httpx.Response(503)) is False  # out of retries

    store.conn.execute('DELETE FROM sync_queue')
    rid = store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    store.mark_abandoned([rid], 'Artifact exists with another type')
    assert run_sync(lambda request: httpx.Response(200, json={})) is False

    store.conn.execute('DELETE FROM sync_queue')
    store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    ok = {'created': True, 'version': VERSION}
    assert run_sync(lambda request: httpx.Response(200, json=ok)) is True


def test_a_malformed_version_body_converts_without_raising():
    odd = dict(VERSION, aliases=1)
    version = ArtifactVersion.from_server(odd, {'status': 1, 'detail': 'x'})
    assert version.aliases == [] and version.verification is None
    assert version.verification_detail is None
    mixed = ArtifactVersion.from_server(dict(VERSION, aliases=['best', 3]))
    assert mixed.aliases == ['best']

    def resolve(request):
        return httpx.Response(200, json={'version': odd})

    run = _run(resolve, sync_manager=MagicMock())
    assert run.use_artifact('llama-sft:best').aliases == []


def test_a_row_out_of_retries_still_counts_as_unsent(tmp_path, caplog):
    from pluto.sync.process import SyncProcessManager, _flush_remaining

    store = SyncStore(str(tmp_path / 'sync.db'))
    store.register_run('r', 'proj', 42)
    config = {'format': 'json', 'text': '{}'}
    payload = {'name': 'm', 'type': 't', 'config': config}
    rid = store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    for _ in range(5):
        store.mark_failed([rid], 'HTTP 503')  # retry_count == sync_process_retry_max
    assert store.get_failed_count(max_retries=5) == 0  # no retry left...
    assert store.get_failed_count('r') == 1  # ...but still not sent

    manager = SyncProcessManager.__new__(SyncProcessManager)
    manager.store, manager.run_id, manager.db_path = store, 'r', store.db_path
    manager.settings = {'sync_process_retry_max': 5}
    manager._started = True
    manager._terminate_process = lambda timeout: None
    assert manager.stop(timeout=1) is False

    # The drain's last attempt is the one that reaches the limit.
    store.conn.execute('DELETE FROM sync_queue')
    rid = store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    store.mark_failed([rid], 'HTTP 503')
    log = logging.getLogger('test-last-attempt')
    with caplog.at_level(logging.INFO, logger='test-last-attempt'):
        _flush_remaining(
            store, _uploader(lambda r: httpx.Response(503)), log, 6.0, max_retries=2
        )
    assert store.get_failed_count(max_retries=2) == 0
    assert 'All records synced successfully' not in caplog.text
    assert 'NOT uploaded' in caplog.text


def test_pluto_sync_prints_success_only_when_nothing_was_abandoned(
    tmp_path, monkeypatch, capsys
):
    from pluto.sync import process as process_mod

    store = SyncStore(str(tmp_path / 'sync.db'))
    config = {'format': 'json', 'text': '{}'}
    payload = {'name': 'm', 'type': 't', 'config': config}
    store.enqueue('r', RecordType.ARTIFACT, payload, 1)
    lost = store.enqueue('r', RecordType.ARTIFACT, dict(payload, name='lost'), 1)
    store.mark_abandoned([lost], 'Artifact exists with another type')
    ok = {'created': True, 'version': VERSION}
    monkeypatch.setattr(
        process_mod,
        '_SyncUploader',
        lambda settings, log: _uploader(lambda r: httpx.Response(200, json=ok)),
    )
    settings = {'sync_process_retry_max': 2, 'sync_process_retry_backoff': 0.0}
    assert process_mod.retry_sync(store.db_path, settings, 5, verbose=True) is False
    out = capsys.readouterr().out
    assert 'synced successfully' not in out
    assert '1 artifact record(s) were abandoned' in out
