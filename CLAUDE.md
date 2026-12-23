# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Pluto** is a Machine Learning Operations (MLOps) framework providing experimental tracking and lifecycle management for ML models. This is the Python client library that communicates with the Pluto server infrastructure.

Note: The package was recently renamed from `mlop` to `pluto`. The `mlop` import is still supported for backward compatibility but is deprecated.

## Development Commands

### Setup
```bash
# Install dependencies (development mode)
pip install -e ".[dev,full]"

# Or using poetry
poetry install --with dev --extras full

# Deploy the wandb auto-activation .pth into site-packages.
# poetry-core's editable install doesn't copy data files, so the wandb
# import hook never fires in dev without this. Run once after install.
bash dev-install.sh
# If you test from a non-poetry env (conda, pyenv, system python), override
# the target interpreter — e.g. for base conda:
#   PYTHON=python bash dev-install.sh
```

### Testing
```bash
# Run all non-distributed tests
poetry run pytest -n auto -rs -m "not distributed" tests

# Run specific test file
poetry run pytest tests/test_basic.py

# Run specific test
poetry run pytest tests/test_basic.py::test_name

# Run distributed tests (DDP)
poetry run torchrun --standalone --nproc-per-node=2 -m pytest tests/test_pytorch.py -k test_pluto_watch_on_ddp_model -m distributed -rs
```

### Linting and Formatting
```bash
# Run all linting and formatting (recommended before commits)
bash format.sh

# Individual commands
poetry run ruff check --fix pluto mlop tests
poetry run ruff format pluto mlop tests
poetry run mypy pluto
```

### Authentication
```bash
# Login with API token
pluto login <token>

# Logout
pluto logout
```

## Architecture

### Core Components

**Op (Operation)**: Central abstraction representing a training run or experiment (pluto/op.py)
- Manages lifecycle: start, logging, finish
- Coordinates between data storage, server interface, and system monitoring
- Runs background workers for async data transmission and system monitoring

**Settings**: Configuration management (pluto/sets.py)
- Controls client behavior, API endpoints, and feature flags
- Default server: `https://pluto.trainy.ai` (production)
- Can be overridden with `host` parameter for self-hosted instances
- URL endpoints: `url_app`, `url_api`, `url_ingest`, `url_py`

**ServerInterface (iface.py)**: HTTP utility layer for Pluto server communication
- Provides HTTP client setup and retry logic
- Handles status updates, triggers, and direct API calls
- Note: Data upload (metrics, files, etc.) is handled by the sync process, not ServerInterface

**DataStore (store.py)**: Legacy local SQLite-based buffer for metrics
- Only used when sync process is disabled (legacy mode)
- Aggregates and batches data before transmission

**System (sys.py)**: System monitoring (CPU, GPU, memory, network)
- Samples hardware metrics at configurable intervals
- Supports NVIDIA GPU monitoring via nvidia-ml-py
- GPU metric format: `sys/gpu.{idx}.{device_name}.{metric}` where:
  - `idx` from `nvmlDeviceGetIndex()` - ensures unique keys for multiple GPUs of same model
  - `device_name` from `nvmlDeviceGetName()` - sanitized (lowercase, underscores)
  - Metrics: `utilization`, `memory.used`, `memory.utilization`, `power`
- Abbreviation expansion in `api.py` uses word boundaries to avoid issues (e.g., `mem` → `memory` but not inside `memory`)

### Data Types

**File types** (pluto/file.py): Image, Audio, Video, Text, Artifact
- All inherit from base `File` class
- Support both file paths and in-memory data
- Auto-detects format/extension

**Data types** (pluto/data.py): Graph, Histogram, Table
- Structured data for visualization
- Graph: network/tree visualizations
- Histogram: distribution data
- Table: tabular data with pandas-like API

### Compatibility Layer (pluto/compat/)

Integration hooks for popular ML frameworks:
- **torch.py**: PyTorch model watching (gradients, parameters, model graphs)
- **lightning.py**: PyTorch Lightning callback integration
- **transformers.py**: Hugging Face Transformers callback
- **neptune.py**: Neptune-to-Pluto migration compatibility layer

### API Communication (pluto/api.py)

Contains `make_compat_*_v1` functions that format data for server API v1:
- Converts Python objects to JSON payloads
- Handles timestamp formatting (ms conversion)
- Normalizes metric names (abbreviation expansion)

### Sync Process V2 Architecture (pluto/sync/)

The sync process is a separate spawned process that handles all network I/O for uploading data to the backend. This isolates the training process from network latency and failures.

**Key Components:**
- **SyncProcessManager** (pluto/sync/process.py): Interface for training process to enqueue data and manage sync subprocess
- **_SyncUploader** (pluto/sync/process.py): Handles HTTP uploads to server endpoints
- **SyncStore** (pluto/sync/store.py): SQLite-based storage with WAL mode for concurrent access
- **_sync_main()** (pluto/sync/process.py): Main loop running in the child process

**How it works:**
1. Training process writes metrics/files to SQLite database (fast, local)
2. Sync process reads from SQLite and uploads to backend (network I/O)
3. SQLite WAL mode allows concurrent reads/writes without blocking
4. On crash, data persists in SQLite for recovery

**Configuration:**
- `settings.sync_process_enabled` - Enable/disable sync process (default: True)
- `settings.sync_process_shutdown_timeout` - Max wait time for sync on finish (default: 30s)

**Supported Data Types:**
- Numeric metrics (int, float)
- System metrics (CPU, GPU, memory)
- Config updates
- Tags updates
- Structured data (Graph, Histogram, Table)
- Files (Image, Audio, Video, Text, Artifact)
- Console logs (stdout/stderr)

**Critical Design Decisions:**

1. **Subprocess instead of multiprocessing**: Uses `subprocess.Popen` to start `python -m pluto.sync`:
   - Avoids the `__main__` re-import problem of `multiprocessing.Process` with spawn
   - No `if __name__ == '__main__':` guard required in user scripts
   - Settings passed as JSON via CLI args (not pickle)

2. **SQLite WAL mode**: Enables concurrent access between training and sync processes
   - Training writes don't block on sync reads
   - Sync reads don't block training writes
   - Data persists even if sync process crashes

3. **FileLock for DDP**: In distributed training, multiple ranks may initialize simultaneously
   - FileLock prevents race conditions when creating the sync process
   - Only rank 0 typically needs the sync process, but all ranks may call init()

## Typical Workflow

1. **Initialize**: `pluto.init(project="name")` creates an Op instance
2. **Log**: `pluto.log({"metric": value})` queues data for transmission
3. **Watch** (optional): `pluto.watch(model)` for PyTorch model tracking
4. **Finish**: `pluto.finish()` flushes buffers and marks run complete

The Op instance is stored in `pluto.ops` list and made available globally. Background threads handle async data transmission.

### Tags Support

Tags enable categorizing and filtering runs. Tags automatically sync to the server via tRPC:

```python
# Initialize with tags
run = pluto.init(project="name", tags="experiment")
run = pluto.init(project="name", tags=["production", "v2", "baseline"])

# Add tags dynamically (syncs to server)
run.add_tags("new-feature")
run.add_tags(["validated", "ready"])

# Remove tags (syncs to server)
run.remove_tags("old-tag")
run.remove_tags(["deprecated", "archived"])
```

**Implementation details**:
- **Client-side** (pluto/op.py, pluto/init.py, pluto/api.py):
  - Tags stored as `List[str]` on Op instance
  - Duplicate tags automatically prevented
  - Initial tags sent via `POST /api/runs/create` endpoint
  - Dynamic updates sent via HTTP POST to `/api/runs/tags/update`

- **Server synchronization** (pluto/iface.py, pluto/sets.py):
  - Full tags array sent on each update (not incremental)
  - Graceful error handling (logs debug, doesn't break on failure)
  - URL: `{url_api}/api/runs/tags/update`

- **Backend integration**:
  - HTTP POST endpoint: `/api/runs/tags/update`
  - Payload: `{ "runId": <numeric_id>, "tags": [...] }`
  - Uses numeric run ID (not SQID-encoded)
  - Replaces entire tags array (idempotent)
  - See: https://github.com/Trainy-ai/server-private/pull/15

- **Neptune compatibility**:
  - Neptune compat layer uses native tags API
  - Both `add_tags()` and `remove_tags()` work seamlessly

### Artifact lineage

`run.log_artifact(name, type, uri=… | config=…)` and `run.use_artifact(ref | uri= | config=)`
record which paths and configs a run produced and used. The files stay in the user's
storage: Pluto keeps the path and a CRC32C per object. Server side:
`Trainy-ai/server-private` `/api/artifacts/*` (`web/server/routes/artifacts-openapi.ts`).

- **Checksums** (`pluto/artifacts/entries.py`): CRC32C in GCS's format (base64 of the
  4-byte big-endian value). Local files are hashed with `google-crc32c`; `gs://` objects
  are read from metadata through `google-cloud-storage`, else `gcsfs`, only if the job
  already has one; anything else is recorded by path only (unverified). Pluto's server
  never reads user storage, so this always runs in the user's process.
- **`log_artifact` never blocks**: it validates the name, reads a config file, and
  enqueues `RecordType.ARTIFACT`. The sync process reads the checksums when it sends it
  (`payloads.log_body`), so a large checkpoint is hashed off the training process.
  With the sync process disabled (legacy mode) a daemon thread reads and sends it, as
  tags and config are sent directly in that mode, without the queue's crash safety.
- **`use_artifact`**: a ref (`name:alias`) blocks on one resolve, because it must return
  the path, and raises `ArtifactResolveError` if Pluto is unreachable. By `uri=` or
  `config=`, it tries once with a 1 s timeout (`Op._ARTIFACT_USE_TIMEOUT_S`); a
  transient failure (network, 5xx, 401) is enqueued as `RecordType.ARTIFACT_USE`, or
  retried once from a daemon thread in legacy mode, so jobs that know their paths never
  depend on Pluto being up. A permanent 4xx (e.g. an unregistered path) is a warning,
  not queued. `on_mismatch='error'` raises `ArtifactChangedError` on a CHANGED/MISSING
  result. The check runs before the call returns: a metadata read for GCS, a full read
  of local files. If the request fails, nothing was compared: the returned version is
  `verification='unverified'` (`Op._not_checked`), with a warning under `'error'`; it
  does not raise.
- **Legacy-mode threads** are kept in `Op._artifact_threads` and joined (bounded by
  `sync_process_shutdown_timeout`) in `_teardown` before the interface switches to
  give-up-fast, so a final checkpoint logged just before `finish()` is still sent.
- **Inputs are made JSON-native at the call** (`config.metadata_input`, `check_step`):
  NumPy/tensor scalars become numbers; NaN in `config=` raises, NaN in `metadata=`
  becomes `'nan'`. Local scans follow linked directories (raising on a cycle) and
  gcsfs lists with `ls()` so a listing error makes the path unverified, not partial.
- **Permanent 4xx** (bad name, a name already used with another type) and "nothing at
  the path" are terminal: the record is `ABANDONED` with a warning
  (`SyncStore.mark_abandoned`), not retried forever. A persistent 401 is still retried.
  Abandoned records are reported at ERROR by `finish()` and `pluto sync`
  (`get_abandoned_records`), and a run with any is not marked synced, as with abandoned
  files. A missing `url_artifacts` raises (the record stays FAILED) rather than letting
  the uploader no-op and the record count as sent; `pluto sync` passes it explicitly.
  `get_pending_count()` counts only PENDING/IN_PROGRESS, so the completion checks also
  use `get_failed_count()` (any record type): retry loops (the shutdown drain,
  `pluto sync`) keep going while `max_retries=` leaves a row eligible, and success
  decisions (`stop()` marking the run synced, the final report, `retry_sync`'s result)
  count every FAILED row. `retry_sync` also returns False while artifact records are
  ABANDONED. Like other queue records, artifacts stop retrying after
  `sync_process_retry_max` failed flushes; the rows stay in SQLite for `pluto sync`.
- SQLite errors while enqueueing are logged, not raised, as in `log()`.
- Names, types and aliases are validated client-side with the server's rules
  (`payloads.check_name` / `check_aliases`), because a rejection in the sync process
  could only be logged.

## Important Implementation Details

### Thread Safety
- OpMonitor runs a background thread for system metrics and heartbeats
- Clean shutdown via `_stop_event` and thread joining
- Data upload is handled by sync process (separate process, not threads)

### Subprocess-based Sync Process

The sync process uses `subprocess.Popen` instead of `multiprocessing.Process` to avoid the `__main__` re-import problem:

```python
# In pluto/sync/process.py - starts as independent process
process = subprocess.Popen([
    sys.executable, '-m', 'pluto.sync',
    '--db-path', db_path,
    '--settings', json.dumps(settings_dict),
    '--parent-pid', str(os.getpid()),
])
```

**Why subprocess instead of multiprocessing:**
- `multiprocessing.Process` with spawn context re-imports `__main__`, causing user scripts to run twice
- `subprocess.Popen` starts a completely independent Python interpreter
- No `if __name__ == '__main__':` guard required in user scripts
- Settings passed via CLI args (JSON), not pickle

**The CLI entry point** (`pluto/sync/__main__.py`):
- Allows sync process to be invoked as `python -m pluto.sync`
- Parses `--db-path`, `--settings`, and `--parent-pid` arguments
- Calls `_sync_main()` with the parsed parameters

### DDP/Distributed Training Considerations

**The blocking problem:**
In DDP (DistributedDataParallel), all ranks must progress together for collective operations. If any rank blocks in `finish()`, it causes deadlock.

**What didn't work:**
- Disabling sync process entirely in DDP - loses crash-safety benefits
- Using `wait=True` in `finish()` - blocks collective operations

**What works:**
Use `wait=False` in DDP environments (same approach as SIGTERM preemption):
```python
# In Op.finish():
if _is_distributed_environment():
    self._sync_manager.stop(wait=False)  # Signal but don't block
else:
    self._sync_manager.stop(wait=True)   # Normal: wait for completion
```

**Why `wait=False` is safe:**
1. Signals sync process to finish (marks run as "finished" in DB)
2. Returns immediately without blocking
3. Sync process continues flushing data in background
4. Data preserved in SQLite if process exits before flush completes

**DDP detection** (pluto/op.py `_is_distributed_environment()`):
- Checks `torch.distributed.is_initialized()`
- Checks environment variables: `WORLD_SIZE`, `RANK`, `LOCAL_RANK`
- Checks SLURM variables: `SLURM_PROCID`, `SLURM_NTASKS`

### Neptune Compatibility Layer Notes

**Neptune is sunset as of March 2025.** The `neptune-scale` package has been removed from dev
dependencies. Neptune compat tests (`test_neptune_compat.py`) are automatically skipped via
`pytest.importorskip('neptune_scale')`. The compat layer code remains in `pluto/compat/neptune.py`
for users who still have `neptune-scale` installed and are migrating.

### Configuration Precedence
Settings can be provided via:
1. Function parameters (highest priority)
2. Settings object/dict passed to `init()`
3. Environment variables (via `setup()` function)
4. Default values in Settings class

### Environment Variables
Environment variables use the `PLUTO_*` prefix. The old `MLOP_*` prefix is supported with deprecation warnings.

**Authentication & Project:**
- `PLUTO_API_KEY` - API token for authentication (alternative to `pluto login`)
- `PLUTO_PROJECT` - Default project name (alternative to `pluto.init(project="...")`)

**Configuration:**
- `PLUTO_DEBUG_LEVEL` - Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- `PLUTO_URL_APP`, `PLUTO_URL_API`, `PLUTO_URL_INGEST`, `PLUTO_URL_PY` - Server URLs
- `PLUTO_DIR` - Staging directory for local state, including the WAL-mode sync
  SQLite DB (alternative to `pluto.init(dir="...")`). Point this at node-local
  storage when the working directory is on a network filesystem — see
  "Network filesystems" below.

**Deprecated (still supported with warnings):**
- `MLOP_API_TOKEN`, `MLOP_PROJECT`, `MLOP_DEBUG_LEVEL`, `MLOP_URL_*`, `MLOP_DIR`

### Auth failures (401) vs. server outages

401 stays in `RETRYABLE_STATUS_CODES` (`pluto/iface.py`) because token-validation
races do clear on retry. But a 401 that survives every retry means the key is
expired or revoked — a local problem that used to read like an outage in the logs
("response code 401 ... from https://pluto-api..."). Those paths now report it as
an auth failure:

- `http_401_message()` (`pluto/iface.py`) builds the single user-facing message:
  names the key source (`PLUTO_API_KEY` vs. `pluto login` keyring), says it is not
  an outage, and links the API-key page.
- **The server already says which key problem it is** — the web API returns
  `{"error": "Unauthorized", "message": "API key has expired"}` (also "has been
  revoked" / "Key not found"), and the ingest service returns `{"code": 1002,
  "message": ...}`. `_server_error_message` reads `error` first (validation
  failures put the reason there) and falls through to `message` when `error` is
  only the status phrase — see `GENERIC_ERRORS`. When a reason comes back, the
  message states it ("The server says: API key has expired."); the "most likely
  expired or been revoked" hedge is only for when the body says nothing.
  Note the server has no *stable* code for this — matching is on prose.
- Log paths must not build strings from anything read off `Settings` (it holds
  `_auth`), so they resolve the key page via `_api_page_url_from_env()`
  (`PLUTO_URL_APP`), while the raised `PlutoAuthError` carries the exact
  `settings.url_token`. Helper names avoid credential words on purpose: CodeQL's
  `py/clear-text-logging-sensitive-data` classifies a call's result as sensitive
  by callee name, and inline `# codeql[...]` suppressions are not honored here.
- `PlutoAuthError` (subclass of `PlutoRequestError`) is raised on retry
  exhaustion by `ServerInterface._try` and `_SyncUploader._post_with_retry`, so a
  key that expires *mid-run* surfaces through the sync process too. `init()`
  re-raises it verbatim rather than under "Failed to create run".
- Fire-and-forget callers (heartbeat, status update, logName registration) don't
  raise, so `_try` logs the message at CRITICAL — once per process, since the
  heartbeat fires every ~4 s.
- `login()` (`pluto/auth.py`) catches this earliest: a 401 on a pre-provided key
  is definitive, so it no longer says "token may still be valid" (5xx/network
  failures keep that softer wording).

### fd-level console capture and forked children

`FdCapture` (`pluto/_fd_capture.py`) `dup2`s a pipe over fds 1/2 so logging
handlers bound before `init()` still get uploaded. That pipe is **shared with
every process that inherits the fd** — forked DataLoader/`torch.compile`
workers, the sync subprocess, anything spawned during training — and forked
children inherit pluto's `atexit` handlers too. So a child exiting through the
normal interpreter path runs `Op.finish()` → `flush_console_buffers()` →
`FdCapture.stop()`.

Anything in `stop()` that touches the shared pipe must therefore be scoped to
the process that called `start()`:

- `stop()` is a **no-op off the owner pid**. Restoring fds and writing the
  flush sentinel are the owner's business.
- The flush sentinel **carries the owner's pid** (`_stop_sentinel()`), and the
  reader only honours its own; a foreign one is dropped from both the tee and
  the capture.

Without that scoping the failure is silent and total: the child's sentinel
lands in the shared pipe, the parent's reader sets `_enqueue_enabled = False`
and drops into tee-only drain mode, so the terminal keeps every line while the
run's console section stops dead — mid-batch, with no error anywhere. Seen on a
torchtitan job where capture died ~10 s in, exactly when inductor spun up its
compile workers. Regression tests:
`tests/test_fd_capture.py::TestForkedChildCannotDisableParentCapture`.

### NCCL environment capture

Distributed failures are almost always configuration failures, so the NCCL
environment is recorded automatically on every run — no user code change. What
is captured:

| Matched | Examples |
|---|---|
| `NCCL_*` | `NCCL_DEBUG`, `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_ALGO` |
| `TORCH_NCCL_*` | `TORCH_NCCL_ASYNC_ERROR_HANDLING`, `TORCH_NCCL_BLOCKING_WAIT` |
| `FI_*`, `OFI_*` | `FI_PROVIDER`, `FI_EFA_USE_DEVICE_RDMA` (libfabric / aws-ofi-nccl) |
| `UCX_*` | `UCX_TLS`, `UCX_NET_DEVICES` |
| Exact keys | `TORCH_DISTRIBUTED_DEBUG`, `TORCH_CPP_LOG_LEVEL`, `TORCH_SHOW_CPP_STACKTRACES`, `GLOO_SOCKET_IFNAME` |

Runs are selectable by what they ran with, since `systemMetadata.*` is an
accepted filter field:

```python
import pluto.query as pq

runs = pq.list_runs(
    'my-project',
    filters={'systemMetadata.nccl.nccl_env.NCCL_ALGO': 'Tree'},
)
```

The environment is read at `pluto.init()` time, so vars exported later — e.g.
by a launcher configuring NCCL right before `init_process_group()` — are not
recorded. (This section doubles as the user-facing description: the Docusaurus
site that would have carried it was removed in #145, and the live docs are
Mintlify, built outside this repo.)

- `collect_nccl_env()` (`pluto/sys.py`) is the single source of truth: it scans
  `NCCL_ENV_PREFIXES` (`NCCL_`, `TORCH_NCCL_`, `FI_`, `OFI_`, `UCX_`) plus the
  exact `NCCL_ENV_KEYS`, sorts, and masks credential-looking keys with
  `MASKED_VALUE`. Read at call time, never cached at import.
- **Two sinks, deliberately.** `System.get_nccl_info()` puts it in
  `systemMetadata.nccl.nccl_env` at run create (queryable via the
  `systemMetadata.` filter prefix), and `Op._log_nccl_env()` logs one line from
  `Op.start()`. The log line is not redundant: resuming ranks go through
  `/api/runs/resume`, whose payload carries **no** system info
  (`make_compat_resume_v1`), so in multi-node runs the metadata only ever
  describes the rank that created the run. The console line is per-rank, which
  is where a misconfigured worker actually shows up.
- `_log_nccl_env()` is called from `start()`, i.e. after `setup_logger()` and
  the sync manager are up, so the line is captured and uploaded. It is
  suppressed under `mode == 'noop'` and `disable_system_metrics` (backfill),
  swallows collection errors, and truncates at `NCCL_ENV_LOG_MAX_CHARS` —
  hosts with large `FI_*`/`UCX_*` sets would otherwise push multi-KB lines into
  the console stream.
- Helper naming avoids credential words (`_is_masked_key`, not
  `_is_secret_key`) for the same CodeQL reason documented under "Auth failures"
  above: `py/clear-text-logging-sensitive-data` classifies a call's result by
  callee name, and this result *is* logged.

### wandb `.pth` hook: keep the startup path stdlib-only

`zzzz_pluto_wandb_hook.pth` runs on **every** interpreter start in an env with
pluto-ml installed (`pip`, `python -c 1`, everything), so whatever it imports
is loaded into every Python process. It therefore imports the top-level
`_pluto_wandb_hook` module, not `pluto._wandb_hook`: any `pluto.*` import runs
`pluto/__init__.py` first, which pulls in httpx, numpy, Pillow, keyring, etc.
(~250ms per process, and a compromised dependency would run at startup rather
than on `import pluto`). `pluto` is loaded only when `import wandb` runs and
credentials are present. Guarded by
`tests/test_wandb_hook_unit.py::TestStartupFootprint` and
`tests/test_wandb_pth_integration.py::test_pth_does_not_import_pluto_at_startup`.

### Network Filesystems (NFS/Lustre/SMB) and SQLite WAL

The sync DB uses SQLite WAL mode (`pluto/sync/store.py`), which relies on POSIX
byte-range locking plus a shared `-shm` mmap. These don't work reliably on
network filesystems, where the lock handoff degrades into `SQLITE_PROTOCOL`
("locking protocol") races — surfacing as repeated `Transient SQLite error
(will retry): locking protocol` warnings and badly throttled logging.

- **Fix:** put the staging dir on node-local disk via `pluto.init(dir=...)` or
  `PLUTO_DIR` (e.g. `/tmp`, node-local NVMe). `init()` emits a one-time warning
  (Linux-only, best-effort) when it detects the staging dir on a network mount;
  detection lives in `pluto/_fs.py` (`is_network_fs` / `get_fs_type`, parsed
  from `/proc/self/mountinfo`).
- **Resilience:** `_retry_on_locked` (`pluto/sync/store.py`) treats `locked`,
  `locking protocol`, and `busy` as transient and retries with bounded
  exponential backoff *plus jitter* (jitter avoids the training and sync
  processes backing off in lockstep). `busy_timeout` is kept short
  (`DEFAULT_BUSY_TIMEOUT_MS`) on purpose: it sits *under* the app-level retry,
  so a long timeout stacks per attempt and stalls writes (this stacking is what
  caused a ~50s/batch regression).

### Testing Notes
- Tests run against production server by default
- Requires authentication via `PLUTO_API_KEY` environment variable
- Tests marked with `@pytest.mark.distributed` require multi-rank torch setup
- Use `HAS_TORCH`, `HAS_MATPLOTLIB` flags for optional dependency tests
- Neptune compat tests are automatically skipped (`neptune-scale` removed from dev deps)

### File Streaming
- Files are uploaded to pre-signed URLs obtained from server
- Chunked upload with retry logic
- Configurable via `x_file_stream_*` settings

### Versioning
- Version defined in `pyproject.toml` and `pluto/__init__.py`
- Git commit SHA embedded in builds for traceability

## Lessons Learned (PR #27 - Sync Process V2)

### What Worked Well

1. **SQLite WAL mode for IPC**: Using SQLite with WAL mode as the communication layer between training and sync processes works excellently. It's fast, reliable, and provides crash-safety for free.

2. **`wait=False` shutdown pattern**: For environments that can't block (DDP, preemption), signaling the sync process without waiting is the right approach. Data is preserved in SQLite.

3. **subprocess.Popen instead of multiprocessing.Process**: Using `subprocess.Popen` to start `python -m pluto.sync` avoids the `__main__` re-import problem entirely. No `if __name__ == '__main__':` guard required.

### What Didn't Work

1. **Disabling sync process in DDP**: Initial approach was to fall back to thread-based implementation in DDP. This loses the crash-safety benefits. Better solution: use `wait=False`.

2. **multiprocessing.Process with spawn**: The spawn context re-imports `__main__`, causing user scripts to run twice if they don't have `if __name__ == '__main__':` guards. Solution: use subprocess.Popen instead.

3. **Same shutdown timeout for all contexts**: Neptune compat has 5s timeout, sync process has 30s. These conflict. Solution: use a shorter shutdown timeout (3s) for Neptune compat.

### Performance Characteristics

- **Per-log overhead**: ~2-3ms for SQLite write (vs ~0ms for in-memory queue)
- **Worst-case behavior**: Much better - network issues don't block training
- **Memory**: Lower - data stored in SQLite, not Python memory
- **Crash recovery**: Data persists in SQLite for later upload

### Debugging Tips

1. **Hanging in DDP?** Check if `finish()` is blocking. Use `wait=False` for distributed environments.

2. **Data not uploading?** Check SQLite database in the run directory. Use `sqlite3` to inspect pending data.

3. **CI tests hanging?** Often caused by sync process shutdown blocking. Check timeout values and distributed detection.

4. **Sync process not starting?** Check if `python -m pluto.sync` can be invoked manually. Check subprocess stderr for errors.

## AI Skills for Experiment Tracking

Claude Code skills are defined in `.claude/skills/` and provide guided code generation for common Pluto experiment tracking patterns. Each skill contains API patterns, code templates, and guidelines that Claude uses when helping users draft experiment tracking code.

### Available Skills

| Skill | File | Use Case |
|-------|------|----------|
| **experiment-setup** | `.claude/skills/experiment-setup/SKILL.md` | Scaffold a new training script with Pluto tracking from scratch |
| **pytorch-tracking** | `.claude/skills/pytorch-tracking/SKILL.md` | Integrate Pluto into PyTorch training (model watching, metrics, images, checkpoints) |
| **lightning-tracking** | `.claude/skills/lightning-tracking/SKILL.md` | Use `MLOPLogger` with PyTorch Lightning Trainer |
| **transformers-tracking** | `.claude/skills/transformers-tracking/SKILL.md` | Add `PlutoCallback` to HuggingFace Transformers Trainer |
| **distributed-tracking** | `.claude/skills/distributed-tracking/SKILL.md` | Track experiments in DDP/multi-node/SLURM environments |
| **hyperparam-sweep** | `.claude/skills/hyperparam-sweep/SKILL.md` | Run grid/random hyperparameter searches with tracked runs |
| **metrics-and-media** | `.claude/skills/metrics-and-media/SKILL.md` | Log images, audio, video, tables, histograms, artifacts, and custom data |

### When to Use Skills

Claude should consult the relevant skill file when a user asks to:
- "Set up experiment tracking for my project" → `experiment-setup`
- "Add Pluto to my PyTorch script" → `pytorch-tracking`
- "Track my Lightning training" → `lightning-tracking`
- "Log metrics from HuggingFace fine-tuning" → `transformers-tracking`
- "Track my distributed/DDP training" → `distributed-tracking`
- "Run a hyperparameter sweep" → `hyperparam-sweep`
- "Log images/audio/tables/checkpoints" → `metrics-and-media`
