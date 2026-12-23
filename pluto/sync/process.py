"""
Sync process implementation for Pluto.

This module implements a separate process that handles all network I/O
to the Pluto backend. The training process writes to a local SQLite
database, and this sync process reads from it and uploads to the server.

Key design principles:
1. Use spawn (not fork) to avoid CUDA/threading issues
2. Monitor parent PID - exit gracefully if orphaned
3. Durable: all data goes to disk first
4. Never block the training process
"""

import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from filelock import FileLock
except ImportError:
    # Fallback for environments without filelock
    FileLock = None  # type: ignore[misc, assignment]

from ..iface import (
    RETRYABLE_STATUS_CODES,
    PlutoAuthError,
    PlutoRequestError,
    _server_error_message,
    http_401_message,
)
from .store import FileRecord, RecordType, SyncRecord, SyncStore

# Type alias for subprocess
ProcessType = subprocess.Popen

logger = logging.getLogger(__name__)

# A file that has been failing for longer than this is escalated to WARNING
# on every subsequent failed attempt, so a run in trouble is visible while
# it is still fixable.
FILE_RETRY_ESCALATION_SECONDS = 60.0


@dataclass
class FileUploadResult:
    """Outcome of one upload attempt for one file.

    terminal=True means retrying can never succeed (non-retryable 4xx from
    the server, or the staged file is gone from disk) — the record should be
    abandoned loudly. terminal=False failures are transient and must keep
    retrying: with a durable SQLite queue behind a long-lived process, a
    retry-count cap only converts network blips into silent data loss.
    """

    success: bool
    terminal: bool = False
    error: str = ''


def _abandoned_records_message(records: List[SyncRecord], db_path: str) -> str:
    names = ', '.join(
        repr(r.payload.get('name') or r.payload.get('target', {}).get('uri') or r.id)
        for r in records[:10]
    )
    return (
        f'{len(records)} artifact record(s) were permanently abandoned after '
        f'terminal errors and will NOT appear on the server: {names}. See '
        f'error_message in {db_path} for reasons.'
    )


class _TerminalUploadError(Exception):
    """An upload failure that retrying can never fix."""


class SyncState(str, Enum):
    """Process coordination states."""

    RUNNING = 'running'
    FINISHING = 'finishing'
    FINISHED = 'finished'
    FAILED = 'failed'


class SyncProcessManager:
    """
    Manages the sync process lifecycle from the training process side.

    This class provides the interface for:
    - Starting/stopping the sync process
    - Enqueuing data for upload
    - Checking sync status
    - Waiting for sync completion
    """

    def __init__(
        self,
        run_id: str,
        project: str,
        settings_dict: Dict[str, Any],
        db_path: Optional[str] = None,
    ) -> None:
        self.run_id = run_id
        self.project = project
        self.settings = settings_dict

        # Determine database path
        if db_path:
            self.db_path = db_path
        else:
            base_dir = settings_dict.get('dir', os.getcwd())
            tag = settings_dict.get('tag', 'pluto')
            run_dir = Path(base_dir) / f'.{tag}' / project / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = str(run_dir / 'sync.db')

        # Step counter for system metrics (increments each sample)
        self._sys_step = 0

        # Initialize store
        self.store = SyncStore(self.db_path, parent_pid=os.getpid())
        self.store.register_run(
            run_id=run_id,
            project=project,
            op_id=settings_dict.get('_op_id'),
            parent_pid=os.getpid(),
            config=settings_dict.get('_config'),
        )

        # Process handle
        self._process: Optional[ProcessType] = None
        self._started = False

    def start(self) -> None:
        """Start the sync process."""
        if self._started:
            return

        # Use file lock for DDP coordination to prevent race conditions
        # where multiple ranks might try to start sync processes simultaneously
        lock_file = Path(self.db_path).parent / '.sync.lock'

        if FileLock is not None:
            lock = FileLock(str(lock_file), timeout=10)
            with lock:
                self._start_or_attach()
        else:
            # Fallback without locking (less safe for DDP)
            logger.debug('filelock not available, proceeding without DDP lock')
            self._start_or_attach()

    def _start_or_attach(self) -> None:
        """Start a new sync process or attach to an existing one."""
        if self._started:
            return

        # Check for existing sync process (DDP coordination)
        existing_pid = self._get_existing_sync_pid()
        if existing_pid and _is_process_alive(existing_pid):
            logger.info(f'Using existing sync process (PID: {existing_pid})')
            self._started = True
            return

        # Start new sync process using subprocess.Popen
        # This avoids the __main__ re-import issue of multiprocessing.Process
        self._process = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'pluto.sync',
                '--db-path',
                str(self.db_path),
                '--settings',
                json.dumps(self.settings),
                '--parent-pid',
                str(os.getpid()),
            ],
            stdin=subprocess.DEVNULL,  # Don't inherit stdin
            # stdout/stderr inherit from parent (visible in terminal)
        )

        # Record PID for DDP coordination
        self._record_sync_pid(self._process.pid)
        self._started = True

        logger.info(f'Started sync process (PID: {self._process.pid})')

    def stop(
        self,
        timeout: Optional[float] = None,
        wait: bool = True,
    ) -> bool:
        """
        Stop the sync process gracefully.

        Args:
            timeout: Max time to wait for sync. None uses settings default.
            wait: If True (default), block until sync completes or timeout.
                  If False, signal shutdown but don't wait (for preemption).

        Returns:
            True if sync completed (or wait=False), False if timed out.
        """
        if not self._started:
            return True

        # Signal finish to sync process
        self.store.mark_run_finished(self.run_id)

        if not wait:
            # Preemption/DDP mode: signal shutdown and terminate process
            # This prevents blocking in torchrun which waits for child processes
            pending = self.store.get_pending_count(self.run_id)
            logger.info(
                f'Signaled sync shutdown (not waiting). '
                f'{pending} records pending, data preserved in {self.db_path}'
            )
            # Send SIGTERM to sync process so it exits gracefully
            # This is critical for DDP where torchrun waits for all children
            if self._process is not None and self._process.poll() is None:
                try:
                    self._process.terminate()
                    logger.debug('Sent SIGTERM to sync process')
                except Exception as e:
                    logger.debug(f'Failed to terminate sync process: {e}')
            return True

        # Normal mode: wait for sync to complete
        timeout = timeout or self.settings.get('sync_process_shutdown_timeout', 30.0)

        drained = False
        start = time.time()
        while time.time() - start < timeout:
            # Records AND file uploads: declaring success on the metrics
            # queue alone silently dropped still-pending file payloads.
            pending = self.get_pending_count()
            if pending == 0:
                drained = True
                break
            time.sleep(0.1)

        if not drained:
            pending = self.get_pending_count()
            logger.warning(
                f'Sync process did not complete within {timeout}s, '
                f'{pending} records pending. Data preserved in {self.db_path}'
            )

        # ABANDONED rows are excluded from the pending count (retrying them
        # is pointless), but they ARE lost data — a drain that ends with
        # abandoned files must not be reported as success.
        abandoned = self._report_abandoned_files()
        abandoned_records = self._report_abandoned_records()
        unsent = self._report_unsent_records()
        completed = drained and not abandoned and not abandoned_records and not unsent
        if completed:
            self.store.mark_run_synced(self.run_id)
            logger.info('Sync process completed successfully')

        # The data is flushed, but the sync process is a persistent daemon: its
        # main loop only breaks on SIGTERM or when the PARENT dies. If we just
        # return here it keeps running until *this* process exits. A long-lived
        # caller that spawns one sync process per run (e.g. a bulk pluto.migrate
        # load of hundreds of runs in a single invocation) would then accumulate
        # one live subprocess per run and exhaust memory. Terminate it now so its
        # lifetime is scoped to the run, not to the whole caller.
        self._terminate_process(timeout)
        return completed

    def _report_abandoned_files(self) -> List['FileRecord']:
        """Surface permanently-abandoned file uploads at ERROR.

        Returns the abandoned records so callers can treat their presence
        as a failed sync.
        """
        try:
            abandoned = self.store.get_abandoned_files(self.run_id)
        except Exception:
            return []
        if not abandoned:
            return []
        names = ', '.join(f'"{f.log_name}"' for f in abandoned[:10])
        logger.error(
            f'{len(abandoned)} file(s) were permanently abandoned after '
            f'terminal upload errors and will NOT appear on the server: '
            f'{names}. See error_message in {self.db_path} for reasons.'
        )
        return abandoned

    def _report_abandoned_records(self) -> List['SyncRecord']:
        """Surface artifact logs and uses that were permanently abandoned, at ERROR."""
        try:
            abandoned = self.store.get_abandoned_records(self.run_id)
        except Exception:
            return []
        if abandoned:
            logger.error(_abandoned_records_message(abandoned, self.db_path))
        return abandoned

    def _report_unsent_records(self) -> int:
        """Warn about records that failed transiently and are not sent yet."""
        try:
            unsent = self.store.get_failed_count(self.run_id)
        except Exception:
            return 0
        if unsent:
            logger.warning(
                f'{unsent} record(s) failed to upload and are not sent yet; they '
                f'are kept in {self.db_path}. Run `pluto sync {self.db_path}` to '
                f'retry.'
            )
        return unsent

    def _terminate_process(self, timeout: float) -> None:
        """SIGTERM the sync subprocess and reap it, escalating to SIGKILL.

        Safe to call after the data flush above: the process drains (a no-op
        when pending is already 0), closes its clients, and exits. Bounded so a
        subprocess that hangs on exit can't stall the caller.
        """
        proc = self._process
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=max(5.0, min(timeout, 30.0)))
            except subprocess.TimeoutExpired:
                logger.warning('Sync process did not exit on SIGTERM; killing it')
                proc.kill()
                proc.wait(timeout=5)
        except Exception as e:
            logger.debug(f'Failed to terminate sync process: {e}')

    def enqueue_metrics(
        self,
        metrics: Dict[str, Any],
        timestamp_ms: int,
        step: int,
    ) -> None:
        """Enqueue metrics for upload."""
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.METRIC,
            payload=metrics,
            timestamp_ms=timestamp_ms,
            step=step,
        )
        # Update heartbeat to show we're alive
        self.store.heartbeat(self.run_id)

    def enqueue_metrics_batch(
        self,
        items: List[Tuple[Dict[str, Any], int, int]],
    ) -> None:
        """Enqueue many metric groups in one SQLite transaction.

        ``items`` are ``(metrics, timestamp_ms, step)`` tuples. Used by
        backfill tooling (pluto.migrate) where per-group ``enqueue_metrics``
        transactions would dominate replay time.
        """
        if not items:
            return
        self.store.enqueue_batch(
            [
                (self.run_id, RecordType.METRIC, metrics, timestamp_ms, step)
                for metrics, timestamp_ms, step in items
            ]
        )
        self.store.heartbeat(self.run_id)

    def enqueue_config(self, config: Dict[str, Any], timestamp_ms: int) -> None:
        """Enqueue config update for upload."""
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.CONFIG,
            payload=config,
            timestamp_ms=timestamp_ms,
        )

    def enqueue_tags(self, tags: List[str], timestamp_ms: int) -> None:
        """Enqueue tags update for upload."""
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.TAGS,
            payload={'tags': tags},
            timestamp_ms=timestamp_ms,
        )

    def enqueue_artifact(self, payload: Dict[str, Any], timestamp_ms: int) -> None:
        """Enqueue an artifact version this run produced (run.log_artifact).

        The sync process collects the entries (CRC32C from local bytes or GCS
        metadata) when it sends it, so the training process never waits on that.
        """
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.ARTIFACT,
            payload=payload,
            timestamp_ms=timestamp_ms,
        )

    def enqueue_artifact_use(self, payload: Dict[str, Any], timestamp_ms: int) -> None:
        """Enqueue a use by path or config that could not be recorded right away."""
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.ARTIFACT_USE,
            payload=payload,
            timestamp_ms=timestamp_ms,
        )

    def enqueue_data(
        self,
        log_name: str,
        data_type: str,
        data_dict: Union[Dict[str, Any], str],
        timestamp_ms: int,
        step: Optional[int] = None,
    ) -> None:
        """
        Enqueue structured data (Graph, Histogram, Table) for upload.

        Args:
            log_name: The key used in pluto.log()
            data_type: Type name (GRAPH, HISTOGRAM, TABLE)
            data_dict: Serialized data from Data.to_dict()
            timestamp_ms: Timestamp in milliseconds
            step: Optional step number
        """
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.DATA,
            payload={
                'log_name': log_name,
                'data_type': data_type,
                'data': data_dict,
            },
            timestamp_ms=timestamp_ms,
            step=step,
        )

    def enqueue_system_metrics(
        self,
        metrics: Dict[str, Any],
        timestamp_ms: int,
    ) -> None:
        """Enqueue system metrics for upload."""
        self._sys_step += 1
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.SYSTEM,
            payload=metrics,
            timestamp_ms=timestamp_ms,
            step=self._sys_step,
        )

    def enqueue_console_log(
        self,
        message: str,
        log_type: str,
        timestamp_ms: int,
        line_number: int,
    ) -> None:
        """Enqueue console log message for upload."""
        self.store.enqueue(
            run_id=self.run_id,
            record_type=RecordType.CONSOLE,
            payload={
                'message': message,
                'logType': log_type,
                'lineNumber': line_number,
            },
            timestamp_ms=timestamp_ms,
            step=line_number,
        )

    def enqueue_console_batch(
        self,
        lines: List[tuple],
    ) -> None:
        """Enqueue a batch of console log lines in a single transaction.

        Args:
            lines: List of (message, log_type, timestamp_ms, line_number) tuples.
        """
        if not lines:
            return
        records = [
            (
                self.run_id,
                RecordType.CONSOLE,
                {
                    'message': message,
                    'logType': log_type,
                    'lineNumber': line_number,
                },
                timestamp_ms,
                line_number,
            )
            for message, log_type, timestamp_ms, line_number in lines
        ]
        self.store.enqueue_batch(records)

    def enqueue_file(
        self,
        local_path: str,
        file_name: str,
        file_ext: str,
        file_type: str,
        file_size: int,
        log_name: str,
        timestamp_ms: int,
        step: Optional[int] = None,
        caption: Optional[str] = None,
        annotations: Optional[str] = None,
        sample_index: int = 0,
    ) -> None:
        """
        Enqueue a file for upload.

        The file should already exist on disk at local_path.
        The sync process will handle getting presigned URLs and uploading.
        """
        self.store.enqueue_file(
            run_id=self.run_id,
            local_path=local_path,
            file_name=file_name,
            file_ext=file_ext,
            file_type=file_type,
            file_size=file_size,
            log_name=log_name,
            timestamp_ms=timestamp_ms,
            step=step,
            caption=caption,
            annotations=annotations,
            sample_index=sample_index,
        )
        # Update heartbeat to show we're alive
        self.store.heartbeat(self.run_id)

    def get_pending_count(self) -> int:
        """Get count of pending records (metrics + files)."""
        return self.store.get_pending_count(
            self.run_id
        ) + self.store.get_pending_file_count(self.run_id)

    def heartbeat(self) -> None:
        """Send heartbeat to indicate training process is alive."""
        self.store.heartbeat(self.run_id)

    def close(self) -> None:
        """Close the store connection."""
        self.store.close()

    def _get_existing_sync_pid(self) -> Optional[int]:
        """Get PID of existing sync process from lock file."""
        lock_file = Path(self.db_path).parent / '.sync.pid'
        if lock_file.exists():
            try:
                pid = int(lock_file.read_text().strip())
                return pid
            except (ValueError, OSError):
                pass
        return None

    def _record_sync_pid(self, pid: Optional[int]) -> None:
        """Record sync process PID in lock file."""
        if pid is None:
            return
        lock_file = Path(self.db_path).parent / '.sync.pid'
        try:
            lock_file.write_text(str(pid))
        except OSError:
            pass


def _is_process_alive(pid: int) -> bool:
    """Check if process is alive."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ============================================================================
# Sync Process Main (runs in separate spawned process)
# ============================================================================


def _sync_main(
    db_path: str,
    settings_dict: Dict[str, Any],
    parent_pid: int,
) -> None:
    """
    Main entry point for sync process.

    This runs in a separate process (spawned, not forked).
    """
    # Set up logging
    log_level = settings_dict.get('x_log_level', logging.INFO)
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s [pluto-sync] %(levelname)s: %(message)s',
    )
    log = logging.getLogger('pluto-sync')

    # Suppress verbose httpx request logging (HTTP Request: POST ... "HTTP/2 200 OK")
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)

    log.info(f'Sync process started (parent PID: {parent_pid})')

    # Set up signal handlers
    shutdown_requested = {'value': False}

    def handle_signal(signum: int, frame: Any) -> None:
        sig_name = 'SIGTERM' if signum == signal.SIGTERM else 'SIGINT'
        log.info(f'Received {sig_name}, initiating graceful shutdown')
        shutdown_requested['value'] = True

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    # Connect to store
    try:
        store = SyncStore(db_path, parent_pid=parent_pid)
    except Exception as e:
        log.error(f'Failed to open sync store: {e}')
        sys.exit(1)

    # Create uploader
    uploader = _SyncUploader(settings_dict, log)

    # Timing settings
    flush_interval = settings_dict.get('sync_process_flush_interval', 1.0)
    orphan_timeout = settings_dict.get('sync_process_orphan_timeout', 10.0)
    max_retries = settings_dict.get('sync_process_retry_max', 5)
    retry_backoff = settings_dict.get('sync_process_retry_backoff', 2.0)
    shutdown_timeout = settings_dict.get('sync_process_shutdown_timeout', 30.0)
    batch_size = settings_dict.get('sync_process_batch_size', 100)
    file_batch_size = settings_dict.get('sync_process_file_batch_size', 10)

    parent_check_interval = 5.0
    cleanup_interval = 300.0  # Clean up completed records every 5 minutes
    health_interval = 60.0  # Log health diagnostics every 60 seconds
    last_parent_check = time.time()
    last_flush = time.time()
    last_cleanup = time.time()
    last_health = time.time()

    try:
        while not shutdown_requested['value']:
            try:
                # Check if parent is alive
                if time.time() - last_parent_check > parent_check_interval:
                    if not _is_process_alive(parent_pid):
                        log.warning('Parent process died, flushing and exiting')
                        _flush_remaining(
                            store, uploader, log, shutdown_timeout, max_retries
                        )
                        return
                    last_parent_check = time.time()

                # Check for orphaned runs
                orphaned = store.get_orphaned_runs(orphan_timeout)
                for run_id in orphaned:
                    log.info(f'Detected orphaned run: {run_id}')
                    store.mark_run_finished(run_id)

                # Check for finished runs that need final flush
                unsynced = store.get_unsynced_runs()
                for run_info in unsynced:
                    if run_info['finished'] and run_info['pending_count'] == 0:
                        store.mark_run_synced(run_info['run_id'])
                        log.info(f'Run {run_info["run_id"]} fully synced')

                # Periodic flush
                if time.time() - last_flush > flush_interval:
                    synced = _sync_batch(
                        store,
                        uploader,
                        log,
                        max_retries,
                        batch_size,
                        file_batch_size,
                        backoff_base=retry_backoff,
                    )
                    if synced:
                        log.debug(f'Synced batch of {synced} records')
                    last_flush = time.time()

                # Periodic cleanup of completed records to prevent
                # unbounded table growth over long training runs
                if time.time() - last_cleanup > cleanup_interval:
                    deleted = store.cleanup_completed(
                        older_than_seconds=cleanup_interval
                    )
                    if deleted:
                        log.debug(f'Cleaned up {deleted} completed records')
                    last_cleanup = time.time()

                # Periodic health diagnostics — makes degradation
                # visible in logs before it escalates to failures
                if time.time() - last_health > health_interval:
                    try:
                        h = store.get_health_stats()
                        log.debug(
                            'Health: pending=%d in_progress=%d '
                            'completed=%d failed=%d '
                            'total_rows=%d lag_s=%.1f '
                            'wal_kb=%d db_kb=%d '
                            'writes=%d avg_ms=%.1f max_ms=%.1f '
                            'retries=%d retry_failures=%d',
                            h['pending'],
                            h['in_progress'],
                            h['completed'],
                            h['failed'],
                            h['total_rows'],
                            h['lag_s'],
                            h['wal_size_kb'],
                            h['db_size_kb'],
                            h['write_count'],
                            h['write_avg_ms'],
                            h['write_max_ms'],
                            h['retries'],
                            h['retry_failures'],
                        )
                        uploader.upload_health_stats(h)
                    except Exception:
                        pass  # Health check should never crash sync
                    last_health = time.time()

            except sqlite3.OperationalError as e:
                # Transient SQLite errors (e.g. "database is locked") should not
                # crash the sync process. Log and retry on the next iteration.
                log.warning(f'Transient SQLite error (will retry): {e}')
                time.sleep(1.0)  # Back off briefly before next attempt
                continue

            # Short sleep to avoid busy loop
            time.sleep(0.1)

    except Exception as e:
        log.error(f'Sync process error: {e}', exc_info=True)
    finally:
        # If we exited the loop because of SIGTERM/SIGINT (vs an exception),
        # drain pending records before tearing down. torchrun gives ~30s
        # before SIGKILL and pluto's shutdown_timeout defaults to 30s, so
        # we have time — without this any records still in SQLite are left
        # behind and require a manual `pluto sync` to recover.
        if shutdown_requested['value']:
            log.info(
                f'Shutdown signal received, draining pending records '
                f'(up to {shutdown_timeout}s)'
            )
            try:
                _flush_remaining(store, uploader, log, shutdown_timeout, max_retries)
            except Exception as drain_err:
                log.warning(f'Drain on shutdown failed: {drain_err}')
        uploader.close()
        store.close()
        log.info('Sync process exiting')


def _sync_batch(
    store: SyncStore,
    uploader: '_SyncUploader',
    log: logging.Logger,
    max_retries: int,
    batch_size: int = 100,
    file_batch_size: int = 10,
    backoff_base: float = 2.0,
    drain: bool = False,
) -> int:
    """
    Sync a batch of pending records (metrics + files).

    Returns count of records synced.
    """
    total_synced = 0

    # Sync regular records (metrics, config, tags, system)
    total_synced += _sync_records_batch(store, uploader, log, max_retries, batch_size)

    # Sync files
    total_synced += _sync_files_batch(
        store, uploader, log, file_batch_size, backoff_base=backoff_base, drain=drain
    )

    return total_synced


def _sync_records_batch(
    store: SyncStore,
    uploader: '_SyncUploader',
    log: logging.Logger,
    max_retries: int,
    batch_size: int = 100,
) -> int:
    """
    Sync a batch of pending metric/config/tags/system records.

    Returns count of records synced.
    """
    records = store.get_pending_records(limit=batch_size, max_retries=max_retries)
    if not records:
        return 0

    # Mark as in progress
    record_ids = [r.id for r in records]
    store.mark_in_progress(record_ids)

    # Group by type for efficient upload
    metrics_records: List[SyncRecord] = []
    config_records: List[SyncRecord] = []
    tags_records: List[SyncRecord] = []
    system_records: List[SyncRecord] = []
    data_records: List[SyncRecord] = []
    console_records: List[SyncRecord] = []
    artifact_records: List[SyncRecord] = []

    for record in records:
        if record.record_type == RecordType.METRIC:
            metrics_records.append(record)
        elif record.record_type == RecordType.CONFIG:
            config_records.append(record)
        elif record.record_type == RecordType.TAGS:
            tags_records.append(record)
        elif record.record_type == RecordType.SYSTEM:
            system_records.append(record)
        elif record.record_type == RecordType.DATA:
            data_records.append(record)
        elif record.record_type == RecordType.CONSOLE:
            console_records.append(record)
        elif record.record_type in (RecordType.ARTIFACT, RecordType.ARTIFACT_USE):
            artifact_records.append(record)

    success_ids: List[int] = []
    failed_ids: List[int] = []
    error_msg = ''

    # Upload metrics
    if metrics_records:
        try:
            uploader.upload_metrics_batch(metrics_records)
            success_ids.extend(r.id for r in metrics_records)
        except Exception as e:
            log.warning(f'Failed to upload metrics: {e}')
            failed_ids.extend(r.id for r in metrics_records)
            error_msg = str(e)

    # Upload config updates
    for record in config_records:
        try:
            uploader.upload_config(record)
            success_ids.append(record.id)
        except Exception as e:
            log.warning(f'Failed to upload config: {e}')
            failed_ids.append(record.id)
            error_msg = str(e)

    # Upload tags updates
    for record in tags_records:
        try:
            uploader.upload_tags(record)
            success_ids.append(record.id)
        except Exception as e:
            log.warning(f'Failed to upload tags: {e}')
            failed_ids.append(record.id)
            error_msg = str(e)

    # Upload system metrics
    if system_records:
        try:
            uploader.upload_system_batch(system_records)
            success_ids.extend(r.id for r in system_records)
        except Exception as e:
            log.warning(f'Failed to upload system metrics: {e}')
            failed_ids.extend(r.id for r in system_records)
            error_msg = str(e)

    # Upload structured data (Graph, Histogram, Table)
    if data_records:
        try:
            uploader.upload_data_batch(data_records)
            success_ids.extend(r.id for r in data_records)
        except Exception as e:
            log.warning(f'Failed to upload structured data: {e}')
            failed_ids.extend(r.id for r in data_records)
            error_msg = str(e)

    # Upload console logs
    if console_records:
        try:
            uploader.upload_console_batch(console_records)
            success_ids.extend(r.id for r in console_records)
        except Exception as e:
            log.warning(f'Failed to upload console logs: {e}')
            failed_ids.extend(r.id for r in console_records)
            error_msg = str(e)

    # Upload artifact logs and queued uses, one request each
    abandoned_ids: List[int] = []
    for record in artifact_records:
        try:
            if record.record_type == RecordType.ARTIFACT:
                uploader.upload_artifact(record)
            else:
                uploader.upload_artifact_use(record)
            success_ids.append(record.id)
        except PlutoAuthError as e:
            # The key is bad, which a fix on the user's side can still change.
            log.warning(f'Failed to upload artifact: {e}')
            failed_ids.append(record.id)
            error_msg = str(e)
        except (PlutoRequestError, _TerminalUploadError) as e:
            # A permanent 4xx (e.g. the name is already used with another
            # type) or nothing at the path: sending it again cannot succeed,
            # so say why and stop.
            name = record.payload.get('name') or record.payload.get('uri')
            log.warning(f'Artifact {name!r} was not recorded: {e}')
            store.mark_abandoned([record.id], str(e))
            abandoned_ids.append(record.id)
        except Exception as e:
            log.warning(f'Failed to upload artifact: {e}')
            failed_ids.append(record.id)
            error_msg = str(e)

    # Update status
    store.mark_completed(success_ids)
    if failed_ids:
        store.mark_failed(failed_ids, error_msg)

    return len(success_ids)


def _sync_files_batch(
    store: SyncStore,
    uploader: '_SyncUploader',
    log: logging.Logger,
    batch_size: int,
    backoff_base: float = 2.0,
    drain: bool = False,
) -> int:
    """
    Sync a batch of pending file uploads.

    Transient failures go back to FAILED with the real error text and are
    retried indefinitely (row-level backoff in get_pending_files). Terminal
    failures are abandoned and reported at ERROR. drain=True (shutdown)
    selects rows regardless of backoff recency — it's the last chance.

    Returns count of files synced.
    """
    file_records = store.get_pending_files(
        limit=batch_size, backoff_base=backoff_base, ignore_backoff=drain
    )
    if not file_records:
        return 0

    records_by_id = {f.id: f for f in file_records}

    # Mark as in progress
    store.mark_files_in_progress(list(records_by_id))

    # Upload files
    results = uploader.upload_files_batch(file_records)

    success_ids = [fid for fid, r in results.items() if r.success]
    store.mark_files_completed(success_ids)
    if success_ids:
        log.debug(f'Uploaded {len(success_ids)} file(s)')

    now = time.time()
    transient_failures = 0
    for fid, result in results.items():
        if result.success:
            continue
        record = records_by_id[fid]
        if result.terminal:
            store.mark_files_abandoned([fid], result.error)
            log.error(
                f'Permanently abandoning file "{record.log_name}" '
                f'(run {record.run_id}): {result.error}. '
                f'The payload will NOT be uploaded.'
            )
            continue
        transient_failures += 1
        store.mark_files_failed([fid], result.error)
        if now - record.created_at > FILE_RETRY_ESCALATION_SECONDS:
            log.warning(
                f'still retrying "{record.log_name}" after '
                f'{record.retry_count + 1} attempts / '
                f'{(now - record.created_at) / 60:.1f} min: {result.error}'
            )

    if transient_failures:
        log.warning(
            f'Failed to upload {transient_failures} file(s), will keep retrying'
        )

    return len(success_ids)


def _flush_remaining(
    store: SyncStore,
    uploader: '_SyncUploader',
    log: logging.Logger,
    timeout: float,
    max_retries: int,
) -> None:
    """
    Flush all remaining records and files within timeout.

    Uses urgent mode to ensure we don't block on slow/failing uploads.
    Data that fails to sync remains in SQLite for later recovery.
    """
    # Enable urgent mode - short timeouts, minimal retries
    uploader.set_urgent_mode(True)

    start = time.time()
    batches_synced = 0
    total_records_synced = 0

    # Minimum time needed for a batch attempt (timeout + overhead)
    min_batch_time = 2.0

    def get_total_pending() -> int:
        # FAILED rows still eligible for a retry are owed too: without them a
        # pass that fails would end in a success report.
        return (
            store.get_pending_count()
            + store.get_failed_count(max_retries=max_retries)
            + store.get_pending_file_count()
        )

    def report_final_state(message: str) -> None:
        """Honest exit report: never claim success while payloads are owed."""
        # Every failed row, including those out of retries: still not sent.
        pending = (
            store.get_pending_count()
            + store.get_failed_count()
            + store.get_pending_file_count()
        )
        abandoned = store.get_abandoned_files()
        abandoned_records = store.get_abandoned_records()
        if abandoned_records:
            log.error(_abandoned_records_message(abandoned_records, store.db_path))
        if pending == 0 and not abandoned and not abandoned_records:
            log.info(message)
            return
        if pending:
            log.warning(
                f'{pending} records/files were NOT uploaded. '
                f'Data preserved in SQLite at {store.db_path} — '
                f'run `pluto sync {store.db_path}` to retry.'
            )
        if abandoned:
            names = ', '.join(f'"{f.log_name}"' for f in abandoned[:10])
            log.error(
                f'{len(abandoned)} file(s) permanently abandoned after '
                f'terminal errors: {names}. See error_message in '
                f'{store.db_path} for reasons.'
            )

    consecutive_no_progress = 0
    while True:
        elapsed = time.time() - start
        remaining = timeout - elapsed

        # Hard timeout check - stop if not enough time for another batch
        if remaining < min_batch_time:
            log.debug(f'Flush: insufficient time for batch ({remaining:.1f}s)')
            break

        try:
            # drain=True: last chance — select rows regardless of backoff
            # recency. Data that still fails stays safe in SQLite.
            synced = _sync_batch(store, uploader, log, max_retries, drain=True)
            log.debug(
                f'Flush pass: synced={synced} pending={get_total_pending()} '
                f'elapsed={time.time() - start:.2f}s'
            )
            if synced == 0:
                if get_total_pending() == 0:
                    report_final_state(
                        f'All records synced successfully '
                        f'({total_records_synced} records in {batches_synced} '
                        f'batches)'
                    )
                    return
                # Rows remain but this pass moved nothing — give failing
                # rows a couple more passes within the timeout, then stop
                # rather than hammering a dead endpoint.
                consecutive_no_progress += 1
                if consecutive_no_progress >= 3:
                    break
                time.sleep(0.5)
                continue
            consecutive_no_progress = 0
            total_records_synced += synced
            batches_synced += 1
        except Exception as e:
            # Don't let a single batch failure stop the flush
            log.warning(f'Flush batch error (continuing): {e}')
            # Brief pause before next attempt
            time.sleep(0.5)

    # Timeout reached or no further progress possible
    report_final_state(
        f'Flush finished ({total_records_synced} records in {batches_synced} batches)'
    )


def retry_sync(
    db_path: str,
    settings_dict: Dict[str, Any],
    timeout: float = 60.0,
    verbose: bool = False,
) -> bool:
    """
    Retry syncing all pending/failed records from a sync database.

    Opens the SQLite database, resets failed records to pending,
    and flushes everything to the server.

    Args:
        db_path: Path to the sync.db file.
        settings_dict: Settings dict with auth, URLs, etc.
        timeout: Max seconds to spend syncing.
        verbose: If True, print progress to stdout.

    Returns:
        True if all records synced, False if some remain.
    """
    log_level = logging.DEBUG if verbose else logging.INFO
    if not logging.getLogger().hasHandlers():
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s [pluto-sync-retry] %(levelname)s: %(message)s',
        )
    log = logging.getLogger('pluto-sync-retry')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)

    store = SyncStore(db_path)
    uploader = _SyncUploader(settings_dict, log)

    max_retries = settings_dict.get('sync_process_retry_max', 5)
    batch_size = settings_dict.get('sync_process_batch_size', 100)
    file_batch_size = settings_dict.get('sync_process_file_batch_size', 10)

    try:
        # Reset failed/in_progress records so they can be retried
        reset_count = store.reset_failed_to_pending()
        pending_records = store.get_pending_count()
        pending_files = store.get_pending_file_count()
        total = pending_records + pending_files

        def owed(retryable_only: bool = True) -> int:
            # Retry loops stop once no row can be retried; the result counts
            # every failed row, including those out of retries.
            failed = store.get_failed_count(
                max_retries=max_retries if retryable_only else None
            )
            return store.get_pending_count() + failed + store.get_pending_file_count()

        def none_abandoned() -> bool:
            # Abandoned artifact records cannot be retried, but they are lost
            # lineage: never report the database as fully synced.
            abandoned = store.get_abandoned_records()
            if abandoned:
                log.error(_abandoned_records_message(abandoned, store.db_path))
                if verbose:
                    print(f'{len(abandoned)} artifact record(s) were abandoned.')
            return not abandoned

        if total == 0:
            if verbose:
                print('No pending records to sync.')
            return none_abandoned()

        if verbose:
            if reset_count:
                print(f'Reset {reset_count} failed/stale records.')
            print(
                f'Syncing {total} pending records '
                f'({pending_records} records, '
                f'{pending_files} files)...'
            )

        start = time.time()
        total_synced = 0

        while True:
            elapsed = time.time() - start
            if elapsed >= timeout:
                remaining = owed(retryable_only=False)
                if verbose:
                    print(
                        f'Timeout after {timeout:.0f}s. '
                        f'Synced {total_synced}, '
                        f'{remaining} remain in SQLite.'
                    )
                return none_abandoned() and remaining == 0

            # drain=True: this is an operator-invoked recovery loop bounded by
            # `timeout` — select rows regardless of backoff recency, and keep
            # trying while anything is still owed rather than giving up after
            # one failed pass (rows parked in backoff used to look like
            # "nothing left" and made the CLI quit with files unsent).
            synced = _sync_batch(
                store,
                uploader,
                log,
                max_retries,
                batch_size,
                file_batch_size,
                drain=True,
            )
            if synced == 0:
                if owed() == 0:
                    remaining = owed(retryable_only=False)
                    clean = none_abandoned()  # reports any before the summary
                    if verbose:
                        if remaining:
                            print(
                                f'Synced {total_synced}; {remaining} failed and '
                                f'remain in SQLite.'
                            )
                        elif clean:
                            print(f'All {total_synced} records synced successfully.')
                        else:
                            print(f'Synced {total_synced}; see the abandoned records.')
                    return clean and remaining == 0
                time.sleep(1.0)
                continue

            total_synced += synced
            if verbose:
                remaining = store.get_pending_count() + store.get_pending_file_count()
                print(f'  synced {total_synced}/{total} ({remaining} remaining)')

    finally:
        uploader.close()
        store.close()


# ============================================================================
# Uploader (HTTP Client for Sync Process)
# ============================================================================


class _SyncUploader:
    """
    HTTP client for uploading data to Pluto backend.

    Runs in the sync process and handles retries with backoff.
    Supports "urgent mode" for shutdown scenarios with shorter timeouts.
    """

    # Timeouts for urgent mode (shutdown/preemption)
    URGENT_TIMEOUT_SECONDS = 5.0
    URGENT_MAX_RETRIES = 1
    URGENT_MAX_BACKOFF_SECONDS = 1.0

    # File upload settings
    FILE_UPLOAD_TIMEOUT_SECONDS = 120.0  # Larger timeout for file uploads

    def __init__(self, settings_dict: Dict[str, Any], log: logging.Logger):
        self.settings = settings_dict
        self.log = log
        self._client: Any = None
        self._storage_client: Any = None  # Separate client for S3 uploads
        self._urgent_mode = False

        # Extract settings
        self.auth_token = settings_dict.get('_auth', '')
        self.op_id = settings_dict.get('_op_id')
        self.op_name = settings_dict.get('_op_name', '')
        self.project = settings_dict.get('project', '')
        self.tag = settings_dict.get('tag', 'pluto')

        # URLs
        self.url_num = settings_dict.get('url_num', '')
        self.url_data = settings_dict.get('url_data', '')
        self.url_update_config = settings_dict.get('url_update_config', '')
        self.url_update_tags = settings_dict.get('url_update_tags', '')
        self.url_file = settings_dict.get('url_file', '')
        self.url_console = settings_dict.get('url_message', '')
        self.url_artifacts = settings_dict.get('url_artifacts', '')

        # Retry settings (normal mode)
        self.retry_max = settings_dict.get('sync_process_retry_max', 5)
        self.retry_backoff = settings_dict.get('sync_process_retry_backoff', 2.0)
        self.normal_timeout = 30.0

    def set_urgent_mode(self, urgent: bool) -> None:
        """
        Enable/disable urgent mode for shutdown scenarios.

        In urgent mode:
        - Shorter HTTP timeouts (5s vs 30s)
        - Fewer retries (1 vs 5)
        - Shorter backoff (max 1s)

        This prevents blocking during pod preemption/shutdown.
        """
        self._urgent_mode = urgent
        if urgent:
            self.log.debug('Uploader entering urgent mode (short timeouts)')

    @property
    def client(self) -> Any:
        """Lazy-init HTTP client."""
        if self._client is None:
            import httpx

            self._client = httpx.Client(
                http2=True,
                timeout=httpx.Timeout(self.normal_timeout),
                limits=httpx.Limits(max_connections=10),
            )
        return self._client

    @property
    def storage_client(self) -> Any:
        """Lazy-init HTTP client for S3 storage uploads."""
        if self._storage_client is None:
            import httpx

            self._storage_client = httpx.Client(
                http2=True,
                timeout=httpx.Timeout(self.FILE_UPLOAD_TIMEOUT_SECONDS),
                limits=httpx.Limits(max_connections=5),
            )
        return self._storage_client

    def _get_headers(self) -> Dict[str, str]:
        """Get common headers for requests."""
        return {
            'Authorization': f'Bearer {self.auth_token}',
            'Content-Type': 'application/x-ndjson',
            'User-Agent': self.tag,
            'X-Run-Id': str(self.op_id or ''),
            'X-Run-Name': self.op_name,
            'X-Project-Name': self.project,
        }

    def upload_metrics_batch(self, records: List[SyncRecord]) -> None:
        """Upload a batch of metric records."""
        if not self.url_num or not records:
            return

        # Convert to NDJSON format expected by server:
        # {"time": <ms>, "step": <int>, "data": {...metrics...}}
        lines = []
        for record in records:
            # Filter to numeric values only (exclude bools, they're int subclass)
            numeric_data = {
                k: v
                for k, v in record.payload.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if numeric_data:
                lines.append(
                    json.dumps(
                        {
                            'time': record.timestamp_ms,
                            'step': record.step or 0,
                            'data': numeric_data,
                        }
                    )
                )

        if not lines:
            return

        body = ('\n'.join(lines) + '\n').encode('utf-8')
        self._post_with_retry(self.url_num, body, self._get_headers())

    def upload_config(self, record: SyncRecord) -> None:
        """Upload config update."""
        if not self.url_update_config or not self.op_id:
            return

        payload = {
            'runId': self.op_id,
            'config': json.dumps(record.payload) if record.payload else None,
        }

        headers = self._get_headers()
        headers['Content-Type'] = 'application/json'
        self._post_with_retry(
            self.url_update_config,
            json.dumps(payload),
            headers,
        )

    def upload_tags(self, record: SyncRecord) -> None:
        """Upload tags update."""
        if not self.url_update_tags or not self.op_id:
            return

        payload = {
            'runId': self.op_id,
            'tags': record.payload.get('tags', []),
        }

        headers = self._get_headers()
        headers['Content-Type'] = 'application/json'
        self._post_with_retry(
            self.url_update_tags,
            json.dumps(payload),
            headers,
        )

    def upload_artifact(self, record: SyncRecord) -> None:
        """Send an artifact version this run produced, with its entries."""
        run_id = self._require_artifact_settings()
        from ..artifacts.payloads import NothingAtPath, log_body

        try:
            body = log_body(run_id, record.payload)
        except NothingAtPath as e:
            raise _TerminalUploadError(str(e)) from e
        self._post_artifacts('/log', body)

    def upload_artifact_use(self, record: SyncRecord) -> None:
        """Record a queued use by path or config."""
        run_id = self._require_artifact_settings()
        self._post_artifacts(
            '/use', {'runId': run_id, 'target': record.payload['target']}
        )

    def _require_artifact_settings(self) -> int:
        # Raise rather than return: a silent return would mark the record as
        # sent. Left FAILED, it is retried once the settings are complete.
        if not self.url_artifacts or not self.op_id:
            raise RuntimeError('artifact URL or run id is not configured')
        return int(self.op_id)

    def _post_artifacts(self, path: str, body: Dict[str, Any]) -> None:
        headers = self._get_headers()
        headers['Content-Type'] = 'application/json'
        self._post_with_retry(f'{self.url_artifacts}{path}', json.dumps(body), headers)

    def upload_system_batch(self, records: List[SyncRecord]) -> None:
        """Upload system metrics batch."""
        # System metrics use same endpoint as regular metrics
        # Keys already have 'sys/' prefix from the monitor
        if not self.url_num or not records:
            return

        # Convert to NDJSON format expected by server:
        # {"time": <ms>, "step": <int>, "data": {"sys/key": value, ...}}
        lines = []
        for record in records:
            # Filter to numeric values only (exclude bools)
            # Keys already have sys/ prefix from the monitor
            sys_data = {
                k: v
                for k, v in record.payload.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if sys_data:
                lines.append(
                    json.dumps(
                        {
                            'time': record.timestamp_ms,
                            'step': record.step or 0,
                            'data': sys_data,
                        }
                    )
                )

        if not lines:
            return

        body = '\n'.join(lines) + '\n'
        self._post_with_retry(self.url_num, body, self._get_headers())

    def upload_health_stats(self, stats: Dict[str, Any]) -> None:
        """Upload sync health diagnostics as sys/ metrics.

        Posts directly to the numeric endpoint — bypasses SQLite entirely
        to avoid circular write pressure from the health check itself.
        """
        if not self.url_num:
            return
        if self.settings.get('disable_system_metrics'):
            # Backfill runs (pluto.migrate) must not receive current-time
            # sync-health datapoints from the migration host.
            return

        data = {f'sys/pluto.{k}': v for k, v in stats.items()}
        timestamp_ms = int(time.time() * 1000)
        body = json.dumps({'time': timestamp_ms, 'step': 0, 'data': data})
        body = body + '\n'
        self._post_with_retry(self.url_num, body, self._get_headers())

    def upload_data_batch(self, records: List[SyncRecord]) -> None:
        """
        Upload structured data batch (Graph, Histogram, Table).

        Each record payload contains:
        - log_name: The key used in pluto.log()
        - data_type: Type name (GRAPH, HISTOGRAM, TABLE)
        - data: The serialized data dict from Data.to_dict()
        """
        if not self.url_data or not records:
            return

        # Convert to NDJSON format expected by server:
        # {"time": ms, "data": json-str, "dataType": type, "logName": name, "step": int}
        lines = []
        for record in records:
            payload = record.payload
            raw = payload.get('data', {})
            data_type = payload.get('data_type', 'UNKNOWN')
            # string-series carries a raw string value (e.g. 'warmup'); every
            # other data type carries a dict that must be JSON-encoded.
            data_field = raw if data_type == 'string-series' else json.dumps(raw)
            lines.append(
                json.dumps(
                    {
                        'time': record.timestamp_ms,
                        'data': data_field,
                        'dataType': data_type,
                        'logName': payload.get('log_name', ''),
                        'step': record.step or 0,
                    }
                )
            )

        if not lines:
            return

        body = '\n'.join(lines) + '\n'
        self._post_with_retry(self.url_data, body, self._get_headers())

    def upload_console_batch(self, records: List[SyncRecord]) -> None:
        """
        Upload console log messages batch.

        Each record payload contains:
        - message: The log line content
        - logType: INFO, WARNING, ERROR, etc.
        - lineNumber: Line counter
        """
        if not self.url_console or not records:
            return

        # Convert to NDJSON format expected by server
        lines = []
        for record in records:
            payload = record.payload
            lines.append(
                json.dumps(
                    {
                        'time': record.timestamp_ms,
                        'message': payload.get('message', ''),
                        'lineNumber': payload.get('lineNumber', 0),
                        'logType': payload.get('logType', 'INFO'),
                    }
                )
            )

        if not lines:
            return

        body = ('\n'.join(lines) + '\n').encode('utf-8')
        self._post_with_retry(self.url_console, body, self._get_headers())

    def upload_files_batch(
        self,
        file_records: List[FileRecord],
    ) -> Dict[int, FileUploadResult]:
        """
        Upload a batch of files.

        Returns dict mapping file_id -> FileUploadResult, classifying each
        failure as transient (keep retrying) or terminal (abandon loudly).

        Flow:
        1. Request presigned URLs for all files
        2. Upload each file to its presigned URL
        3. Return the outcome for each
        """
        if not self.url_file or not file_records:
            return {}

        results: Dict[int, FileUploadResult] = {}

        # Step 1: Request presigned URLs for all files
        try:
            presigned_urls = self._get_presigned_urls(file_records)
        except _TerminalUploadError as e:
            if len(file_records) == 1:
                # A single-file request the server rejected outright —
                # retrying the identical payload can never succeed.
                self.log.warning(f'Presign request rejected by server: {e}')
                results[file_records[0].id] = FileUploadResult(
                    success=False, terminal=True, error=str(e)
                )
                return results
            # A batch-level rejection doesn't identify WHICH file the server
            # objected to (one oversized sibling, or the aggregate request).
            # Abandoning the whole batch would permanently drop innocent
            # payloads, so isolate: retry each file individually and let only
            # the actual culprit(s) classify as terminal.
            self.log.warning(
                f'Presign rejected for batch of {len(file_records)} file(s), '
                f'retrying individually to isolate: {e}'
            )
            for f in file_records:
                results.update(self.upload_files_batch([f]))
            return results
        except Exception as e:
            self.log.warning(f'Failed to get presigned URLs: {e}')
            for f in file_records:
                results[f.id] = FileUploadResult(
                    success=False, terminal=False, error=str(e)
                )
            return results

        # Step 2: Upload each file to S3
        for file_record in file_records:
            file_key = f'{file_record.file_name}{file_record.file_ext}'
            url = presigned_urls.get(file_key)

            if not url:
                msg = (
                    f'No presigned URL for file: {file_key} '
                    f'(available: {list(presigned_urls.keys())})'
                )
                self.log.warning(msg)
                results[file_record.id] = FileUploadResult(
                    success=False, terminal=False, error=msg
                )
                continue

            try:
                self._upload_file_to_storage(file_record, url)
                results[file_record.id] = FileUploadResult(success=True)
            except FileNotFoundError as e:
                # The staged copy is gone from disk — nothing to upload, ever.
                self.log.warning(f'Staged file missing for {file_key}: {e}')
                results[file_record.id] = FileUploadResult(
                    success=False, terminal=True, error=str(e)
                )
            except Exception as e:
                self.log.warning(f'Failed to upload file {file_key}: {e}')
                results[file_record.id] = FileUploadResult(
                    success=False, terminal=False, error=str(e)
                )

        return results

    def _get_presigned_urls(
        self,
        file_records: List[FileRecord],
    ) -> Dict[str, str]:
        """
        Request presigned URLs for a batch of files.

        Returns dict mapping filename -> presigned_url.
        """
        # Build request payload (same format as make_compat_file_v1)
        batch = []
        for f in file_records:
            file_ext = f.file_ext
            # A special upload fileType (e.g. "mask") is stored on file_type and
            # sent verbatim; otherwise derive it from the extension as before.
            if f.file_type == 'mask':
                file_type = 'mask'
            else:
                file_type = file_ext[1:] if file_ext.startswith('.') else file_ext
            entry: Dict[str, Any] = {
                'fileName': f'{f.file_name}{f.file_ext}',
                'fileSize': f.file_size,
                'fileType': file_type,
                'time': f.timestamp_ms,
                'logName': f.log_name,
                'step': f.step,
                # 0-based position within a single (logName, step) log() call so
                # the server can restore logged order instead of sorting by name.
                'sampleIndex': f.sample_index,
            }
            # Only include caption when set — keeps the payload identical to
            # before for un-captioned files and older servers (which ignore
            # unknown fields anyway).
            if f.caption is not None:
                entry['caption'] = f.caption
            # Opaque wandb-shape annotations JSON (boxes/masks); only when set so
            # the payload is unchanged for un-annotated files / older servers.
            if getattr(f, 'annotations', None) is not None:
                entry['annotations'] = f.annotations
            batch.append(entry)

        body = json.dumps({'files': batch})
        headers = self._get_headers()
        headers['Content-Type'] = 'application/json'

        # Use shorter timeout in urgent mode
        timeout = (
            self.URGENT_TIMEOUT_SECONDS if self._urgent_mode else self.normal_timeout
        )

        # A couple of quick in-attempt retries smooth over single blips; the
        # durable row-level backoff in the sync loop handles anything longer.
        import httpx

        max_attempts = 1 if self._urgent_mode else 2
        last_error: Optional[Exception] = None
        response = None
        for attempt in range(max_attempts):
            try:
                response = self.client.post(
                    self.url_file,
                    content=body,
                    headers=headers,
                    timeout=timeout,
                )
                response.raise_for_status()
                break
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if 400 <= status < 500 and status not in RETRYABLE_STATUS_CODES:
                    # Permanent client/validation error — retrying the
                    # identical payload will never succeed.
                    raise _TerminalUploadError(
                        f'HTTP {status}: {_server_error_message(e.response)}'
                    ) from e
                last_error = e
            except Exception as e:
                last_error = e
            if attempt < max_attempts - 1:
                time.sleep(min(self.retry_backoff, 1.0))
        else:
            raise last_error or Exception('Presign request failed')

        # Parse response - it's a dict mapping file type to list of url mappings
        # e.g., {"Image": [{"filename.png": "https://s3..."}]}
        result_data = response.json()
        presigned_urls: Dict[str, str] = {}

        # Flatten the nested structure
        for file_type_list in result_data.values():
            if isinstance(file_type_list, list):
                for url_mapping in file_type_list:
                    if isinstance(url_mapping, dict):
                        presigned_urls.update(url_mapping)

        return presigned_urls

    def _upload_file_to_storage(
        self,
        file_record: FileRecord,
        presigned_url: str,
    ) -> None:
        """Upload a single file to S3 using presigned URL with retry."""
        # Check file exists before attempting upload
        if not os.path.exists(file_record.local_path):
            raise FileNotFoundError(f'File not found: {file_record.local_path}')

        # Read file content
        with open(file_record.local_path, 'rb') as f:
            data = f.read()

        self.log.debug(
            f'Uploading file {file_record.file_name}{file_record.file_ext} '
            f'({len(data)} bytes) to S3'
        )

        # Use shorter timeout in urgent mode
        timeout = (
            self.URGENT_TIMEOUT_SECONDS
            if self._urgent_mode
            else self.FILE_UPLOAD_TIMEOUT_SECONDS
        )

        # Retry logic with exponential backoff
        max_retries = 1 if self._urgent_mode else 3
        last_error: Optional[Exception] = None

        for attempt in range(max_retries + 1):
            try:
                response = self.storage_client.put(
                    presigned_url,
                    content=data,
                    headers={'Content-Type': file_record.file_type},
                    timeout=timeout,
                )

                if response.status_code in [200, 201]:
                    return  # Success

                last_error = Exception(
                    f'S3 upload failed with status {response.status_code}: '
                    f'{response.text[:100]}'
                )
            except Exception as e:
                last_error = e

            # Retry with exponential backoff if not the last attempt
            if attempt < max_retries:
                wait = min(2**attempt, 10)  # Max 10s backoff
                self.log.debug(
                    f'S3 upload attempt {attempt + 1} failed, '
                    f'retrying in {wait}s: {last_error}'
                )
                time.sleep(wait)

        # All retries exhausted
        raise last_error or Exception('S3 upload failed')

    def _post_with_retry(
        self,
        url: str,
        body: Union[str, bytes],
        headers: Dict[str, str],
    ) -> None:
        """POST with exponential backoff retry. Respects urgent mode settings."""
        import httpx

        last_error: Optional[Exception] = None

        # Use urgent mode settings if enabled
        if self._urgent_mode:
            max_retries = self.URGENT_MAX_RETRIES
            timeout = self.URGENT_TIMEOUT_SECONDS
            max_backoff = self.URGENT_MAX_BACKOFF_SECONDS
        else:
            max_retries = self.retry_max
            timeout = self.normal_timeout
            max_backoff = 60.0  # No cap in normal mode

        for attempt in range(max_retries):
            try:
                response = self.client.post(
                    url,
                    content=body,
                    headers=headers,
                    timeout=timeout,
                )
                response.raise_for_status()
                return
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                # A permanent 4xx client/validation error (e.g. "A run can have
                # at most one group:* tag.") — retrying the identical payload
                # will never succeed, so stop now and surface the server's
                # reason. The plain HTTPStatusError message omits the response
                # body, which is exactly where that reason lives.
                if 400 <= status < 500 and status not in RETRYABLE_STATUS_CODES:
                    raise PlutoRequestError(
                        _server_error_message(e.response),
                        status_code=status,
                    ) from e
                # 5xx or transient 4xx (401/408/429) — retryable.
                last_error = e
            except Exception as e:
                # Network/timeout error — retryable.
                last_error = e

            if attempt < max_retries - 1:
                wait = min(self.retry_backoff**attempt, max_backoff)
                self.log.debug(
                    f'Request failed (attempt {attempt + 1}/{max_retries}), '
                    f'retrying in {wait}s: {last_error}'
                )
                time.sleep(wait)

        # A 401 that outlasted every retry means the key itself is bad (expired
        # or revoked), not that the server is having a moment. The caller logs
        # this as "Failed to upload metrics: <error>", so the error text is the
        # only thing the user sees — make it the actionable version.
        if (
            isinstance(last_error, httpx.HTTPStatusError)
            and last_error.response.status_code == 401
        ):
            # No url_token: the caller logs this exception, and the key page is
            # resolved from the environment rather than read off the settings
            # dict, which carries `_auth`.
            raise PlutoAuthError(
                http_401_message(_server_error_message(last_error.response))
            ) from last_error

        raise last_error or Exception('Request failed after retries')

    def close(self) -> None:
        """Close HTTP clients."""
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._storage_client is not None:
            self._storage_client.close()
            self._storage_client = None


# ============================================================================
# Public API for process management
# ============================================================================


def start_sync_process(
    db_path: str,
    settings_dict: Dict[str, Any],
    parent_pid: int,
) -> ProcessType:
    """
    Start the background sync process.

    Uses subprocess.Popen to avoid __main__ re-import issues.
    """
    process = subprocess.Popen(
        [
            sys.executable,
            '-m',
            'pluto.sync',
            '--db-path',
            str(db_path),
            '--settings',
            json.dumps(settings_dict),
            '--parent-pid',
            str(parent_pid),
        ],
        stdin=subprocess.DEVNULL,
    )

    logger.info(f'Started sync process (PID: {process.pid})')
    return process


def get_existing_sync_process(db_path: str) -> Optional[int]:
    """Get PID of existing sync process from lock file."""
    lock_file = Path(db_path).parent / '.sync.pid'
    if lock_file.exists():
        try:
            pid = int(lock_file.read_text().strip())
            if _is_process_alive(pid):
                return pid
        except (ValueError, OSError):
            pass
    return None


def is_sync_process_alive(pid: int) -> bool:
    """Check if sync process is alive."""
    return _is_process_alive(pid)


def stop_sync_process(db_path: str, timeout: float = 30.0) -> bool:
    """
    Request sync process to stop gracefully.

    Returns True if process exited, False if timeout.
    """
    pid = get_existing_sync_process(db_path)
    if pid is None:
        return True

    # Signal graceful shutdown via SIGTERM
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return True  # Already dead

    # Wait for exit
    start = time.time()
    while time.time() - start < timeout:
        if not _is_process_alive(pid):
            return True
        time.sleep(0.1)

    logger.warning(f'Sync process (PID: {pid}) did not exit within {timeout}s')
    return False
