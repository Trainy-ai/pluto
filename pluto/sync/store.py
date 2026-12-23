"""
Sync Store - SQLite-based persistent storage for the sync process.

This module provides crash-safe storage for metrics, files, and sync state.
The database uses WAL mode and is designed to survive process crashes,
SIGKILL, and other failure modes.
"""

import json
import logging
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

F = TypeVar('F', bound=Callable[..., Any])

logger = logging.getLogger(f'{__name__.split(".")[0]}')
tag = 'SyncStore'

# Metric names uploaded to the server as sys/pluto.* for dashboard display.
# Defined once here so Op.start() can register them and _sync_main can report them.
HEALTH_METRIC_KEYS = [
    'pending',
    'in_progress',
    'completed',
    'failed',
    'total_rows',
    'lag_s',
    'wal_size_kb',
    'db_size_kb',
    'write_count',
    'write_avg_ms',
    'write_max_ms',
    'retries',
    'retry_failures',
]

# Bounded exponential backoff for transient SQLite errors under concurrent
# access. Delays grow as base * 2**attempt but are capped at MAX_DELAY, and we
# sleep a *jittered* fraction of that window ("full jitter"). Jitter matters
# because the training process and the sync process retry independently against
# the same DB — without it they back off in lockstep and keep colliding.
_SQLITE_RETRY_COUNT = 6
_SQLITE_RETRY_BASE_DELAY = 0.05  # seconds
_SQLITE_RETRY_MAX_DELAY = 1.0  # cap on a single backoff sleep

# Substrings (lowercased) that mark a sqlite3.OperationalError as transient and
# therefore safe to retry rather than surface:
#   "database is locked"        -> SQLITE_BUSY   (another connection holds a lock)
#   "database table is locked"  -> SQLITE_LOCKED (table-level contention)
#   "database is busy"          -> SQLITE_BUSY variants
#   "locking protocol"          -> SQLITE_PROTOCOL (WAL lock-handoff race; shows
#                                  up on slow/network filesystems like NFS where
#                                  POSIX locking degrades). Previously this fell
#                                  through the 'locked' check and was re-raised,
#                                  dropping the record and logging on every hit.
_TRANSIENT_SQLITE_SUBSTRINGS = (
    'locked',
    'locking protocol',
    'database is busy',
)

# Global counters for observability — tracks cumulative retry/failure stats
# across the process lifetime without any thread-safety overhead (GIL-protected).
_retry_stats = {
    'total_retries': 0,
    'total_failures': 0,
}


def _is_transient_sqlite_error(error: sqlite3.OperationalError) -> bool:
    """True if the error is transient lock contention that's safe to retry."""
    message = str(error).lower()
    return any(sub in message for sub in _TRANSIENT_SQLITE_SUBSTRINGS)


def _retry_on_locked(func: F) -> F:
    """Retry a method on transient sqlite3.OperationalError (lock contention).

    Uses bounded exponential backoff with full jitter. Non-transient
    OperationalErrors (e.g. malformed SQL, schema errors) are re-raised
    immediately rather than retried.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(_SQLITE_RETRY_COUNT):
            try:
                return func(*args, **kwargs)
            except sqlite3.OperationalError as e:
                if not _is_transient_sqlite_error(e):
                    raise
                last_error = e
                _retry_stats['total_retries'] += 1
                window = min(
                    _SQLITE_RETRY_MAX_DELAY, _SQLITE_RETRY_BASE_DELAY * (2**attempt)
                )
                delay = random.uniform(0, window)
                logger.debug(
                    '%s: %s retrying after transient SQLite error "%s" '
                    '(attempt %d/%d, wait %.3fs)',
                    tag,
                    func.__name__,
                    e,
                    attempt + 1,
                    _SQLITE_RETRY_COUNT,
                    delay,
                )
                time.sleep(delay)
        _retry_stats['total_failures'] += 1
        raise last_error  # type: ignore[misc]

    return wrapper  # type: ignore[return-value]


class SyncStatus(IntEnum):
    """Status of a record in the sync queue."""

    PENDING = 0  # Not yet synced
    IN_PROGRESS = 1  # Currently being synced
    COMPLETED = 2  # Successfully synced
    FAILED = 3  # Transient failure — will be retried (indefinitely, with backoff)
    # Terminal by classification only (non-retryable 4xx, missing local file).
    # Never set for transient errors: a retry-count cap here silently converts
    # a network blip into permanent data loss.
    ABANDONED = 4


class RecordType(IntEnum):
    """Type of record in the sync queue."""

    METRIC = 0
    FILE = 1
    CONFIG = 2
    DATA = 3  # Structured data: Graph, Histogram, Table
    TAGS = 4
    SYSTEM = 5
    CONSOLE = 6  # stdout/stderr logs
    ARTIFACT = 7  # run.log_artifact: a version this run produced
    ARTIFACT_USE = (
        8  # run.use_artifact by path or config, queued when the server was unreachable
    )


@dataclass
class FileRecord:
    """A file pending upload to the server."""

    id: int
    run_id: str
    local_path: str
    file_name: str
    file_ext: str
    file_type: str  # MIME type
    file_size: int
    log_name: str  # Key used in pluto.log()
    timestamp_ms: int
    step: Optional[int]
    status: SyncStatus
    retry_count: int
    created_at: float
    last_attempt_at: Optional[float]
    error_message: Optional[str]
    presigned_url: Optional[str]
    caption: Optional[str] = None
    # Opaque JSON string of image annotations (wandb-shape boxes/masks),
    # forwarded verbatim to the server (mlop_files.annotations) and parsed by the
    # frontend. None for un-annotated files.
    annotations: Optional[str] = None
    # 0-based position of this file within a single (log_name, step) log() call
    # (e.g. pluto.log({"k": [a, b, c]}) → 0, 1, 2). Lets the server restore the
    # logged order instead of sorting by fileName. Scalars get 0.
    sample_index: int = 0


@dataclass
class SyncRecord:
    """A record pending sync to the server."""

    id: int
    run_id: str
    record_type: RecordType
    payload: Dict[str, Any]
    timestamp_ms: int
    step: Optional[int]
    status: SyncStatus
    retry_count: int
    created_at: float
    last_attempt_at: Optional[float]
    error_message: Optional[str]


class SyncStore:
    """
    SQLite-based persistent storage for sync process.

    Features:
    - WAL mode for crash safety and concurrent access
    - Separate tables for different record types
    - Sync status tracking with retry support
    - Parent process monitoring via heartbeat
    - Health diagnostics (queue depth, write latency, WAL size)
    """

    # v2: file_uploads.caption; v3: file_uploads.annotations (both backfilled
    # via _add_column_if_missing, so the version bump is informational).
    SCHEMA_VERSION = 3

    # SQLite's own busy handler wait. Kept deliberately short because we layer
    # application-level exponential backoff (see _retry_on_locked) on top: a
    # long busy_timeout stacks *under* every retry attempt, so e.g. a 30s
    # timeout x N retries can stall a single write into tens of seconds. That
    # stacking is what throttled training to ~50s/batch on NFS. With a short
    # timeout, control returns to the jittered backoff loop quickly instead.
    DEFAULT_BUSY_TIMEOUT_MS = 5000

    def __init__(
        self,
        db_path: str,
        parent_pid: Optional[int] = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        self.db_path = db_path
        self.parent_pid = parent_pid
        self.busy_timeout_ms = busy_timeout_ms
        self._lock = threading.Lock()

        # Write latency tracking (running stats, no memory growth)
        self._write_count = 0
        self._write_total_ms = 0.0
        self._write_max_ms = 0.0

        # Ensure directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Connect with WAL mode for crash safety
        self.conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode, we manage transactions
        )
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.execute('PRAGMA synchronous=NORMAL')  # Good balance of safety/speed
        self.conn.execute(f'PRAGMA busy_timeout={int(self.busy_timeout_ms)}')
        self.conn.row_factory = sqlite3.Row

        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize database schema."""
        with self._lock:
            cursor = self.conn.cursor()

            # Schema version tracking
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY
                )
            """)

            # Check schema version
            cursor.execute('SELECT version FROM schema_version LIMIT 1')
            row = cursor.fetchone()
            if row is None:
                cursor.execute(
                    'INSERT INTO schema_version (version) VALUES (?)',
                    (self.SCHEMA_VERSION,),
                )
            elif row['version'] != self.SCHEMA_VERSION:
                logger.info(
                    f'{tag}: migrating schema {row["version"]} -> {self.SCHEMA_VERSION}'
                )
                cursor.execute(
                    'UPDATE schema_version SET version = ?',
                    (self.SCHEMA_VERSION,),
                )

            # Run metadata (which runs are active, their sync state)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    op_id INTEGER,
                    parent_pid INTEGER,
                    created_at REAL NOT NULL,
                    last_heartbeat REAL NOT NULL,
                    finished INTEGER DEFAULT 0,
                    finish_requested_at REAL,
                    fully_synced INTEGER DEFAULT 0,
                    config_json TEXT
                )
            """)

            # Sync queue - all records pending upload
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sync_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    record_type INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    step INTEGER,
                    status INTEGER DEFAULT 0,
                    retry_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_attempt_at REAL,
                    error_message TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                )
            """)

            # Indexes for efficient querying
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_sync_queue_status
                ON sync_queue(status, created_at)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_sync_queue_run
                ON sync_queue(run_id, status)
            """)

            # File uploads - separate table for large file tracking
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS file_uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    remote_url TEXT,
                    file_type TEXT NOT NULL,
                    file_size INTEGER,
                    file_name TEXT,
                    file_ext TEXT,
                    log_name TEXT,
                    caption TEXT,
                    annotations TEXT,
                    sample_index INTEGER DEFAULT 0,
                    timestamp_ms INTEGER NOT NULL,
                    step INTEGER,
                    status INTEGER DEFAULT 0,
                    retry_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_attempt_at REAL,
                    error_message TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                )
            """)

            # Additive migrations for DBs created before a column existed.
            # CREATE TABLE IF NOT EXISTS above is a no-op on an existing table,
            # so backfill new columns here. Idempotent (skips if present).
            self._add_column_if_missing(cursor, 'file_uploads', 'caption', 'TEXT')
            self._add_column_if_missing(cursor, 'file_uploads', 'annotations', 'TEXT')
            self._add_column_if_missing(
                cursor, 'file_uploads', 'sample_index', 'INTEGER DEFAULT 0'
            )

            self.conn.commit()

    def _add_column_if_missing(
        self, cursor: Any, table: str, column: str, decl: str
    ) -> None:
        """Add a column to an existing table if it isn't already present.

        SQLite's ALTER TABLE has no IF NOT EXISTS, so check PRAGMA first.
        """
        existing = {r['name'] for r in cursor.execute(f'PRAGMA table_info({table})')}
        if column not in existing:
            cursor.execute(f'ALTER TABLE {table} ADD COLUMN {column} {decl}')

    @_retry_on_locked
    def register_run(
        self,
        run_id: str,
        project: str,
        op_id: Optional[int] = None,
        parent_pid: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register a new run or update existing."""
        now = time.time()
        config_json = json.dumps(config) if config else None

        with self._lock:
            self.conn.execute(
                """
                INSERT INTO runs (
                    run_id, project, op_id, parent_pid, created_at,
                    last_heartbeat, config_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    last_heartbeat = excluded.last_heartbeat,
                    parent_pid = COALESCE(excluded.parent_pid, parent_pid),
                    op_id = COALESCE(excluded.op_id, op_id),
                    config_json = COALESCE(excluded.config_json, config_json)
                """,
                (run_id, project, op_id, parent_pid, now, now, config_json),
            )

    @_retry_on_locked
    def heartbeat(self, run_id: str) -> None:
        """Update heartbeat for a run (called by training process)."""
        start = time.perf_counter()
        with self._lock:
            self.conn.execute(
                'UPDATE runs SET last_heartbeat = ? WHERE run_id = ?',
                (time.time(), run_id),
            )
        self._record_write(start)

    @_retry_on_locked
    def mark_run_finished(self, run_id: str) -> None:
        """Mark a run as finished (training complete, flush pending)."""
        with self._lock:
            self.conn.execute(
                """
                UPDATE runs
                SET finished = 1, finish_requested_at = ?
                WHERE run_id = ?
                """,
                (time.time(), run_id),
            )

    @_retry_on_locked
    def mark_run_synced(self, run_id: str) -> None:
        """Mark a run as fully synced (all data uploaded)."""
        with self._lock:
            self.conn.execute(
                'UPDATE runs SET fully_synced = 1 WHERE run_id = ?',
                (run_id,),
            )

    @_retry_on_locked
    def enqueue(
        self,
        run_id: str,
        record_type: RecordType,
        payload: Dict[str, Any],
        timestamp_ms: int,
        step: Optional[int] = None,
    ) -> int:
        """Add a record to the sync queue. Returns record ID."""
        start = time.perf_counter()
        now = time.time()
        payload_json = json.dumps(payload)

        with self._lock:
            cursor = self.conn.execute(
                """
                INSERT INTO sync_queue (
                    run_id, record_type, payload_json, timestamp_ms,
                    step, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, int(record_type), payload_json, timestamp_ms, step, now),
            )
            rid = cursor.lastrowid or 0
        self._record_write(start)
        return rid

    @_retry_on_locked
    def enqueue_batch(
        self,
        records: List[Tuple[str, RecordType, Dict[str, Any], int, Optional[int]]],
    ) -> List[int]:
        """Add multiple records to the sync queue. Returns record IDs."""
        start = time.perf_counter()
        now = time.time()
        ids = []

        with self._lock:
            self.conn.execute('BEGIN')
            try:
                for run_id, record_type, payload, timestamp_ms, step in records:
                    payload_json = json.dumps(payload)
                    cursor = self.conn.execute(
                        """
                        INSERT INTO sync_queue (
                            run_id, record_type, payload_json, timestamp_ms,
                            step, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            int(record_type),
                            payload_json,
                            timestamp_ms,
                            step,
                            now,
                        ),
                    )
                    ids.append(cursor.lastrowid or 0)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

        self._record_write(start)
        return ids

    def get_pending_records(
        self,
        limit: int = 100,
        max_retries: int = 5,
    ) -> List[SyncRecord]:
        """Get records pending sync (PENDING or FAILED with retries left)."""
        with self._lock:
            cursor = self.conn.execute(
                """
                SELECT * FROM sync_queue
                WHERE status IN (?, ?)
                AND retry_count < ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (int(SyncStatus.PENDING), int(SyncStatus.FAILED), max_retries, limit),
            )

            records = []
            for row in cursor.fetchall():
                records.append(
                    SyncRecord(
                        id=row['id'],
                        run_id=row['run_id'],
                        record_type=RecordType(row['record_type']),
                        payload=json.loads(row['payload_json']),
                        timestamp_ms=row['timestamp_ms'],
                        step=row['step'],
                        status=SyncStatus(row['status']),
                        retry_count=row['retry_count'],
                        created_at=row['created_at'],
                        last_attempt_at=row['last_attempt_at'],
                        error_message=row['error_message'],
                    )
                )
            return records

    @_retry_on_locked
    def mark_in_progress(self, record_ids: List[int]) -> None:
        """Mark records as in-progress."""
        if not record_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(record_ids))
            params: List[Any] = [int(SyncStatus.IN_PROGRESS), time.time()]
            params.extend(record_ids)
            self.conn.execute(
                f"""
                UPDATE sync_queue
                SET status = ?, last_attempt_at = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_completed(self, record_ids: List[int]) -> None:
        """Mark records as successfully synced."""
        if not record_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(record_ids))
            params: List[Any] = [int(SyncStatus.COMPLETED)]
            params.extend(record_ids)
            self.conn.execute(
                f"""
                UPDATE sync_queue
                SET status = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_failed(
        self,
        record_ids: List[int],
        error_message: str,
    ) -> None:
        """Mark records as failed, increment retry count."""
        if not record_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(record_ids))
            params: List[Any] = [int(SyncStatus.FAILED), error_message]
            params.extend(record_ids)
            self.conn.execute(
                f"""
                UPDATE sync_queue
                SET status = ?,
                    retry_count = retry_count + 1,
                    error_message = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_abandoned(
        self,
        record_ids: List[int],
        error_message: str,
    ) -> None:
        """Permanently abandon queue records (terminal, classified failures only).

        Reserved for errors that retrying can never fix, such as a non-retryable
        4xx. Transient failures must use mark_failed instead.
        """
        if not record_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(record_ids))
            params: List[Any] = [int(SyncStatus.ABANDONED), error_message]
            params.extend(record_ids)
            self.conn.execute(
                f"""
                UPDATE sync_queue
                SET status = ?,
                    error_message = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    def get_pending_count(self, run_id: Optional[str] = None) -> int:
        """Get count of pending records."""
        with self._lock:
            if run_id:
                cursor = self.conn.execute(
                    """
                    SELECT COUNT(*) FROM sync_queue
                    WHERE run_id = ? AND status IN (?, ?)
                    """,
                    (run_id, int(SyncStatus.PENDING), int(SyncStatus.IN_PROGRESS)),
                )
            else:
                cursor = self.conn.execute(
                    """
                    SELECT COUNT(*) FROM sync_queue
                    WHERE status IN (?, ?)
                    """,
                    (int(SyncStatus.PENDING), int(SyncStatus.IN_PROGRESS)),
                )
            return cursor.fetchone()[0]

    def get_orphaned_runs(self, timeout_seconds: float = 10.0) -> List[str]:
        """
        Get runs whose parent process has died (no heartbeat).

        A run is considered orphaned if:
        - It's not finished AND
        - Last heartbeat was more than timeout_seconds ago AND
        - Parent PID is no longer running
        """
        cutoff = time.time() - timeout_seconds
        orphaned = []

        with self._lock:
            cursor = self.conn.execute(
                """
                SELECT run_id, parent_pid FROM runs
                WHERE finished = 0 AND last_heartbeat < ?
                """,
                (cutoff,),
            )

            for row in cursor.fetchall():
                parent_pid = row['parent_pid']
                if parent_pid is not None:
                    # Check if parent is still alive
                    try:
                        os.kill(parent_pid, 0)  # Signal 0 = check if exists
                    except OSError:
                        # Process doesn't exist
                        orphaned.append(row['run_id'])
                else:
                    # No parent PID recorded, consider orphaned based on heartbeat
                    orphaned.append(row['run_id'])

        return orphaned

    def get_unsynced_runs(self) -> List[Dict[str, Any]]:
        """Get all runs that have pending data to sync."""
        with self._lock:
            cursor = self.conn.execute(
                """
                SELECT r.*, COUNT(sq.id) as pending_count
                FROM runs r
                LEFT JOIN sync_queue sq ON r.run_id = sq.run_id
                    AND sq.status IN (?, ?)
                WHERE r.fully_synced = 0
                GROUP BY r.run_id
                """,
                (int(SyncStatus.PENDING), int(SyncStatus.FAILED)),
            )

            runs = []
            for row in cursor.fetchall():
                runs.append(dict(row))
            return runs

    @_retry_on_locked
    def cleanup_completed(self, older_than_seconds: float = 3600.0) -> int:
        """Remove completed records older than threshold. Returns count deleted."""
        cutoff = time.time() - older_than_seconds

        with self._lock:
            cursor = self.conn.execute(
                """
                DELETE FROM sync_queue
                WHERE status = ? AND created_at < ?
                """,
                (int(SyncStatus.COMPLETED), cutoff),
            )
            return cursor.rowcount

    # ========================================================================
    # File upload methods
    # ========================================================================

    @_retry_on_locked
    def enqueue_file(
        self,
        run_id: str,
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
    ) -> int:
        """Add a file to the upload queue. Returns file record ID."""
        now = time.time()

        with self._lock:
            cursor = self.conn.execute(
                """
                INSERT INTO file_uploads (
                    run_id, local_path, file_type, file_size,
                    timestamp_ms, step, created_at, file_name, file_ext,
                    log_name, caption, annotations, sample_index
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    local_path,
                    file_type,
                    file_size,
                    timestamp_ms,
                    step,
                    now,
                    file_name,
                    file_ext,
                    log_name,
                    caption,
                    annotations,
                    sample_index,
                ),
            )
            return cursor.lastrowid or 0

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> SyncRecord:
        return SyncRecord(
            id=row['id'],
            run_id=row['run_id'],
            record_type=RecordType(row['record_type']),
            payload=json.loads(row['payload_json']),
            timestamp_ms=row['timestamp_ms'],
            step=row['step'],
            status=SyncStatus(row['status']),
            retry_count=row['retry_count'],
            created_at=row['created_at'],
            last_attempt_at=row['last_attempt_at'],
            error_message=row['error_message'],
        )

    @staticmethod
    def _file_record_from_row(row: sqlite3.Row) -> FileRecord:
        return FileRecord(
            id=row['id'],
            run_id=row['run_id'],
            local_path=row['local_path'],
            file_name=row['file_name'] or '',
            file_ext=row['file_ext'] or '',
            file_type=row['file_type'],
            file_size=row['file_size'] or 0,
            log_name=row['log_name'] or '',
            timestamp_ms=row['timestamp_ms'],
            step=row['step'],
            status=SyncStatus(row['status']),
            retry_count=row['retry_count'],
            created_at=row['created_at'],
            last_attempt_at=row['last_attempt_at'],
            error_message=row['error_message'],
            presigned_url=row['remote_url'],
            caption=(row['caption'] if 'caption' in row.keys() else None),
            annotations=(row['annotations'] if 'annotations' in row.keys() else None),
            sample_index=(
                row['sample_index']
                if 'sample_index' in row.keys() and row['sample_index'] is not None
                else 0
            ),
        )

    def get_pending_files(
        self,
        limit: int = 10,
        backoff_base: float = 2.0,
        backoff_cap: float = 60.0,
        ignore_backoff: bool = False,
    ) -> List[FileRecord]:
        """Get files eligible for an upload attempt.

        Transient failures (status FAILED) are retried indefinitely — there
        is deliberately no retry-count ceiling, only per-row exponential
        backoff (min(backoff_base**retry_count, backoff_cap), jittered so
        concurrent processes don't retry in lockstep). ignore_backoff=True
        (shutdown drain) selects regardless of how recently a row failed.
        """
        # Page through the whole queue in created_at order: rows sitting out
        # their backoff window at the head must not starve newer eligible
        # rows behind them, so keep scanning until `limit` eligible rows are
        # found or the queue is exhausted.
        page_size = max(limit * 5, 50)
        now = time.time()
        records: List[FileRecord] = []
        offset = 0
        while len(records) < limit:
            with self._lock:
                cursor = self.conn.execute(
                    """
                    SELECT * FROM file_uploads
                    WHERE status IN (?, ?)
                    ORDER BY created_at ASC
                    LIMIT ? OFFSET ?
                    """,
                    (
                        int(SyncStatus.PENDING),
                        int(SyncStatus.FAILED),
                        page_size,
                        offset,
                    ),
                )
                rows = cursor.fetchall()
            if not rows:
                break
            for row in rows:
                if not ignore_backoff and row['retry_count'] and row['last_attempt_at']:
                    delay = min(backoff_base ** row['retry_count'], backoff_cap)
                    delay *= random.uniform(0.8, 1.2)
                    if now - row['last_attempt_at'] < delay:
                        continue
                records.append(self._file_record_from_row(row))
                if len(records) >= limit:
                    break
            offset += page_size
        return records

    @_retry_on_locked
    def mark_files_in_progress(self, file_ids: List[int]) -> None:
        """Mark file records as in-progress."""
        if not file_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(file_ids))
            params: List[Any] = [int(SyncStatus.IN_PROGRESS), time.time()]
            params.extend(file_ids)
            self.conn.execute(
                f"""
                UPDATE file_uploads
                SET status = ?, last_attempt_at = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_files_completed(self, file_ids: List[int]) -> None:
        """Mark file records as successfully uploaded."""
        if not file_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(file_ids))
            params: List[Any] = [int(SyncStatus.COMPLETED)]
            params.extend(file_ids)
            self.conn.execute(
                f"""
                UPDATE file_uploads
                SET status = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_files_failed(
        self,
        file_ids: List[int],
        error_message: str,
    ) -> None:
        """Mark file records as failed, increment retry count."""
        if not file_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(file_ids))
            params: List[Any] = [int(SyncStatus.FAILED), error_message]
            params.extend(file_ids)
            self.conn.execute(
                f"""
                UPDATE file_uploads
                SET status = ?,
                    retry_count = retry_count + 1,
                    error_message = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    @_retry_on_locked
    def mark_files_abandoned(
        self,
        file_ids: List[int],
        error_message: str,
    ) -> None:
        """Permanently abandon file records (terminal, classified failures only).

        Reserved for errors that retrying can never fix — a non-retryable 4xx
        or a staged file that no longer exists. Transient failures must use
        mark_files_failed instead.
        """
        if not file_ids:
            return

        with self._lock:
            placeholders = ','.join('?' * len(file_ids))
            params: List[Any] = [int(SyncStatus.ABANDONED), error_message]
            params.extend(file_ids)
            self.conn.execute(
                f"""
                UPDATE file_uploads
                SET status = ?,
                    error_message = ?
                WHERE id IN ({placeholders})
                """,
                params,
            )

    def get_abandoned_records(self, run_id: Optional[str] = None) -> List[SyncRecord]:
        """Queue records (artifact logs and uses) abandoned after a terminal failure."""
        with self._lock:
            query = 'SELECT * FROM sync_queue WHERE status = ?'
            params: List[Any] = [int(SyncStatus.ABANDONED)]
            if run_id:
                query += ' AND run_id = ?'
                params.append(run_id)
            cursor = self.conn.execute(query + ' ORDER BY created_at ASC', params)
            return [self._record_from_row(row) for row in cursor.fetchall()]

    def get_failed_count(
        self, run_id: Optional[str] = None, max_retries: Optional[int] = None
    ) -> int:
        """Queue records that failed and are not sent; with ``max_retries``, only
        those still eligible for an automatic retry.

        get_pending_count() counts only PENDING and IN_PROGRESS rows, so without
        this a shutdown or `pluto sync` after a failure would report success
        while data is still owed. Retry loops use the eligible count to decide
        whether to keep going; success decisions use all of them.
        """
        with self._lock:
            query = 'SELECT COUNT(*) FROM sync_queue WHERE status = ?'
            params: List[Any] = [int(SyncStatus.FAILED)]
            if max_retries is not None:
                query += ' AND retry_count < ?'
                params.append(max_retries)
            if run_id:
                query += ' AND run_id = ?'
                params.append(run_id)
            return self.conn.execute(query, params).fetchone()[0]

    def get_abandoned_files(self, run_id: Optional[str] = None) -> List[FileRecord]:
        """Get files permanently abandoned after a terminal failure."""
        with self._lock:
            if run_id:
                cursor = self.conn.execute(
                    'SELECT * FROM file_uploads WHERE run_id = ? AND status = ? '
                    'ORDER BY created_at ASC',
                    (run_id, int(SyncStatus.ABANDONED)),
                )
            else:
                cursor = self.conn.execute(
                    'SELECT * FROM file_uploads WHERE status = ? '
                    'ORDER BY created_at ASC',
                    (int(SyncStatus.ABANDONED),),
                )
            return [self._file_record_from_row(row) for row in cursor.fetchall()]

    @_retry_on_locked
    def update_file_presigned_url(self, file_id: int, url: str) -> None:
        """Store presigned URL for a file."""
        with self._lock:
            self.conn.execute(
                'UPDATE file_uploads SET remote_url = ? WHERE id = ?',
                (url, file_id),
            )

    def get_pending_file_count(self, run_id: Optional[str] = None) -> int:
        """Get count of file uploads still owed to the server.

        Includes FAILED: a transient failure will be retried, so the payload
        is still pending. Only COMPLETED (uploaded) and ABANDONED (terminal,
        reported separately) are excluded.
        """
        statuses = (
            int(SyncStatus.PENDING),
            int(SyncStatus.IN_PROGRESS),
            int(SyncStatus.FAILED),
        )
        with self._lock:
            if run_id:
                cursor = self.conn.execute(
                    """
                    SELECT COUNT(*) FROM file_uploads
                    WHERE run_id = ? AND status IN (?, ?, ?)
                    """,
                    (run_id, *statuses),
                )
            else:
                cursor = self.conn.execute(
                    """
                    SELECT COUNT(*) FROM file_uploads
                    WHERE status IN (?, ?, ?)
                    """,
                    statuses,
                )
            return cursor.fetchone()[0]

    def _record_write(self, start: float) -> None:
        """Record write latency for health tracking."""
        elapsed_ms = (time.perf_counter() - start) * 1000
        self._write_count += 1
        self._write_total_ms += elapsed_ms
        if elapsed_ms > self._write_max_ms:
            self._write_max_ms = elapsed_ms

    def get_health_stats(self) -> Dict[str, Any]:
        """Return health diagnostics for the sync database.

        This is designed to be called periodically (e.g. every 60s) and
        logged so operators can spot degradation trends before they cause
        failures.  All values are cheap O(1) or O(count) queries.

        Returns dict with keys:
          pending       – records waiting to be synced
          in_progress   – records currently being synced
          completed     – completed records (not yet cleaned up)
          failed        – records that exhausted retries
          total_rows    – total rows in sync_queue
          lag_s         – age of oldest pending record in seconds (0 if none)
          wal_size_kb   – WAL file size in KB (0 if absent)
          db_size_kb    – main database file size in KB
          write_count   – total writes tracked this session
          write_avg_ms  – average write latency (ms)
          write_max_ms  – worst-case write latency (ms)
          retries       – cumulative lock retries (_retry_on_locked)
          retry_failures – times retries were exhausted
        """
        stats: Dict[str, Any] = {}
        now = time.time()

        with self._lock:
            # Queue depth by status
            cursor = self.conn.execute(
                """
                SELECT status, COUNT(*) as cnt
                FROM sync_queue
                GROUP BY status
                """
            )
            counts = {row['status']: row['cnt'] for row in cursor.fetchall()}

            # Lag: age of oldest pending record
            cursor = self.conn.execute(
                """
                SELECT MIN(created_at) FROM sync_queue
                WHERE status = ?
                """,
                (int(SyncStatus.PENDING),),
            )
            oldest = cursor.fetchone()[0]
            stats['lag_s'] = round(now - oldest, 1) if oldest else 0.0

        stats['pending'] = counts.get(int(SyncStatus.PENDING), 0)
        stats['in_progress'] = counts.get(int(SyncStatus.IN_PROGRESS), 0)
        stats['completed'] = counts.get(int(SyncStatus.COMPLETED), 0)
        stats['failed'] = counts.get(int(SyncStatus.FAILED), 0)
        stats['total_rows'] = sum(counts.values())

        # File sizes (WAL + main DB)
        wal_path = self.db_path + '-wal'
        try:
            stats['wal_size_kb'] = (
                os.path.getsize(wal_path) // 1024 if os.path.exists(wal_path) else 0
            )
        except OSError:
            stats['wal_size_kb'] = 0
        try:
            stats['db_size_kb'] = os.path.getsize(self.db_path) // 1024
        except OSError:
            stats['db_size_kb'] = 0

        # Write latency stats
        stats['write_count'] = self._write_count
        stats['write_avg_ms'] = (
            round(self._write_total_ms / self._write_count, 3)
            if self._write_count > 0
            else 0.0
        )
        stats['write_max_ms'] = round(self._write_max_ms, 3)

        # Retry stats from the decorator
        stats['retries'] = _retry_stats['total_retries']
        stats['retry_failures'] = _retry_stats['total_failures']

        return stats

    @_retry_on_locked
    def reset_failed_to_pending(self) -> int:
        """Reset all FAILED records back to PENDING so they can be retried.

        Also resets IN_PROGRESS records (stale from a dead sync process).
        Returns the number of records reset.
        """
        with self._lock:
            try:
                self.conn.execute('BEGIN')
                cursor = self.conn.execute(
                    """
                    UPDATE sync_queue
                    SET status = ?, retry_count = 0, error_message = NULL
                    WHERE status IN (?, ?)
                    """,
                    (
                        int(SyncStatus.PENDING),
                        int(SyncStatus.FAILED),
                        int(SyncStatus.IN_PROGRESS),
                    ),
                )
                records_reset = cursor.rowcount

                cursor = self.conn.execute(
                    """
                    UPDATE file_uploads
                    SET status = ?, retry_count = 0, error_message = NULL
                    WHERE status IN (?, ?)
                    """,
                    (
                        int(SyncStatus.PENDING),
                        int(SyncStatus.FAILED),
                        int(SyncStatus.IN_PROGRESS),
                    ),
                )
                files_reset = cursor.rowcount
                self.conn.commit()
                return records_reset + files_reset
            except Exception:
                self.conn.rollback()
                raise

    def close(self) -> None:
        """Close database connection."""
        with self._lock:
            self.conn.close()

    def __enter__(self) -> 'SyncStore':
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
