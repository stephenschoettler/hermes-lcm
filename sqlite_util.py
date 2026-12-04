"""SQLite lock-contention helpers shared by the LCM engine.

Isolated from ``engine.py`` (WS5 seam): lock-contention detection, bounded
``busy_timeout`` changes, and transaction-preserving savepoints are pure SQLite
concerns with no engine state. Callers keep their own policy constants (for
example the session-end timeout budget).
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import sqlite3
import stat
import uuid
from contextlib import contextmanager
from typing import Iterator, List


_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


def _sqlite_artifact_error(path: Path, reason: str) -> OSError:
    return OSError(errno.EPERM, f"refusing SQLite artifact {path.name!r}: {reason}", str(path))


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _validate_sqlite_artifact(path: Path, file_stat: os.stat_result) -> None:
    if not stat.S_ISREG(file_stat.st_mode):
        raise _sqlite_artifact_error(path, "not a regular file")
    if file_stat.st_nlink != 1:
        raise _sqlite_artifact_error(path, "link count is not one")


def _require_sqlite_artifact_absent(path: Path, *, directory_fd: int) -> None:
    """Accept a vanished sidecar only while its directory entry stays absent."""
    try:
        current = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    _validate_sqlite_artifact(path, current)
    raise _sqlite_artifact_error(path, "directory entry changed while opening")


def _open_private_sqlite_directory(path: Path) -> int:
    directory = path.parent
    expected = os.stat(directory, follow_symlinks=False)
    if not stat.S_ISDIR(expected.st_mode):
        raise _sqlite_artifact_error(path, "parent is not a regular directory")
    if expected.st_mode & 0o022:
        raise _sqlite_artifact_error(path, "parent directory is writable by another user")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    directory_fd = os.open(directory, flags)
    opened = os.fstat(directory_fd)
    if not stat.S_ISDIR(opened.st_mode) or not _same_file_identity(expected, opened):
        os.close(directory_fd)
        raise _sqlite_artifact_error(path, "parent directory changed while opening")
    return directory_fd


def _chmod_sqlite_artifact_at(
    path: Path,
    *,
    directory_fd: int,
    create: bool,
    allow_sidecar_disappearance: bool = False,
) -> bool:
    expected: os.stat_result | None
    try:
        expected = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not create:
            return False
        expected = None
    if expected is not None:
        _validate_sqlite_artifact(path, expected)
        # MITIGATION (lock retention): an artifact that is already private is
        # never opened at all, and a wrong-mode artifact is tightened without
        # ever creating a read/write descriptor for it.  Opening the live
        # SQLite file (or one of its sidecars) with O_RDWR and closing that
        # descriptor again releases THIS process's POSIX record locks on the
        # inode — including the ones SQLite is holding for an open
        # transaction — which lets a second process write concurrently.
        if stat.S_IMODE(expected.st_mode) == 0o600:
            return True
        if os.name == "posix":
            return _tighten_sqlite_artifact_without_data_descriptor(
                path,
                directory_fd=directory_fd,
                expected=expected,
                allow_sidecar_disappearance=allow_sidecar_disappearance,
            )

    # Never open an EXISTING SQLite file read-write just to chmod it (#588, #660, #688). POSIX
    # releases every fcntl lock a process holds on a file when it closes ANY descriptor to
    # it, so an open/fchmod/close silently dropped the live connection's DB and WAL locks;
    # another process's last close then unlinked the WAL underneath it. So:
    #   - an already private (0600) file is left alone without being opened at all;
    #   - otherwise pin the inode with O_PATH (closing it does not touch locks on Linux)
    #     and chmod through /proc/self/fd;
    #   - with no such path, refuse rather than open and close the file.
    # New files (O_CREAT|O_EXCL) keep the read-write path.
    use_o_path = False
    if expected is not None:
        if stat.S_IMODE(expected.st_mode) == 0o600:
            return True
        use_o_path = hasattr(os, "O_PATH") and os.path.isdir("/proc/self/fd")
        if not use_o_path:
            raise _sqlite_artifact_error(
                path,
                f"permissions are {stat.S_IMODE(expected.st_mode):04o}; cannot tighten "
                "without dropping SQLite locks on this platform; "
                f"chmod 600 {path} manually",
            )
    if use_o_path:
        flags = os.O_PATH | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    else:
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if expected is None:
        flags |= os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
    except FileExistsError:
        if expected is not None:
            raise
        return _chmod_sqlite_artifact_at(
            path,
            directory_fd=directory_fd,
            create=False,
        )
    except FileNotFoundError:
        if not allow_sidecar_disappearance:
            raise
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise _sqlite_artifact_error(path, "not a regular file")
        if expected is not None and not _same_file_identity(expected, opened):
            raise _sqlite_artifact_error(path, "directory entry changed while opening")
        if opened.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        _validate_sqlite_artifact(path, opened)
        if use_o_path:
            os.chmod(f"/proc/self/fd/{fd}", 0o600)
        else:
            os.fchmod(fd, 0o600)
        restricted = os.fstat(fd)
        if restricted.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        if restricted.st_nlink != 1:
            raise _sqlite_artifact_error(path, "link count changed while restricting permissions")
    finally:
        os.close(fd)
    return True


def _chmod_sqlite_artifact_inode(fd: int, path: Path) -> None:
    """Restrict the exact inode behind an already validated descriptor.

    ``/proc/self/fd/<n>`` is resolved by procfs with a direct jump to the
    descriptor's own dentry, so a directory-entry replacement between
    validation and this call cannot redirect the mode change to a different
    file, and no additional descriptor for the artifact is ever created or
    closed (closing one would drop this process's record locks).
    """
    try:
        os.chmod(f"/proc/self/fd/{fd}", 0o600)
    except OSError as exc:
        raise _sqlite_artifact_error(
            path, f"cannot restrict through descriptor path ({exc.strerror})"
        ) from exc


def _tighten_sqlite_artifact_without_data_descriptor(
    path: Path,
    *,
    directory_fd: int,
    expected: os.stat_result,
    allow_sidecar_disappearance: bool,
) -> bool:
    """Tighten an existing artifact lock-safely (POSIX).

    Validation happens on an ``O_PATH`` descriptor: closing an ``O_PATH``
    descriptor does not release POSIX record locks, unlike the legacy
    ``O_RDWR`` + ``fchmod`` + ``close`` sequence, and the mode is applied
    through ``/proc/self/fd/<n>``, which procfs resolves by a direct dentry
    jump, so a directory-entry swap cannot redirect the change.

    When the platform offers no ``O_PATH`` there is no primitive that both
    pins the validated inode and avoids a descriptor whose close would release
    this process's record locks: a name-resolved ``chmod`` (dirfd-relative,
    ``fchmodat2`` path form) is lock-safe but can mutate a file that was
    swapped into the directory entry after validation, while every
    inode-pinned form (``fchmod`` on a real descriptor, ``fchmodat2`` with
    ``AT_EMPTY_PATH``) needs a descriptor referring to the artifact, and
    closing any such descriptor releases record locks.  Fail closed instead:
    report the standard refusal and leave the mode untouched.
    """
    opath_flag = getattr(os, "O_PATH", None)
    if opath_flag is None:
        raise _sqlite_artifact_error(
            path,
            "lock-safe tightening is unsupported on this platform without O_PATH",
        )

    flags = int(opath_flag) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path.name, flags, dir_fd=directory_fd)
    except FileNotFoundError:
        if not allow_sidecar_disappearance:
            raise
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    try:
        opened = os.fstat(fd)
        if stat.S_ISLNK(opened.st_mode):
            # O_PATH|O_NOFOLLOW yields the symbolic link itself on Linux;
            # never change modes through it.
            raise _sqlite_artifact_error(path, "entry is a symbolic link")
        if not stat.S_ISREG(opened.st_mode):
            raise _sqlite_artifact_error(path, "not a regular file")
        if not _same_file_identity(expected, opened):
            raise _sqlite_artifact_error(path, "directory entry changed while opening")
        if opened.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        _validate_sqlite_artifact(path, opened)
        _chmod_sqlite_artifact_inode(fd, path)
        restricted = os.fstat(fd)
        if restricted.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        if restricted.st_nlink != 1:
            raise _sqlite_artifact_error(path, "link count changed while restricting permissions")
    finally:
        os.close(fd)
    return True


def _restrict_existing_sqlite_artifacts(db_path: Path) -> None:
    """Restrict verified, single-link SQLite files without following links."""
    if os.name != "posix":  # pragma: no cover - Windows compatibility fallback
        for artifact in (
            db_path,
            *(db_path.with_name(db_path.name + suffix) for suffix in _SQLITE_SIDECAR_SUFFIXES),
        ):
            try:
                artifact.chmod(0o600)
            except FileNotFoundError:
                continue
        return

    directory_fd = _open_private_sqlite_directory(db_path)
    try:
        _chmod_sqlite_artifact_at(
            db_path,
            directory_fd=directory_fd,
            create=False,
        )
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                db_path.with_name(db_path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


def _prepare_private_sqlite_file(path: Path) -> None:
    """Create or tighten one SQLite file and its existing sidecars safely."""
    if os.name != "posix":  # pragma: no cover - Windows compatibility fallback
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(path, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                path.chmod(0o600)
        finally:
            os.close(fd)
        _restrict_existing_sqlite_artifacts(path)
        return

    directory_fd = _open_private_sqlite_directory(path)
    try:
        _chmod_sqlite_artifact_at(path, directory_fd=directory_fd, create=True)
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                path.with_name(path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


def _is_sqlite_locked_error(exc: BaseException) -> bool:
    """Return True when an exception chain represents SQLite lock contention."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if isinstance(current, sqlite3.Error) and "locked" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _sqlite_busy_timeout_ms(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA busy_timeout").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


@contextmanager
def _sqlite_savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    """Isolate helper writes without taking ownership of a caller transaction."""
    # UUID hex contains only identifier-safe characters and keeps every nested
    # helper's SAVEPOINT name unique with a fixed upper bound on name length.
    name = f"lcm_{uuid.uuid4().hex}"
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        try:
            conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        finally:
            conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    else:
        conn.execute(f"RELEASE SAVEPOINT {name}")


@contextmanager
def _temporary_sqlite_busy_timeout(
    connections: List[sqlite3.Connection | None],
    timeout_ms: int,
) -> Iterator[None]:
    """Temporarily bound SQLite lock waits for gateway-critical paths."""
    bounded_timeout = max(0, int(timeout_ms))
    originals: list[tuple[sqlite3.Connection, int]] = []
    for conn in connections:
        if conn is None:
            continue
        original = _sqlite_busy_timeout_ms(conn)
        conn.execute(f"PRAGMA busy_timeout={bounded_timeout}")
        originals.append((conn, original))
    try:
        yield
    finally:
        for conn, original in reversed(originals):
            conn.execute(f"PRAGMA busy_timeout={original}")
