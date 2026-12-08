# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Tests for xdist SQLite isolation, runner script guards, and Celery teardown."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "tests" / "integration_tests" / "superset_test_config.py"
SCRIPT_PATH = REPO_ROOT / "scripts" / "python_tests.sh"
CONFTEST_PATH = REPO_ROOT / "tests" / "integration_tests" / "conftest.py"


def _find_bash() -> str | None:
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.exists():
            return str(git_bash)
        return None
    return shutil.which("bash")


def _load_test_config_fresh(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
) -> types.ModuleType:
    """Load ``superset_test_config.py`` in isolation with controlled env vars."""
    for key in (
        "PYTEST_XDIST_WORKER",
        "SUPERSET_XDIST_DB_READY",
        "SUPERSET__SQLALCHEMY_DATABASE_URI",
        "SUPERSET__SQLALCHEMY_EXAMPLES_URI",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    spec = importlib.util.spec_from_file_location(
        "tests.integration_tests._isolated_superset_test_config",
        CONFIG_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_xdist_non_sqlite_examples_uri_does_not_delete_local_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-SQLite examples URIs must never trigger ``os.remove(url.database)``."""
    meta_db = tmp_path / "meta.db"
    meta_db.write_bytes(b"sqlite-meta")

    # Same name as the remote PostgreSQL database in the URI below.
    same_named_local_file = tmp_path / "superset"
    same_named_local_file.write_text("do-not-delete")
    monkeypatch.chdir(tmp_path)

    cfg = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw0",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": f"sqlite:///{meta_db.as_posix()}",
            "SUPERSET__SQLALCHEMY_EXAMPLES_URI": (
                "postgresql+psycopg2://superset:superset@127.0.0.1:15432/superset"
            ),
        },
    )

    assert same_named_local_file.exists()
    assert (tmp_path / "meta_gw0.db").read_bytes() == b"sqlite-meta"
    assert cfg.SQLALCHEMY_EXAMPLES_URI == (
        "postgresql+psycopg2://superset:superset@127.0.0.1:15432/superset"
    )


@pytest.mark.parametrize(
    "uri",
    [
        "sqlite://",
        "sqlite:///:memory:",
        "sqlite:///file::memory:?cache=shared",
        "sqlite:///mem.db?mode=memory&cache=shared",
    ],
)
def test_xdist_in_memory_sqlite_uri_is_not_rewritten_or_copied(
    uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory SQLite URIs must not be rewritten or passed to ``shutil.copyfile``."""
    monkeypatch.chdir(tmp_path)
    decoy_file = tmp_path / "mem.db"
    decoy_file.write_text("keep-me")
    cfg = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw0",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": uri,
            "SUPERSET__SQLALCHEMY_EXAMPLES_URI": uri,
        },
    )
    assert cfg.SQLALCHEMY_DATABASE_URI == uri
    assert cfg.SQLALCHEMY_EXAMPLES_URI == uri
    assert decoy_file.exists()
    assert not (tmp_path / ":memory:_gw0").exists()
    assert not (tmp_path / "mem_gw0.db").exists()


def test_xdist_same_sqlite_file_via_relative_spelling_is_not_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent relative paths for metadata and examples DB must not delete meta."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "meta.db").write_bytes(b"sqlite-meta")

    cfg = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw0",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": "sqlite:///meta.db",
            "SUPERSET__SQLALCHEMY_EXAMPLES_URI": "sqlite:///./meta.db",
        },
    )

    assert (tmp_path / "meta_gw0.db").read_bytes() == b"sqlite-meta"
    assert cfg.SQLALCHEMY_DATABASE_URI.endswith("meta_gw0.db")


def test_xdist_missing_base_sqlite_file_does_not_crash_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing config under xdist without a pre-built base DB must not fail."""
    missing_db = tmp_path / "missing.db"
    cfg = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw1",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": f"sqlite:///{missing_db.as_posix()}",
        },
    )
    assert cfg.SQLALCHEMY_DATABASE_URI.endswith("missing_gw1.db")


def test_xdist_sqlite_examples_file_is_cleaned_and_ready_flag_prevents_recopy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker startup copies base DB once, clears stale examples/WAL, skips recopy."""
    meta_db = tmp_path / "meta.db"
    meta_db.write_bytes(b"base-db-v1")
    stale_worker_wal = tmp_path / "meta_gw2.db-wal"
    stale_worker_wal.write_bytes(b"stale-wal")
    examples_db = tmp_path / "examples.db"
    stale_worker_examples = tmp_path / "examples_gw2.db"
    stale_worker_examples.write_bytes(b"stale-examples")
    stale_examples_wal = tmp_path / "examples_gw2.db-wal"
    stale_examples_wal.write_bytes(b"stale-examples-wal")

    cfg = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw2",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": f"sqlite:///{meta_db.as_posix()}",
            "SUPERSET__SQLALCHEMY_EXAMPLES_URI": f"sqlite:///{examples_db.as_posix()}",
        },
    )
    worker_meta = tmp_path / "meta_gw2.db"
    assert worker_meta.read_bytes() == b"base-db-v1"
    assert not stale_worker_wal.exists()
    assert not stale_worker_examples.exists()
    assert not stale_examples_wal.exists()
    assert cfg.SQLALCHEMY_EXAMPLES_URI.endswith("examples_gw2.db")
    assert os.environ.get("SUPERSET_XDIST_DB_READY") == "1"

    # Simulate spawned Celery worker inheriting SUPERSET_XDIST_DB_READY=1.
    worker_meta.write_bytes(b"worker-mutated-state")
    cfg_child = _load_test_config_fresh(
        monkeypatch,
        {
            "PYTEST_XDIST_WORKER": "gw2",
            "SUPERSET_XDIST_DB_READY": "1",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": f"sqlite:///{meta_db.as_posix()}",
            "SUPERSET__SQLALCHEMY_EXAMPLES_URI": f"sqlite:///{examples_db.as_posix()}",
        },
    )
    assert worker_meta.read_bytes() == b"worker-mutated-state"
    assert cfg_child.SQLALCHEMY_DATABASE_URI == cfg.SQLALCHEMY_DATABASE_URI


def _run_python_tests_sh(
    tmp_path: Path,
    extra_env: dict[str, str],
) -> tuple[subprocess.CompletedProcess[str], Path]:
    bash = _find_bash()
    if bash is None:
        pytest.skip("bash is required to execute scripts/python_tests.sh")
    assert bash is not None

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    pytest_args_log = tmp_path / "pytest_args.log"

    (bin_dir / "superset").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "pytest").write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > "{pytest_args_log.as_posix()}"\n'
        "exit 0\n"
    )
    for tool in ("superset", "pytest"):
        (bin_dir / tool).chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTEST_XDIST_WORKERS", None)
    env.pop("PYTEST_XDIST_DIST", None)
    env.pop("SUPERSET__SQLALCHEMY_DATABASE_URI", None)
    env.update(extra_env)

    # Strip LD_PRELOAD in test environment if /lib/x86_64-linux-gnu/libstdc++.so.6
    # is absent (e.g. macOS/Windows); script behavior under test is the xdist guard.
    script_copy = tmp_path / "python_tests.sh"
    content = SCRIPT_PATH.read_text().replace(
        "export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6",
        "# LD_PRELOAD omitted in unit test",
    )
    script_copy.write_text(content, newline="\n")

    proc = subprocess.run(  # noqa: S603
        [bash, script_copy.as_posix()],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return proc, pytest_args_log


@pytest.mark.parametrize(
    "db_uri",
    [
        "postgresql+psycopg2://superset:secret_pw@127.0.0.1:15432/superset",
        "\n  mysql+mysqldb://superset:secret_pw@127.0.0.1:13306/superset\n",
        "sqlite:///:memory:",
        "sqlite://",
        "sqlite:///",
        "sqlite:///?check_same_thread=true",
        "sqlite+pysqlite:///?cache=shared",
        "sqlite:///file::memory:?cache=shared",
        "sqlite:///mem.db?mode=memory&cache=shared",
        "sqlite:///mem.db?cache=shared&mode=memory",
    ],
)
def test_python_tests_sh_rejects_xdist_for_non_file_sqlite_dbs(
    db_uri: str,
    tmp_path: Path,
) -> None:
    """``PYTEST_XDIST_WORKERS`` must fail fast on MySQL, Postgres, or memory DBs."""
    proc, args_log = _run_python_tests_sh(
        tmp_path,
        {
            "PYTEST_XDIST_WORKERS": "4",
            "SUPERSET__SQLALCHEMY_DATABASE_URI": db_uri,
        },
    )
    assert proc.returncode != 0
    assert "sqlite" in proc.stderr.lower()
    assert "secret_pw" not in proc.stderr
    assert not args_log.exists()


@pytest.mark.parametrize(
    ("workers", "db_uri", "expected_workers"),
    [
        ("4", "sqlite:////tmp/superset.db", "4"),
        (" 4 ", "\nsqlite:////tmp/superset.db?check_same_thread=true\n", "4"),
        ("auto", "SQLite:////tmp/superset.db", "auto"),
    ],
)
def test_python_tests_sh_enables_xdist_for_sqlite_file_db(
    workers: str,
    db_uri: str,
    expected_workers: str,
    tmp_path: Path,
) -> None:
    """``PYTEST_XDIST_WORKERS`` passes ``-n`` and ``--dist`` for file-based SQLite."""
    proc, args_log = _run_python_tests_sh(
        tmp_path,
        {
            "PYTEST_XDIST_WORKERS": workers,
            "SUPERSET__SQLALCHEMY_DATABASE_URI": db_uri,
        },
    )
    assert proc.returncode == 0, proc.stderr
    args = args_log.read_text().splitlines()
    assert "-n" in args
    assert expected_workers in args
    assert "--dist" in args
    assert "loadfile" in args


@pytest.mark.parametrize("workers", ["0", " 0 ", "   ", ""])
def test_python_tests_sh_ignores_zero_or_blank_xdist_workers_on_postgres(
    workers: str,
    tmp_path: Path,
) -> None:
    """``PYTEST_XDIST_WORKERS=0``, blank, or unset runs serially even on PostgreSQL."""
    proc, args_log = _run_python_tests_sh(
        tmp_path,
        {
            "PYTEST_XDIST_WORKERS": workers,
            "SUPERSET__SQLALCHEMY_DATABASE_URI": (
                "postgresql+psycopg2://superset:superset@127.0.0.1:15432/superset"
            ),
        },
    )
    assert proc.returncode == 0, proc.stderr
    args = args_log.read_text().splitlines()
    assert "-n" not in args


@pytest.mark.parametrize("workers", ["00", "-1", "abc"])
def test_python_tests_sh_rejects_invalid_xdist_worker_count(
    workers: str,
    tmp_path: Path,
) -> None:
    """Invalid ``PYTEST_XDIST_WORKERS`` values fail fast before invoking pytest."""
    proc, args_log = _run_python_tests_sh(
        tmp_path,
        {
            "PYTEST_XDIST_WORKERS": workers,
            "SUPERSET__SQLALCHEMY_DATABASE_URI": "sqlite:////tmp/superset.db",
        },
    )
    assert proc.returncode != 0
    assert "PYTEST_XDIST_WORKERS" in proc.stderr
    assert not args_log.exists()


def _load_integration_conftest_module(
    monkeypatch: pytest.MonkeyPatch,
) -> types.ModuleType:
    """Import ``tests/integration_tests/conftest.py`` with a stubbed test_app."""
    stub_test_app: Any = types.ModuleType("tests.integration_tests.test_app")
    stub_app = MagicMock()
    stub_app.config = {"SQLALCHEMY_DATABASE_URI": "sqlite:///tmp/test.db"}
    stub_test_app.app = stub_app
    stub_test_app.login = MagicMock()
    monkeypatch.setitem(sys.modules, "tests.integration_tests.test_app", stub_test_app)

    spec = importlib.util.spec_from_file_location(
        "tests.integration_tests._isolated_conftest",
        CONFTEST_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_xdist_celery_worker_uses_watchdog_and_reaps_on_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Celery child uses watchdog bootstrap (no preexec_fn) and reaps on kill."""
    mod = _load_integration_conftest_module(monkeypatch)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.delenv("XDIST_CELERY", raising=False)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired("celery", 20), None]

    popen_mock = MagicMock(return_value=fake_proc)
    with (
        patch("subprocess.Popen", popen_mock),
        patch("atexit.register") as atexit_reg,
        patch("atexit.unregister") as atexit_unreg,
    ):
        gen = mod.xdist_celery_worker.__wrapped__()
        next(gen)

        args, kwargs = popen_mock.call_args
        assert "preexec_fn" not in kwargs
        assert args[0][1] == "-c"
        assert args[0][2] == mod._XDIST_CELERY_WATCHDOG  # noqa: SLF001
        assert args[0][3] == str(os.getpid())
        assert atexit_reg.called

        with pytest.raises(StopIteration):
            next(gen)

        fake_proc.terminate.assert_called_once()
        fake_proc.kill.assert_called_once()
        assert fake_proc.wait.call_count == 2
        assert atexit_unreg.called


def test_xdist_celery_worker_cleanup_handles_exited_process_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup suppresses ``ProcessLookupError`` if child exits mid-teardown."""
    mod = _load_integration_conftest_module(monkeypatch)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.delenv("XDIST_CELERY", raising=False)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.terminate.side_effect = ProcessLookupError
    fake_proc.wait.return_value = 0

    with (
        patch("subprocess.Popen", return_value=fake_proc),
        patch("atexit.register"),
        patch("atexit.unregister"),
    ):
        gen = mod.xdist_celery_worker.__wrapped__()
        next(gen)
        with pytest.raises(StopIteration):
            next(gen)

        fake_proc.wait.assert_called_once_with(timeout=20)


def test_xdist_celery_watchdog_bootstrap_invokes_celery_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inline watchdog bootstrap forwards args cleanly to ``celery``."""
    mod = _load_integration_conftest_module(monkeypatch)
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            mod._XDIST_CELERY_WATCHDOG,  # noqa: SLF001
            str(os.getpid()),
            "--version",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_xdist_celery_watchdog_sets_linux_pdeathsig_and_exits_if_reparented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Watchdog configures ``PR_SET_PDEATHSIG`` on Linux and exits if orphaned."""
    mod = _load_integration_conftest_module(monkeypatch)
    probe = (
        "import ctypes, os, runpy, signal, sys\n"
        "from unittest.mock import MagicMock, patch\n"
        "fake_libc = MagicMock()\n"
        "calls = []\n"
        "def cdll_side_effect(name, use_errno=False):\n"
        "    calls.append(name)\n"
        "    if name is None:\n"
        "        raise OSError('musl/no global symbol')\n"
        "    return fake_libc\n"
        "with (\n"
        "    patch.object(sys, 'platform', 'linux'),\n"
        "    patch.object(signal, 'SIGKILL', 9, create=True),\n"
        "    patch.object(ctypes, 'CDLL', side_effect=cdll_side_effect),\n"
        "    patch.object(os, 'getppid', return_value=int(sys.argv[1])),\n"
        "    patch.object(runpy, 'run_module') as run_mod,\n"
        "):\n"
        f"    exec({mod._XDIST_CELERY_WATCHDOG!r}, {{'__name__': '__main__'}})\n"
        "    assert calls == [None, 'libc.so.6']\n"
        "    fake_libc.prctl.assert_called_once_with(1, 9, 0, 0, 0)\n"
        "    run_mod.assert_called_once_with('celery', run_name='__main__')\n"
    )
    proc_ok = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe, "12345", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    # Also verify immediate exit when parent PID already changed.
    proc_orphan = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            mod._XDIST_CELERY_WATCHDOG,  # noqa: SLF001
            "999999999",
            "--version",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_orphan.returncode == 1


@pytest.mark.parametrize(
    "uri",
    [
        "postgresql+psycopg2://superset:superset@127.0.0.1:15432/superset",
        "sqlite:///:memory:",
        "sqlite:///file::memory:?cache=shared",
        "sqlite:///mem.db?mode=memory",
    ],
)
def test_xdist_celery_worker_rejects_non_file_sqlite_metadata_db(
    uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running xdist with non-file-SQLite metadata DBs must fail fast."""
    mod = _load_integration_conftest_module(monkeypatch)
    mod.app.config["SQLALCHEMY_DATABASE_URI"] = uri
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.delenv("XDIST_CELERY", raising=False)

    with patch("subprocess.Popen") as popen_mock:
        gen = mod.xdist_celery_worker.__wrapped__()
        with pytest.raises(pytest.UsageError, match="SQLite"):
            next(gen)
        popen_mock.assert_not_called()
