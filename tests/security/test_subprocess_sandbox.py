"""Tests for subprocess sandbox — secure process execution."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import tempfile
from unittest import mock

import pytest

from openjarvis.core import get_python_executable
from openjarvis.security import subprocess_sandbox
from openjarvis.security.subprocess_sandbox import (
    build_safe_env,
    kill_process_tree,
    run_sandboxed,
)


def _python_command(code: str) -> str:
    """Build a ``python -c`` command line quoted for the platform's shell.

    ``run_sandboxed`` uses ``shell=True``: ``/bin/sh`` on POSIX and ``cmd.exe``
    on Windows. Each needs its own quoting rules.
    """
    argv = [get_python_executable(), "-c", code]
    if sys.platform == "win32":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


# ---------------------------------------------------------------------------
# build_safe_env tests
# ---------------------------------------------------------------------------


class TestBuildSafeEnv:
    def test_only_safe_vars_included(self) -> None:
        env = build_safe_env()
        # All keys should be from the safe set
        safe_keys = {
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "TERM",
            "SHELL",
            "LC_ALL",
            "LC_CTYPE",
            "TMPDIR",
            "TZ",
        }
        if sys.platform == "win32":
            safe_keys |= {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"}
        for key in env:
            assert key in safe_keys

    def test_passthrough_works(self) -> None:
        os.environ["MY_CUSTOM_VAR_FOR_TEST"] = "hello"
        try:
            env = build_safe_env(passthrough=["MY_CUSTOM_VAR_FOR_TEST"])
            assert env.get("MY_CUSTOM_VAR_FOR_TEST") == "hello"
        finally:
            del os.environ["MY_CUSTOM_VAR_FOR_TEST"]

    def test_extra_vars_added(self) -> None:
        env = build_safe_env(extra={"FOO": "bar", "BAZ": "qux"})
        assert env["FOO"] == "bar"
        assert env["BAZ"] == "qux"

    def test_unknown_env_var_excluded(self) -> None:
        os.environ["SUPER_SECRET_KEY_XYZ"] = "secret"
        try:
            env = build_safe_env()
            assert "SUPER_SECRET_KEY_XYZ" not in env
        finally:
            del os.environ["SUPER_SECRET_KEY_XYZ"]


# ---------------------------------------------------------------------------
# run_sandboxed tests
# ---------------------------------------------------------------------------


class TestRunSandboxed:
    def test_simple_echo(self) -> None:
        result = run_sandboxed(_python_command("print('hello')"), timeout=10.0)
        assert result.returncode == 0
        assert "hello" in result.stdout
        assert not result.timed_out
        assert not result.killed

    def test_timeout_kills_process(self) -> None:
        result = run_sandboxed(
            _python_command("import time; time.sleep(60)"), timeout=1.0
        )
        assert result.timed_out
        assert result.killed
        assert result.returncode == -1

    def test_working_dir(self) -> None:
        command = _python_command("import os; print(os.getcwd())")
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sandboxed(command, working_dir=tmpdir, timeout=10.0)
            assert result.returncode == 0
            assert os.path.realpath(result.stdout.strip()) == os.path.realpath(tmpdir)

    def test_env_isolation(self) -> None:
        os.environ["TEST_SECRET"] = "super_secret_value"
        try:
            code = "import os; print(os.environ.get('TEST_SECRET', ''))"
            result = run_sandboxed(_python_command(code), timeout=10.0)
            assert result.returncode == 0
            assert "super_secret_value" not in result.stdout
        finally:
            del os.environ["TEST_SECRET"]

    def test_output_truncation(self) -> None:
        # Generate output larger than max_output_bytes
        result = run_sandboxed(
            _python_command("print('A' * 200)"),
            timeout=10.0,
            max_output_bytes=50,
        )
        assert result.returncode == 0
        assert len(result.stdout) <= 50

    def test_non_zero_exit_code(self) -> None:
        result = run_sandboxed(_python_command("raise SystemExit(42)"), timeout=10.0)
        assert result.returncode == 42
        assert not result.timed_out


# ---------------------------------------------------------------------------
# kill_process_tree tests
# ---------------------------------------------------------------------------


class TestKillProcessTree:
    def test_no_crash_on_nonexistent_pid(self) -> None:
        # Should not raise on a PID that doesn't exist
        kill_process_tree(999999999)


# ---------------------------------------------------------------------------
# Platform-specific behaviour (mocked, runs everywhere)
# ---------------------------------------------------------------------------


class TestWindowsBehaviour:
    def test_windows_env_keeps_system_variables(self, monkeypatch) -> None:
        monkeypatch.setattr(subprocess_sandbox.sys, "platform", "win32")
        monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
        monkeypatch.setenv("PATHEXT", ".COM;.EXE")
        env = build_safe_env()
        assert env["SYSTEMROOT"] == r"C:\Windows"
        assert env["PATHEXT"] == ".COM;.EXE"

    def test_posix_env_drops_windows_variables(self, monkeypatch) -> None:
        monkeypatch.setattr(subprocess_sandbox.sys, "platform", "linux")
        monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
        assert "SYSTEMROOT" not in build_safe_env()

    def test_taskkill_is_bounded_and_uses_absolute_path(self, monkeypatch) -> None:
        monkeypatch.setattr(subprocess_sandbox.sys, "platform", "win32")
        monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        kill = mock.Mock()
        monkeypatch.setattr(subprocess_sandbox.subprocess, "run", run)
        monkeypatch.setattr(subprocess_sandbox.os, "kill", kill)

        kill_process_tree(1234)

        argv = run.call_args.args[0]
        assert argv[0] == os.path.join(r"C:\Windows", "System32", "taskkill.exe")
        assert argv[1:] == ["/PID", "1234", "/T", "/F"]
        assert run.call_args.kwargs["timeout"] > 0
        kill.assert_not_called()

    @pytest.mark.parametrize(
        "failure",
        [
            subprocess.TimeoutExpired(["taskkill"], 5),
            OSError("taskkill missing"),
            subprocess.CompletedProcess([], 128, "", "not found"),
        ],
        ids=["timeout", "missing", "nonzero"],
    )
    def test_taskkill_failure_falls_back_to_terminate(
        self, monkeypatch, failure
    ) -> None:
        monkeypatch.setattr(subprocess_sandbox.sys, "platform", "win32")
        if isinstance(failure, BaseException):
            run = mock.Mock(side_effect=failure)
        else:
            run = mock.Mock(return_value=failure)
        kill = mock.Mock()
        monkeypatch.setattr(subprocess_sandbox.subprocess, "run", run)
        monkeypatch.setattr(subprocess_sandbox.os, "kill", kill)

        kill_process_tree(1234)

        kill.assert_called_once_with(1234, signal.SIGTERM)

    def test_process_that_survives_kill_does_not_raise(self, monkeypatch) -> None:
        """A process that ignores every kill must not hang or raise."""
        proc = mock.Mock(pid=4321)
        proc.communicate.side_effect = subprocess.TimeoutExpired(["cmd"], 1)
        proc.poll.return_value = None
        monkeypatch.setattr(
            subprocess_sandbox.subprocess, "Popen", mock.Mock(return_value=proc)
        )
        monkeypatch.setattr(subprocess_sandbox, "kill_process_tree", mock.Mock())

        result = run_sandboxed("anything", timeout=0.1)

        assert result.timed_out
        assert not result.killed
        assert result.returncode == -1
        proc.kill.assert_called_once()
        # initial run + reap after tree kill + reap after direct kill
        assert proc.communicate.call_count == 3
