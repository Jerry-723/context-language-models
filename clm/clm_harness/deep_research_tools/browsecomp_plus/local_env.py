# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Local and Apptainer-isolated subprocess environments for ClmAgent.

ClmAgent uses three environment calls: ``exec(command, timeout_sec)``,
``upload_file(local, remote)`` and ``download_file(remote, local)``.
``LocalBashEnvironment`` backs them with ``bash -c`` in a per-question working
directory on the same machine, so no container runtime is needed. The agent's
commands run with the runner's user permissions.

``ApptainerBashEnvironment`` wraps each ``bash -c`` command in
``apptainer exec --containall`` against a read-only ``.sif`` image, binding
only the current question's directory (``rw``), this shard's context mirror
directory (``rw``), and the ``bcp_search`` / ``bcp_get_document`` directory
(``ro``). This isolates both the host filesystem and concurrent questions
without requiring Docker.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

from harbor.environments.base import ExecResult

_STRIPPED_RUNTIME_ENV_EXACT = frozenset({
    "APPTAINER_BIND",
    "APPTAINER_BINDPATH",
    "APPTAINER_MOUNT",
    "APPTAINER_HOME",
    "SINGULARITY_BIND",
    "SINGULARITY_BINDPATH",
    "SINGULARITY_MOUNT",
    "SINGULARITY_HOME",
})
_STRIPPED_RUNTIME_ENV_PREFIXES = ("APPTAINERENV_", "SINGULARITYENV_")


def resolve_apptainer_bin(explicit: str = "") -> str:
    """Return the path to ``apptainer`` or ``singularity``, or raise FileNotFoundError."""
    if explicit:
        found = shutil.which(explicit)
        if found:
            return found
        p = Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise FileNotFoundError(f"Apptainer runtime not found or not executable: {explicit}")
    for candidate in ("apptainer", "singularity"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(
        "Neither 'apptainer' nor 'singularity' was found on PATH; "
        "load the cluster module or pass --apptainer-bin / APPTAINER_BIN."
    )


class LocalBashEnvironment:
    def __init__(self, workdir: str | Path, env: dict[str, str] | None = None,
                 default_timeout: int = 120) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        if env:
            self.env.update(env)
        self.default_timeout = default_timeout

    async def exec(self, command: str, timeout_sec: int | None = None, **_: object) -> ExecResult:
        return await asyncio.to_thread(self._exec_sync, command,
                                       timeout_sec or self.default_timeout)

    def _run_subprocess(
        self, argv: list[str], *, cwd: str, env: dict[str, str], timeout_sec: int
    ) -> ExecResult:
        try:
            p = subprocess.run(argv, cwd=cwd, env=env,
                               capture_output=True, text=True, errors="replace",
                               timeout=timeout_sec)
            return ExecResult(stdout=p.stdout, stderr=p.stderr, return_code=p.returncode)
        except subprocess.TimeoutExpired as e:
            out, err = e.stdout or "", e.stderr or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            return ExecResult(stdout=out,
                              stderr=(err + f"\n[command timed out after {timeout_sec}s]").strip(),
                              return_code=124)

    def _exec_sync(self, command: str, timeout_sec: int) -> ExecResult:
        return self._run_subprocess(
            ["bash", "-c", command],
            cwd=str(self.workdir),
            env=self.env,
            timeout_sec=timeout_sec,
        )

    async def upload_file(self, local_path: str, remote_path: str) -> None:
        Path(remote_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, remote_path)

    async def download_file(self, remote_path: str, local_path: str) -> None:
        shutil.copyfile(remote_path, local_path)

    async def upload_dir(self, local_path: str, remote_path: str) -> None:
        dst = Path(remote_path)
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_path, dst)


class ApptainerBashEnvironment(LocalBashEnvironment):
    """Per-question sandbox using ``apptainer exec --containall``.

    Only ``home_dir`` (the question's root dir, mounted as ``--home``),
    ``ctx_root`` (this shard's live-context mirror dir, ``rw``), and
    ``tools_bin`` (the ``bcp_search`` / ``bcp_get_document`` dir, ``ro``) are
    exposed inside the container. Host files, other questions, and result
    directories are invisible; ``/tmp`` is isolated per invocation; and host
    ``APPTAINER_BIND*`` / ``SINGULARITY_BIND*`` / ``*ENV_*`` overrides are
    stripped so cluster defaults cannot leak host storage into the sandbox.
    """

    def __init__(
        self,
        workdir: str | Path,
        *,
        home_dir: str | Path,
        ctx_root: str | Path,
        tools_bin: str | Path,
        image: str | Path,
        env: dict[str, str] | None = None,
        runtime: str = "",
        extra_binds: list[str] | None = None,
        default_timeout: int = 120,
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.home_dir = Path(home_dir).resolve()
        self.ctx_root = Path(ctx_root).resolve()
        self.tools_bin = Path(tools_bin).resolve()
        self.image = Path(image).resolve()
        if not self.image.exists():
            raise FileNotFoundError(f"Apptainer image not found: {self.image}")
        if not self.tools_bin.is_dir():
            raise FileNotFoundError(f"Tools bin directory not found: {self.tools_bin}")
        self.runtime = resolve_apptainer_bin(runtime)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.ctx_root.mkdir(parents=True, exist_ok=True)
        self.container_env = dict(env or {})
        self.extra_binds = list(extra_binds or [])
        self.default_timeout = default_timeout

    def _host_env(self) -> dict[str, str]:
        """Host environment for launching Apptainer, with bind/env leaks stripped."""
        return {
            k: v
            for k, v in os.environ.items()
            if k not in _STRIPPED_RUNTIME_ENV_EXACT
            and not k.startswith(_STRIPPED_RUNTIME_ENV_PREFIXES)
        }

    def build_command(self, command: str) -> list[str]:
        argv = [
            self.runtime,
            "--silent",
            "exec",
            "--containall",
            "--home", f"{self.home_dir}:{self.home_dir}",
            "--bind", f"{self.ctx_root}:{self.ctx_root}:rw",
            "--bind", f"{self.tools_bin}:{self.tools_bin}:ro",
        ]
        for spec in self.extra_binds:
            argv.extend(["--bind", spec])
        argv.extend(["--pwd", str(self.workdir)])
        for key, value in sorted(self.container_env.items()):
            if key == "HOME":
                continue  # --home already sets HOME; --env HOME triggers an Apptainer stderr warning
            argv.extend(["--env", f"{key}={value}"])
        argv.extend([str(self.image), "bash", "-c", command])
        return argv

    def _exec_sync(self, command: str, timeout_sec: int) -> ExecResult:
        return self._run_subprocess(
            self.build_command(command),
            cwd=str(self.workdir),
            env=self._host_env(),
            timeout_sec=timeout_sec,
        )
