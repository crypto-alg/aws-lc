# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0 OR ISC

import os
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import docker
from pydantic import BaseModel, computed_field
from strands.sandbox.docker import DockerSandbox

from .git import Git
from .target import IntegrationTarget, OmnibusJob

_RUNNER_TIMEOUT = 3600
_CONTAINER_AWSLC = Path("/aws-lc")
_CONTAINER_SRC = Path("/autofix-src")
_PRINT_FAILED_TEST_OUTPUT = {"VERBOSE": "1", "CTEST_OUTPUT_ON_FAILURE": "1"}


class JobResult(BaseModel):
    """One replayed CI job: what ran, how it exited, and the file that holds its full output."""
    target: str
    arch: str
    image: str
    exit_code: int
    log: Path


class ReplayResult(BaseModel):
    jobs: list[JobResult]

    @computed_field
    @property
    def passed(self) -> bool:
        return bool(self.jobs) and all(job.exit_code == 0 for job in self.jobs)


class Sandbox:
    """Give the harness separate methods to set up, run, and check the fix for one failed integration target."""

    def __init__(self, root: Path, target: IntegrationTarget, registry: str):
        """Clone aws-lc and the downstream repos at their failing commits, and set what the agent may edit.

        Raise ValueError if this machine's arch has no failed job, since a replay of no jobs would pass.
        """
        self.jobs = target.on(platform.machine())
        if not self.jobs:
            raise ValueError(f"{target.dir_name} has no failed CI job on {platform.machine()}")

        self.root = root.resolve()
        self.target = target
        self.images = f"{registry}/aws-lc"
        self.docker = docker.from_env()

        self.awslc = Git.clone(target.awslc, self.root / "aws-lc")
        self.src = self.root / "src"
        for repo in target.repos:
            Git.clone(repo, self.src / repo.name)
        self.git_repos = {"aws-lc", *(f"src/{repo.name}" for repo in target.repos)}
        self.siblings = target.required_siblings(OmnibusJob.load(self.awslc.path))

        patch_dirs = target.patch_dirs(self.awslc.path)
        for patch_dir in patch_dirs:
            (self.awslc.path / patch_dir).mkdir(exist_ok=True)
        self.editable = [*patch_dirs, target.runner]

        self.replay_logs = self.root / "replay-logs"
        self.replay_logs.mkdir()

    @contextmanager
    def agent_container(self) -> Iterator[DockerSandbox]:
        """Start an idle container for the agent's tools to run in, and remove it on exit.

        Everything is read-only except the editable paths. The container has no network and no Linux capabilities.
        """
        container = self.docker.containers.run(
            f"{self.images}/{self.jobs[0].image}",
            ["sleep", "infinity"],
            working_dir=str(self.root),
            volumes=[
                f"{self.root}:{self.root}:ro",
                *(f"{self.awslc.path / path}:{self.awslc.path / path}:rw" for path in self.editable),
            ],
            network_mode="none",
            user=f"{os.getuid()}:{os.getgid()}",
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            detach=True,
        )
        try:
            yield DockerSandbox(container.name)
        finally:
            container.remove(force=True)

    @cache
    def replay(self, diff: str) -> ReplayResult:
        """Rerun this arch's failed CI jobs and required sibling jobs on a fresh aws-lc copy with the diff applied.

        The failed jobs use the local downstream repos. Each job's full output, with the output of failed tests, goes to
        a file in replay_logs.
        """
        copy = self.awslc.copy(self.root)
        copy.apply(diff)
        jobs = [(target, env) for target in [self.target, *self.siblings] for env in target.on(platform.machine())]
        results = []

        try:
            for target, env in jobs:
                git_env = Git.config_env({"safe.directory": "*"} | {
                    f"url.file://{_CONTAINER_SRC / repo.name}.insteadOf": repo.url for repo in target.repos
                })
                container = self.docker.containers.run(
                    f"{self.images}/{env.image}",
                    ["bash", "-c", target.script(env)],
                    working_dir=str(_CONTAINER_AWSLC),
                    volumes=[
                        f"{copy.path}:{_CONTAINER_AWSLC}:rw",
                        *(f"{copy.path / path}:{_CONTAINER_AWSLC / path}:ro" for path in [".git", *self.editable]),
                        f"{self.src}:{_CONTAINER_SRC}:ro",
                    ],
                    network_mode="bridge",
                    environment=env.env_vars | git_env | _PRINT_FAILED_TEST_OUTPUT,
                    sysctls={"net.ipv6.conf.all.disable_ipv6": "0"} if env.ipv6 else {},
                    security_opt=["no-new-privileges"],
                    init=True,
                    detach=True,
                )
                try:
                    exit_code = container.wait(timeout=_RUNNER_TIMEOUT)["StatusCode"]
                    log = self.replay_logs / f"{target.dir_name}-{env.image.replace(':', '-')}.log"
                    log.write_bytes(container.logs())
                    results.append(JobResult(target=target.dir_name, arch=env.arch, image=env.image,
                                             exit_code=exit_code, log=log))
                finally:
                    container.remove(force=True)
        finally:
            # Delete the copy from the container.
            self.docker.containers.run(
                f"{self.images}/{self.jobs[0].image}",
                ["find", str(_CONTAINER_AWSLC), "-mindepth", "1", "-delete"],
                volumes=[f"{copy.path}:{_CONTAINER_AWSLC}:rw"],
                network_mode="none",
                remove=True,
            )
            copy.path.rmdir()
        return ReplayResult(jobs=results)
