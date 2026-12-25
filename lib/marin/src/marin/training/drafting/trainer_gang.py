# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Coordinate the Iris tasks of a DSpark trainer that spans several nodes.

Task 0 leads: it runs the pipeline step, the Mooncake master and the teacher jobs, and mirrors checkpoints.
It publishes what the other tasks need as Iris endpoints, and they wait for them.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from iris.client.client import iris_ctx
from iris.cluster.client.job_info import JobInfo, get_job_info
from rigging.timing import Duration, ExponentialBackoff

logger = logging.getLogger(__name__)

TRAINER_GPUS_PER_NODE = 4
# vLLM and torchrun both default to 29500; a distinct port keeps a trainer node from blocking a teacher on the same host.
RENDEZVOUS_PORT = 29617
INPUTS_ENDPOINT = "dspark-trainer-inputs"
TEACHERS_ENDPOINT = "dspark-trainer-teachers"
# The leader stages data and starts the teacher jobs before it publishes their addresses.
_PUBLISH_TIMEOUT = Duration.from_seconds(3600)


@dataclass(frozen=True)
class TrainerNode:
    """This task's place among the trainer's Iris tasks; node 0 leads."""

    rank: int
    count: int
    leader_host: str

    @property
    def is_leader(self) -> bool:
        return self.rank == 0


ONE_NODE = TrainerNode(rank=0, count=1, leader_host="127.0.0.1")


def trainer_node_count(trainer_ranks: int) -> int:
    if trainer_ranks <= TRAINER_GPUS_PER_NODE:
        return 1
    if trainer_ranks % TRAINER_GPUS_PER_NODE:
        raise ValueError(f"A multi-node trainer needs a multiple of {TRAINER_GPUS_PER_NODE} ranks, got {trainer_ranks}")
    return trainer_ranks // TRAINER_GPUS_PER_NODE


def _job_info() -> JobInfo:
    info = get_job_info()
    if info is None:
        raise ValueError("A multi-node trainer must run as an Iris job")
    return info


def current_task() -> tuple[int, int, str]:
    """Return this Iris task's index, the job's task count and this task's reachable address."""
    info = _job_info()
    return info.task_index, info.num_tasks, info.advertise_host


def _attempt_name(name: str, attempt: int) -> str:
    return f"{name}-attempt-{attempt}"


def _leader_attempt() -> int:
    return iris_ctx().client.task_status(_job_info().job_id.task(0)).current_attempt_number


@contextmanager
def published(name: str, address: str, metadata: dict[str, str]) -> Iterator[None]:
    """Publish ``metadata`` under ``name`` for the other tasks while the context is open.

    The name carries the leader's attempt number, so after the leader is retried the other tasks
    never pick up what a dead attempt published.
    """
    attempt_name = _attempt_name(name, _job_info().attempt_id)
    with iris_ctx().registry.registered(attempt_name, address, metadata):
        logger.info("Published %s at %s", attempt_name, address)
        yield


def wait_for_published(name: str) -> tuple[str, dict[str, str]]:
    """Wait until the leader's current attempt publishes ``name`` and return its address and metadata."""
    found: list[tuple[str, dict[str, str]]] = []

    def available() -> bool:
        attempt_name = _attempt_name(name, _leader_attempt())
        result = iris_ctx().resolver.resolve(attempt_name)
        if result.is_empty:
            return False
        endpoint = result.first()
        found.append((endpoint.url, dict(endpoint.metadata)))
        return True

    ExponentialBackoff(initial=2, maximum=30).wait_until_or_raise(
        available, timeout=_PUBLISH_TIMEOUT, error_message=f"The trainer leader never published {name}"
    )
    return found[0]


def teacher_urls_metadata(urls: list[str]) -> dict[str, str]:
    return {"urls": json.dumps(urls)}


def teacher_url_for(node: TrainerNode, metadata: dict[str, str]) -> str:
    """Spread trainer nodes over the published teachers: node ``k`` uses teacher ``k`` modulo their count."""
    urls = json.loads(metadata["urls"])
    return urls[node.rank % len(urls)]
