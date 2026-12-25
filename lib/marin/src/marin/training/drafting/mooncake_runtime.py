# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the Mooncake master beside a live-teacher trainer and log how busy the trainer and teacher are."""

import logging
import os
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests
from iris.cluster.client.job_info import get_job_info
from rigging.timing import Duration, ExponentialBackoff

logger = logging.getLogger(__name__)

MOONCAKE_RPC_PORT = 50051
_MOONCAKE_MASTER_TIMEOUT = Duration.from_seconds(60)
_UTILIZATION_LOG_INTERVAL = Duration.from_seconds(30)
_VLLM_PROMPT_TOKENS = "vllm:prompt_tokens_total"
_VLLM_RUNNING = "vllm:num_requests_running"
_VLLM_WAITING = "vllm:num_requests_waiting"


def task_address() -> str:
    info = get_job_info()
    if info is None:
        raise ValueError("Live Mochi training needs an Iris task address that the teacher job can reach")
    return info.advertise_host


def _master_is_listening() -> bool:
    try:
        socket.create_connection(("127.0.0.1", MOONCAKE_RPC_PORT), timeout=1).close()
    except OSError:
        return False
    return True


@contextmanager
def mooncake_master(python: str) -> Iterator[None]:
    """Run the Mooncake master from the trainer environment while the context is open."""
    env = dict(os.environ)
    # The CUDA 13 Mooncake build loads libcudart.so.13, which the trainer's torch wheels install.
    cuda_runtime = sorted(Path(python).parents[1].glob("lib/python*/site-packages/nvidia/cu13/lib"))
    if cuda_runtime:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(cuda_runtime[0]), env.get("LD_LIBRARY_PATH"))))
    command = [
        str(Path(python).with_name("mooncake_master")),
        f"--rpc_port={MOONCAKE_RPC_PORT}",
        "--rpc_thread_num=8",
        "--enable_disk_eviction=false",
        "--logtostderr=true",
    ]
    with subprocess.Popen(command, env=env) as master:
        try:
            ExponentialBackoff(initial=0.25, maximum=2).wait_until_or_raise(
                lambda: master.poll() is not None or _master_is_listening(),
                timeout=_MOONCAKE_MASTER_TIMEOUT,
                error_message="The Mooncake master did not start listening",
            )
            if master.poll() is not None:
                raise RuntimeError(f"The Mooncake master exited with status {master.returncode}")
            yield
        finally:
            master.terminate()


def metric_totals(text: str) -> dict[str, float]:
    """Sum each tracked vLLM metric over its engines and labels in a Prometheus exposition."""
    totals = dict.fromkeys((_VLLM_PROMPT_TOKENS, _VLLM_RUNNING, _VLLM_WAITING), 0.0)
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        metric = name.split("{", 1)[0]
        if metric in totals:
            totals[metric] += float(value.split()[0])
    return totals


def _trainer_gpus() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return " ".join(
        f"{util.strip()}%/{int(memory) / 1024:.0f}GiB"
        for util, memory in (line.split(",") for line in result.stdout.splitlines())
    )


@contextmanager
def utilization_log(metrics_urls: list[str]) -> Iterator[None]:
    """Log trainer GPU use and the teachers' summed prompt throughput and queue every interval while training runs."""

    stop = threading.Event()

    def run() -> None:
        previous = None
        while not stop.wait(_UTILIZATION_LOG_INTERVAL.to_seconds()):
            try:
                samples = [metric_totals(requests.get(url, timeout=10).text) for url in metrics_urls]
                totals = {name: sum(sample[name] for sample in samples) for name in samples[0]}
                now = time.monotonic()
                rate = (totals[_VLLM_PROMPT_TOKENS] - previous[1]) / (now - previous[0]) if previous is not None else 0.0
                previous = (now, totals[_VLLM_PROMPT_TOKENS])
                logger.info(
                    "Utilization: trainer GPUs %s; teachers %.0f prompt tokens/s, %d running, %d waiting",
                    _trainer_gpus(),
                    rate,
                    totals[_VLLM_RUNNING],
                    totals[_VLLM_WAITING],
                )
            except Exception:
                # Monitoring must never stop training; the next interval tries again.
                logger.exception("Could not sample utilization")

    thread = threading.Thread(target=run, name="dspark-utilization", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
