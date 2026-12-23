# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train and export DSpark with a live teacher or cached teacher activations."""

import json
import logging
import math
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol

import numpy as np
import requests
import rigging
from iris.cluster.client.job_info import get_job_info
from levanter.compat.hf_checkpoints import SAFE_TENSORS_INDEX_NAME
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration, ExponentialBackoff
from safetensors import safe_open
from transformers.utils import CONFIG_NAME

from marin.execution.artifact import Artifact
from marin.external_dependencies import VLLM_GPU_RELEASE
from marin.inference.config import InferenceModelConfig, RemoteInferenceConfig, VllmEngineConfig
from marin.inference.iris import remote_inference
from marin.inference.vllm_server import IsolatedCudaVllm, VllmEnvironment, VllmLauncherWithEnvironment, VllmType
from marin.training.drafting.activation_store import OBJECT_STORE_BACKEND
from marin.training.drafting.checkpoint_sync import CheckpointSync
from marin.training.drafting.dspark_data import (
    ARROW_DATASET_DIR,
    DRAFT_CONFIG_FILE,
    DRAFT_LAYER_TYPE,
    EMBEDDING,
    FINAL_NORM,
    GATE_DOWN,
    GATE_UP,
    LM_HEAD,
    PREPARED_DIR,
    SPLITS_FILE,
    TOKEN_FREQUENCIES_FILE,
    DraftDataConfig,
    PreparedSplits,
    draft_decoder_config,
    tensor_files,
)

logger = logging.getLogger(__name__)

SPECULATORS_REPOSITORY = "https://github.com/atutej/speculators.git"
SPECULATORS_REVISION = "eeb5560d14f1ab8f03d27c157b4bd06bb50a38cb"
VLLM_SOURCE_COMMIT = "47a8e415bff17b9376f02d9b92edcc67e962eaee"
_TEACHER_PORT = 18000
HF_DRAFT_SUBDIRECTORY = "hf"
HIDDEN_STATES_DIR = "hidden_states"
RESUME_DIR = "resume"
CHECKPOINT_LAYOUT = "step"
KEPT_LOCAL_CHECKPOINTS = 3
DEFAULT_DRAFT_SEED = 42
DEFAULT_CHECKPOINT_EVERY_STEPS = 1000
_EPOCHS = 1
_MARKOV_HEAD = "vanilla"
_LOSS_IMPLEMENTATION = "eager"
_D2T_FILE = "d2t.npy"
_T2D_FILE = "t2d.npy"
_D2T_TENSOR = "d2t"
_SPECULATOR_TYPE = "dspark"
_SAMPLE_FROM_ANCHOR = True
_ENABLE_CONFIDENCE_HEAD = True
_CONFIDENCE_HEAD_WITH_MARKOV = True
MOONCAKE_REQUIREMENT = "mooncake-transfer-engine-cuda13==0.3.14"
HS_CONNECTORS_REQUIREMENT = (
    f"hs-connectors @ git+{SPECULATORS_REPOSITORY}@{SPECULATORS_REVISION}#subdirectory=hs_connectors"
)
_MOONCAKE_RPC_PORT = 50051
_MOONCAKE_METADATA_SERVER = "P2PHANDSHAKE"
_MOONCAKE_PROTOCOL = "rdma"
# Full-length sequences each teacher GPU can hold until the trainer reads and deletes them.
_TEACHER_SLOTS_PER_GPU = 16
# Each teacher GPU writes this many samples at once, each staged in the writer's local buffer.
_TEACHER_WRITER_THREADS = 4
# Speculators' data workers each fetch one sample at a time, so a live teacher sees trainer ranks times this many
# requests in flight. Each worker also holds its samples in host memory: at 32K tokens, sixteen workers per rank
# with two prefetched batches exceeded a GB200 node's 768 GB.
_LIVE_DATA_WORKERS_PER_RANK = 8
_LIVE_PREFETCH_FACTOR = 1
# Samples each trainer rank requests ahead of its dataloader; they wait in the teacher's store rather than trainer
# memory. With four ranks and the workers' own requests, a 32-GPU teacher sees about four per GPU, the load at which
# its prefill peaked.
_LIVE_GENERATION_LOOKAHEAD_PER_RANK = 24
_FILE_DATA_WORKERS_PER_RANK = 2
_FILE_PREFETCH_FACTOR = 2
_MOONCAKE_MASTER_TIMEOUT = Duration.from_seconds(60)
_UTILIZATION_LOG_INTERVAL = Duration.from_seconds(30)
_VLLM_PROMPT_TOKENS = "vllm:prompt_tokens_total"
_VLLM_RUNNING = "vllm:num_requests_running"
_VLLM_WAITING = "vllm:num_requests_waiting"
_PREPARE_TRAINER_INPUTS = """
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from speculators.train.distributed_batch_sampler import MultipackDistributedBatchSamplerV2
from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution

(
    dataset_path, train_rows, seq_len, step_budget, freq_path,
    d2t_path, t2d_path, draft_size, target_size, ranks,
) = sys.argv[1:]
if torch.cuda.device_count() != int(ranks):
    raise RuntimeError("Trainer CUDA devices disagree with the recipe")
# Count epoch-zero batches exactly as Speculators does, without starting the teacher.
lengths = load_from_disk(dataset_path).select(range(int(train_rows))).with_format(None)["seq_len"]
sampler = MultipackDistributedBatchSamplerV2(
    batch_max_length=int(seq_len), lengths=list(lengths), num_replicas=int(ranks), rank=0,
)
epoch_steps = len(sampler)
steps = min(epoch_steps, int(step_budget))
if steps == 0:
    raise RuntimeError("The prepared mix has no packed training batches")
freq = {int(k): v for k, v in json.loads(Path(freq_path).read_text()).items()}
d2t, t2d = build_vocab_mappings_from_distribution(freq, int(draft_size), int(target_size))
np.save(d2t_path, d2t.numpy())
np.save(t2d_path, t2d.numpy())
print(json.dumps({
    "steps": steps,
    "epoch_steps": epoch_steps,
    "packages": {name: version(name) for name in ("torch", "transformers", "datasets")},
}))
"""


@dataclass(frozen=True)
class TrainerInputs:
    """Step counts and package versions measured before training starts."""

    steps: int
    epoch_steps: int
    packages: dict[str, str]


@dataclass(frozen=True)
class DraftRecipe:
    """DSpark model and optimizer settings."""

    data: DraftDataConfig
    feature_taps: tuple[int, ...]
    max_anchors: int
    max_steps: int
    trainer_ranks: int
    teacher_replicas: int
    cross_entropy_weight: float
    total_variation_weight: float
    optimizer: Literal["muon", "adamw"]
    lr_schedule: Literal["linear", "cosine", "none"]
    draft_layers: int
    draft_intermediate_size: int | None = None
    draft_vocab_size: int = 32000
    block_size: int = 8
    markov_rank: int = 256
    learning_rate: float = 3e-4
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS
    seed: int = DEFAULT_DRAFT_SEED

    def __post_init__(self) -> None:
        if self.draft_layers <= 0 or (self.draft_intermediate_size is not None and self.draft_intermediate_size <= 0):
            raise ValueError("Draft layer count and intermediate size must be positive")
        if not self.feature_taps or tuple(sorted(set(self.feature_taps))) != self.feature_taps:
            raise ValueError("Feature taps must be strictly increasing")
        if self.feature_taps[0] < 0 or self.feature_taps[-1] >= self.data.shape.num_hidden_layers:
            raise ValueError("Feature taps must precede the final pre-norm distillation tap")
        if not 0 < self.draft_vocab_size < self.data.shape.vocab_size:
            raise ValueError("The draft vocabulary must be a strict subset of the teacher vocabulary")
        max_length = self.data.max_sequence_length
        if not max_length > self.block_size or not 0 < self.max_anchors <= max_length:
            raise ValueError("The sequence length and anchor budget must fit the draft block")
        if min(self.max_steps, self.trainer_ranks, self.teacher_replicas, self.checkpoint_every_steps) <= 0:
            raise ValueError("Step budget, checkpoint interval and GPU counts must be positive")

    @property
    def extraction_taps(self) -> tuple[int, ...]:
        return (*self.feature_taps, self.data.shape.num_hidden_layers)

    @property
    def intermediate_size(self) -> int:
        return self.draft_intermediate_size or 3 * self.data.shape.hidden_size // 2


class DSparkExport(Artifact):
    """Training results stored in the draft artifact's provenance record."""

    hf_subdirectory: str = HF_DRAFT_SUBDIRECTORY
    steps: int
    validation: dict[str, float]
    trainer_packages: dict[str, str]
    speculators_revision: str
    vllm_source_commit: str
    loss_implementation: str = _LOSS_IMPLEMENTATION
    source_identity: str | None = None


@dataclass(frozen=True)
class TrainedDraft:
    """Model files selected from Speculators' worker-local checkpoint."""

    directory: Path
    files: tuple[str, ...]
    result: DSparkExport


def _gpu_device_split(visible_devices: str, recipe: DraftRecipe) -> tuple[str, str]:
    """Partition the Iris task's visible GPU IDs into teacher and trainer masks."""

    devices = [device.strip() for device in visible_devices.split(",")]
    total = recipe.teacher_replicas + recipe.trainer_ranks
    if not all(devices) or len(set(devices)) != total or len(devices) != total:
        raise ValueError(f"DSpark needs exactly {total} distinct visible GPUs, got {visible_devices!r}")
    return ",".join(devices[: recipe.teacher_replicas]), ",".join(devices[recipe.teacher_replicas :])


def _worker_gpu_devices() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return visible
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    return ",".join(output.splitlines())


def _install_speculators(scratch: Path, env: dict[str, str], extra_packages: tuple[str, ...]) -> str:
    """Install pinned Speculators and return the isolated Python executable."""
    source = scratch / "speculators"
    trainer_env = scratch / "trainer-env"
    subprocess.run(["git", "init", "--quiet", str(source)], env=env, check=True)
    git = ["git", "-C", str(source)]
    subprocess.run([*git, "fetch", "--depth", "1", SPECULATORS_REPOSITORY, SPECULATORS_REVISION], env=env, check=True)
    subprocess.run([*git, "checkout", "--detach", SPECULATORS_REVISION], env=env, check=True)
    subprocess.run(["uv", "venv", "--python", "3.12", str(trainer_env)], env=env, check=True)
    python = str(trainer_env / "bin" / "python")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--torch-backend",
            "cu130",
            "-e",
            str(source),
            "torch==2.11.0+cu130",
            "torchaudio==2.11.0+cu130",
            "torchvision==0.26.0+cu130",
            "transformers==5.12.1",
            "datasets==5.0.1",
            *extra_packages,
        ],
        env=env,
        check=True,
    )
    return python


def require_supported_vllm_release() -> None:
    """Require the source revision used to qualify teacher extraction."""
    if VLLM_GPU_RELEASE.source_commit != VLLM_SOURCE_COMMIT:
        raise ValueError("Requalify DSpark against the newly promoted vLLM wheel before changing the pin")


def _require_single_worker_teacher(recipe: DraftRecipe) -> None:
    """Keep ShortConv teachers out of the single-worker training path."""
    if recipe.data.shape.sconv:
        raise ValueError("ShortConv DSpark training requires the distributed teacher and cached states")


def _require_training_rows(split: PreparedSplits, ranks: int) -> None:
    if min(split.train, split.validation) < ranks:
        raise ValueError("Each prepared split needs at least one usable row per trainer rank")


def _extraction_speculative_config(recipe: DraftRecipe) -> dict:
    return {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": list(recipe.extraction_taps)}},
    }


def extraction_config(recipe: DraftRecipe, hidden_states: Path) -> tuple[dict, dict]:
    """Return vLLM speculative-decoding and KV-transfer configs for teacher prefill."""

    transfer = {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": str(hidden_states)},
    }
    return _extraction_speculative_config(recipe), transfer


def sequence_bytes(recipe: DraftRecipe) -> int:
    """Return the bf16 hidden states of one full-length sequence; 1.5 GiB for Mochi at 32K tokens."""
    return (recipe.data.max_sequence_length + 1) * len(recipe.extraction_taps) * recipe.data.shape.hidden_size * 2


def _staging_bytes(payload: int) -> int:
    """Return a Mooncake local buffer size for ``payload`` bytes with a quarter in reserve, in whole GiB."""
    return math.ceil(1.25 * payload / 1024**3) * 1024**3


def mooncake_extraction_config(recipe: DraftRecipe, master: str) -> tuple[dict, dict]:
    """Return vLLM configs that write each prefill's hidden states to the Mooncake store at ``master``.

    The connector resolves each teacher host's own address, so one config serves every node.
    """

    transfer = {
        "kv_connector": "MooncakeHiddenStatesConnector",
        "kv_connector_module_path": "hs_connectors.mooncake_hidden_states_connector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "mooncake": {
                "master_server_address": master,
                "metadata_server": _MOONCAKE_METADATA_SERVER,
                "protocol": _MOONCAKE_PROTOCOL,
                "global_segment_size": _TEACHER_SLOTS_PER_GPU * sequence_bytes(recipe),
                # Mooncake's 2 GiB default cannot stage a 5-tap 32K-token sequence (2.25 GiB).
                "local_buffer_size": _staging_bytes(_TEACHER_WRITER_THREADS * sequence_bytes(recipe)),
                "num_writer_threads": _TEACHER_WRITER_THREADS,
            }
        },
    }
    return _extraction_speculative_config(recipe), transfer


class TrainerHiddenStates(Protocol):
    """Where the Speculators trainer reads teacher hidden states."""

    def backend(self) -> tuple[str, dict[str, object]]:
        """Return the Speculators hidden-states backend name and its settings."""
        ...

    def entrypoint(self) -> list[str]:
        """Return the trainer arguments that follow the Python executable."""
        ...

    def packages(self) -> tuple[str, ...]:
        """Return extra requirements for the trainer environment."""
        ...

    def environment(self) -> dict[str, str]:
        """Return environment variables for the trainer processes."""
        ...

    def data_loading(self) -> tuple[int, int]:
        """Return the dataloader workers per trainer rank and batches each prefetches."""
        ...

    def generation_lookahead(self) -> int:
        """Return the samples each trainer rank requests ahead of its dataloader."""
        ...


@dataclass(frozen=True)
class ActivationFiles:
    """Safetensors activation files in a local directory or in object storage."""

    root: StoragePath

    @property
    def _in_object_store(self) -> bool:
        return self.root.scheme in ("s3", "gs")

    def backend(self) -> tuple[str, dict[str, object]]:
        return (OBJECT_STORE_BACKEND if self._in_object_store else "file"), {"hidden_states_path": str(self.root)}

    def entrypoint(self) -> list[str]:
        if self._in_object_store:
            return [str(Path(__file__).with_name("speculators_storage.py"))]
        return ["-m", "speculators.train"]

    def packages(self) -> tuple[str, ...]:
        # Install the checkout's bucket routing in the isolated trainer environment.
        return (str(Path(rigging.__path__[0]).resolve().parents[1]),) if self._in_object_store else ()

    def environment(self) -> dict[str, str]:
        return {}

    def data_loading(self) -> tuple[int, int]:
        return _FILE_DATA_WORKERS_PER_RANK, _FILE_PREFETCH_FACTOR

    def generation_lookahead(self) -> int:
        return 0


@dataclass(frozen=True)
class MooncakeStore:
    """Hidden states that the teacher writes to a Mooncake store and the trainer deletes after reading.

    ``local_host`` is the trainer's address that the teacher hosts can reach, and ``sample_bytes`` the largest
    sample a reader stages.
    """

    master: str
    local_host: str
    sample_bytes: int

    def backend(self) -> tuple[str, dict[str, object]]:
        return "mooncake", {
            "mooncake_master": self.master,
            "mooncake_metadata_server": _MOONCAKE_METADATA_SERVER,
            "mooncake_protocol": _MOONCAKE_PROTOCOL,
            "mooncake_global_segment_gib": 0,
            "mooncake_local_buffer_gib": _staging_bytes(self.sample_bytes) // 1024**3,
        }

    def entrypoint(self) -> list[str]:
        return ["-m", "speculators.train"]

    def packages(self) -> tuple[str, ...]:
        return (MOONCAKE_REQUIREMENT,)

    def environment(self) -> dict[str, str]:
        return {"MOONCAKE_LOCAL_HOSTNAME": self.local_host}

    def data_loading(self) -> tuple[int, int]:
        return _LIVE_DATA_WORKERS_PER_RANK, _LIVE_PREFETCH_FACTOR

    def generation_lookahead(self) -> int:
        return _LIVE_GENERATION_LOOKAHEAD_PER_RANK


def validate_draft(checkpoint: Path, recipe: DraftRecipe, expected_mapping: np.ndarray) -> dict:
    """Check the Qwen3 DSpark serving contract and return its checkpoint config."""

    config = json.loads((checkpoint / CONFIG_NAME).read_text())
    required = {
        "speculators_model_type": _SPECULATOR_TYPE,
        "layer_type": DRAFT_LAYER_TYPE,
        "block_size": recipe.block_size,
        "sample_from_anchor": _SAMPLE_FROM_ANCHOR,
        "aux_hidden_state_layer_ids": list(recipe.feature_taps),
        "mask_token_id": recipe.data.mask_token_id,
        "draft_vocab_size": recipe.draft_vocab_size,
        "markov_rank": recipe.markov_rank,
        "markov_head_type": _MARKOV_HEAD,
        "enable_confidence_head": _ENABLE_CONFIDENCE_HEAD,
        "confidence_head_with_markov": _CONFIDENCE_HEAD_WITH_MARKOV,
    }
    for name, value in required.items():
        if config.get(name) != value:
            raise ValueError(f"DSpark checkpoint has unexpected {name}: {config.get(name)!r}")
    decoder = config["transformer_layer_config"]
    if (
        decoder["model_type"] != DRAFT_LAYER_TYPE
        or decoder["hidden_size"] != recipe.data.shape.hidden_size
        or decoder["vocab_size"] != recipe.data.shape.vocab_size
        or decoder["num_hidden_layers"] != recipe.draft_layers
        or decoder["intermediate_size"] != recipe.intermediate_size
        or config["speculators_config"]["proposal_methods"][0]["speculative_tokens"] != recipe.block_size
    ):
        raise ValueError("DSpark decoder or proposal dimensions disagree with the recipe")

    files = tensor_files(checkpoint)
    expected_shapes = {
        "fc.weight": (recipe.data.shape.hidden_size, len(recipe.feature_taps) * recipe.data.shape.hidden_size),
        LM_HEAD: (recipe.draft_vocab_size, recipe.data.shape.hidden_size),
        "markov_head.markov_w1.weight": (recipe.data.shape.vocab_size, recipe.markov_rank),
        "markov_head.markov_w2.weight": (recipe.draft_vocab_size, recipe.markov_rank),
        "confidence_head.proj.weight": (1, recipe.data.shape.hidden_size + recipe.markov_rank),
    }
    for name, shape in expected_shapes.items():
        with safe_open(checkpoint / files[name], framework="np") as weights:
            if tuple(weights.get_slice(name).get_shape()) != shape:
                raise ValueError(f"DSpark checkpoint has invalid shape for {name}")
    with safe_open(checkpoint / files[_D2T_TENSOR], framework="np") as weights:
        mapping = weights.get_tensor(_D2T_TENSOR)
    target_ids = mapping + np.arange(recipe.draft_vocab_size)
    if (
        mapping.dtype != np.int64
        or not np.array_equal(mapping, expected_mapping)
        or target_ids[0] < 0
        or target_ids[-1] >= recipe.data.shape.vocab_size
        or not (np.diff(target_ids) > 0).all()
    ):
        raise ValueError("DSpark checkpoint has an invalid draft-to-target vocabulary mapping")
    return config


def _prepare_checkpoint(
    *,
    training: Path,
    teacher_identity: str,
    recipe: DraftRecipe,
    expected_steps: int,
    mapping: np.ndarray,
    packages: dict,
) -> TrainedDraft:
    checkpoint = training / str(_EPOCHS - 1)
    state = json.loads((checkpoint / "training_state.json").read_text())
    metrics = json.loads((checkpoint / "val_metrics.json").read_text())
    if (
        state["global_step"] != expected_steps
        or not all(math.isfinite(value) for value in metrics.values())
        or "loss_epoch" not in metrics
    ):
        raise ValueError("DSpark training finished without the requested steps and finite validation metrics")
    config = validate_draft(checkpoint, recipe, mapping)
    # The training-time staging path is not a portable verifier identity.
    config["speculators_config"]["verifier"]["name_or_path"] = teacher_identity
    names = sorted(set(tensor_files(checkpoint).values()))
    index = checkpoint / SAFE_TENSORS_INDEX_NAME
    if index.is_file():
        names.append(index.name)

    (checkpoint / CONFIG_NAME).write_text(json.dumps(config, indent=2) + "\n")
    result = DSparkExport(
        steps=state["global_step"],
        validation=metrics,
        trainer_packages=packages,
        speculators_revision=SPECULATORS_REVISION,
        vllm_source_commit=VLLM_SOURCE_COMMIT,
    )
    return TrainedDraft(checkpoint, (CONFIG_NAME, *names), result)


def _teacher_environment(teacher: Path, recipe: DraftRecipe, hidden_states: Path, devices: str) -> VllmEnvironment:
    speculative, transfer = extraction_config(recipe, hidden_states)
    launcher = VllmLauncherWithEnvironment(
        IsolatedCudaVllm(source=VllmType.MARIN_FORK),
        {
            "CUDA_VISIBLE_DEVICES": devices,
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": "",
            # FlashInfer's Ninja builds can otherwise exhaust the Iris task's memory.
            "MAX_JOBS": "2",
        },
    )
    return VllmEnvironment(
        InferenceModelConfig(
            name=teacher.name,
            path=str(teacher),
            engine_kwargs={"dtype": "bfloat16", "max_model_len": recipe.data.max_sequence_length + 1},
        ),
        port=_TEACHER_PORT,
        timeout_seconds=1800,
        launcher=launcher,
        extra_args=[
            "--enable-expert-parallel",
            "--tensor-parallel-size=1",
            f"--data-parallel-size={recipe.teacher_replicas}",
            "--attention-backend=FLASH_ATTN",
            "--moe-backend=triton",
            f"--speculative-config={json.dumps(speculative)}",
            f"--kv-transfer-config={json.dumps(transfer)}",
        ],
    )


def _write_config_and_build_command(
    teacher: Path,
    recipe: DraftRecipe,
    python: str,
    data: Path,
    scratch: Path,
    training: Path,
    hidden_states: TrainerHiddenStates,
    *,
    train_ratio: float,
    inputs: TrainerInputs,
    endpoint: str | None,
) -> list[str]:
    backend, backend_settings = hidden_states.backend()
    workers, prefetch = hidden_states.data_loading()
    train_config = {
        "speculator_type": _SPECULATOR_TYPE,
        "seed": recipe.seed,
        "verifier": {"verifier_name_or_path": str(teacher)},
        "draft": {
            "draft_config": str(scratch / DRAFT_CONFIG_FILE),
            "draft_vocab_size": recipe.draft_vocab_size,
            "d2t_path": str(scratch / _D2T_FILE),
            "t2d_path": str(scratch / _T2D_FILE),
            "mask_token_id": recipe.data.mask_token_id,
            "target_layer_ids": list(recipe.feature_taps),
        },
        "data": {
            "data_path": str(data / ARROW_DATASET_DIR),
            "train_data_ratio": train_ratio,
            "hidden_states_backend": backend,
            "total_seq_len": recipe.data.max_sequence_length,
            "max_anchors": recipe.max_anchors,
            "num_workers": workers,
            "prefetch_factor": prefetch,
        },
        "backend": backend_settings,
        "generation": (
            {
                "vllm_endpoint": endpoint,
                "on_missing": "generate",
                "on_generate": "delete",
                "generation_lookahead": hidden_states.generation_lookahead(),
            }
            if endpoint is not None
            else {"on_missing": "raise"}
        ),
        "loss": {
            # Dynamo cannot trace repeated calls to the pinned fused loss autotuner.
            "loss_implementation": _LOSS_IMPLEMENTATION,
            "loss_fn": json.dumps({"ce": recipe.cross_entropy_weight, "tv": recipe.total_variation_weight}),
        },
        "optimizer": {"optimizer": recipe.optimizer, "lr": recipe.learning_rate},
        "scheduler": {"scheduler_type": recipe.lr_schedule},
        "trainer": {
            "save_path": str(training),
            # Speculators saves every ``checkpoint_freq`` of an epoch and resumes from the newest one it finds.
            "checkpoint_freq": min(1.0, recipe.checkpoint_every_steps / inputs.epoch_steps),
            "checkpoint_layout": CHECKPOINT_LAYOUT,
            "save_total_limit": KEPT_LOCAL_CHECKPOINTS,
            "epochs": _EPOCHS,
            "max_steps": inputs.steps,
            "gradient_checkpointing": True,
        },
        "dflash": {"block_size": recipe.block_size, "sample_from_anchor": _SAMPLE_FROM_ANCHOR},
        _SPECULATOR_TYPE: {
            "draft_layer_type": DRAFT_LAYER_TYPE,
            "markov_rank": recipe.markov_rank,
            "markov_head_type": _MARKOV_HEAD,
            "enable_confidence_head": _ENABLE_CONFIDENCE_HEAD,
            "confidence_head_with_markov": _CONFIDENCE_HEAD_WITH_MARKOV,
            "confidence_head_alpha": 1.0,
        },
    }
    config_path = scratch / "train.json"
    config_path.write_text(json.dumps(train_config))
    train = [python]
    if recipe.trainer_ranks > 1:
        train += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={recipe.trainer_ranks}"]
    train.extend([*hidden_states.entrypoint(), "--config", str(config_path)])
    return train


def _prepare_trainer_inputs(
    python: str, data: Path, scratch: Path, recipe: DraftRecipe, train_rows: int, env: dict[str, str]
) -> TrainerInputs:
    """Write vocabulary maps and return the step counts and installed package versions."""
    result = json.loads(
        subprocess.check_output(
            [
                python,
                "-c",
                _PREPARE_TRAINER_INPUTS,
                str(data / ARROW_DATASET_DIR),
                str(train_rows),
                str(recipe.data.max_sequence_length),
                str(recipe.max_steps),
                str(data / TOKEN_FREQUENCIES_FILE),
                str(scratch / _D2T_FILE),
                str(scratch / _T2D_FILE),
                str(recipe.draft_vocab_size),
                str(recipe.data.shape.vocab_size),
                str(recipe.trainer_ranks),
            ],
            env=env,
            text=True,
        )
    )
    return TrainerInputs(**result)


def _speculators_environment(devices: str) -> dict[str, str]:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": devices}
    env.pop("PYTHONPATH", None)
    return env


def _fit(
    *,
    teacher_path: Path,
    teacher_identity: str,
    recipe: DraftRecipe,
    scratch: Path,
    hidden_states: TrainerHiddenStates,
    split: PreparedSplits,
    devices: str,
    teacher_endpoint: Callable[[str], AbstractContextManager[str | None]],
    checkpoint_store: StoragePath | None,
) -> TrainedDraft:
    """Train in an isolated Speculators environment.

    ``teacher_endpoint`` receives that environment's Python executable and yields the teacher's
    OpenAI-compatible URL, or None when every hidden state is already cached.
    """
    env = {**_speculators_environment(devices), **hidden_states.environment()}
    data = scratch / "data"
    training = scratch / "checkpoints"
    decoder = draft_decoder_config(
        json.loads((teacher_path / CONFIG_NAME).read_text()),
        recipe.data,
        layers=recipe.draft_layers,
        intermediate_size=recipe.intermediate_size,
    )
    (scratch / DRAFT_CONFIG_FILE).write_text(json.dumps(decoder, indent=2) + "\n")
    python = _install_speculators(scratch, env, hidden_states.packages())
    inputs = _prepare_trainer_inputs(python, data, scratch, recipe, split.train, env)
    logger.info("Training DSpark for %s for %d optimizer steps", teacher_identity, inputs.steps)
    # Without a store the checkpoints stay on this worker and a preempted attempt starts over.
    checkpoints = CheckpointSync(training, checkpoint_store) if checkpoint_store is not None else nullcontext()
    with checkpoints, teacher_endpoint(python) as endpoint:
        train = _write_config_and_build_command(
            teacher_path,
            recipe,
            python,
            data,
            scratch,
            training,
            hidden_states,
            train_ratio=split.train_ratio,
            inputs=inputs,
            endpoint=endpoint,
        )
        subprocess.run(train, env=env, check=True)
    return _prepare_checkpoint(
        training=training,
        teacher_identity=teacher_identity,
        recipe=recipe,
        expected_steps=inputs.steps,
        mapping=np.load(scratch / _D2T_FILE, allow_pickle=False),
        packages=inputs.packages,
    )


def _stage_frozen_weights(source: StoragePath, teacher_path: Path) -> None:
    teacher_path.mkdir()
    index = json.loads((source / SAFE_TENSORS_INDEX_NAME).read_text())
    tensors = (EMBEDDING, LM_HEAD, FINAL_NORM, GATE_DOWN, GATE_UP)
    weights = {name: index["weight_map"][name] for name in tensors}
    for file in (CONFIG_NAME, *sorted(set(weights.values()))):
        (source / file).download_to(str(teacher_path / file))
    (teacher_path / SAFE_TENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": weights}))


def train_cached_draft(
    *,
    teacher: str,
    teacher_identity: str,
    recipe: DraftRecipe,
    scratch: Path,
    hidden_states: StoragePath,
    split: PreparedSplits,
) -> TrainedDraft:
    """Train on cached activations and identify the model files to publish."""

    require_supported_vllm_release()
    _require_training_rows(split, recipe.trainer_ranks)
    teacher_path = scratch / "teacher"
    _stage_frozen_weights(StoragePath(teacher), teacher_path)
    devices = ",".join(_worker_gpu_devices().split(",")[: recipe.trainer_ranks])
    return _fit(
        teacher_path=teacher_path,
        teacher_identity=teacher_identity,
        recipe=recipe,
        scratch=scratch,
        hidden_states=ActivationFiles(hidden_states),
        split=split,
        devices=devices,
        teacher_endpoint=lambda _python: nullcontext(),
        checkpoint_store=None,
    )


def train_and_export(
    *,
    output: str,
    teacher: str,
    teacher_subdirectory: str,
    teacher_identity: str,
    prepared: str,
    recipe: DraftRecipe,
    tokenizer_source: str | None = None,
) -> DSparkExport:
    """Stage the pinned inputs, train on an Iris worker, and publish the HF draft."""

    require_supported_vllm_release()
    _require_single_worker_teacher(recipe)
    source = StoragePath(teacher) / teacher_subdirectory
    prepared_source = StoragePath(prepared) / PREPARED_DIR
    split = PreparedSplits(**json.loads((prepared_source / SPLITS_FILE).read_text()))
    _require_training_rows(split, recipe.trainer_ranks)
    teacher_devices, trainer_devices = _gpu_device_split(_worker_gpu_devices(), recipe)
    checkpoint_store = StoragePath(output) / RESUME_DIR
    with TemporaryDirectory(prefix="marin-dspark-") as directory:
        scratch = Path(directory)
        hidden_states = scratch / HIDDEN_STATES_DIR
        hidden_states.mkdir()
        teacher_path = scratch / "teacher"
        prepared_source.download_to(str(scratch / "data"), recursive=True, batch_size=8)
        logger.info("Staging DSpark teacher %s", teacher_identity)
        source.download_to(str(teacher_path), recursive=True, batch_size=8)
        if tokenizer_source is not None:
            tokenizer_path = StoragePath(tokenizer_source)
            for pattern in ("tokenizer*", "chat_template*", "special_tokens_map.json", "added_tokens.json"):
                for file in (tokenizer_path / pattern).glob():
                    file.download_to(str(teacher_path / file.name))
        draft = _fit(
            teacher_path=teacher_path,
            teacher_identity=teacher_identity,
            recipe=recipe,
            scratch=scratch,
            hidden_states=ActivationFiles(StoragePath(str(hidden_states))),
            split=split,
            devices=trainer_devices,
            teacher_endpoint=lambda _python: _local_teacher_url(
                _teacher_environment(teacher_path, recipe, hidden_states, teacher_devices)
            ),
            checkpoint_store=checkpoint_store,
        )
        export = _publish(draft, output)
        if checkpoint_store.exists():
            checkpoint_store.rmtree()
        return export


@contextmanager
def _local_teacher_url(server: VllmEnvironment) -> Iterator[str]:
    with server:
        yield server.server_url


def _publish(draft: TrainedDraft, output: str) -> DSparkExport:
    export = StoragePath(output) / draft.result.hf_subdirectory
    export.mkdirs()
    for name in draft.files:
        (export / name).upload_from(str(draft.directory / name))
    return draft.result


def _task_address() -> str:
    info = get_job_info()
    if info is None:
        raise ValueError("Live Mochi training needs an Iris task address that the teacher job can reach")
    return info.advertise_host


def _master_is_listening() -> bool:
    try:
        socket.create_connection(("127.0.0.1", _MOONCAKE_RPC_PORT), timeout=1).close()
    except OSError:
        return False
    return True


@contextmanager
def _mooncake_master(python: str) -> Iterator[None]:
    """Run the Mooncake master from the trainer environment while the context is open."""
    env = dict(os.environ)
    # The CUDA 13 Mooncake build loads libcudart.so.13, which the trainer's torch wheels install.
    cuda_runtime = sorted(Path(python).parents[1].glob("lib/python*/site-packages/nvidia/cu13/lib"))
    if cuda_runtime:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(cuda_runtime[0]), env.get("LD_LIBRARY_PATH"))))
    command = [
        str(Path(python).with_name("mooncake_master")),
        f"--rpc_port={_MOONCAKE_RPC_PORT}",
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


def mooncake_teacher_inference(
    base: RemoteInferenceConfig, recipe: DraftRecipe, *, master: str, served_name: str
) -> RemoteInferenceConfig:
    """Add Mooncake hidden-state extraction to a teacher's serving configuration.

    ``served_name`` must equal the trainer's verifier path, which Speculators checks against the endpoint.
    """
    if not isinstance(base.engine, VllmEngineConfig):
        raise ValueError("Mooncake extraction requires a vLLM teacher")
    speculative, transfer = mooncake_extraction_config(recipe, master)
    engine = replace(
        base.engine,
        extra_requirements=(*base.engine.extra_requirements, HS_CONNECTORS_REQUIREMENT, MOONCAKE_REQUIREMENT),
        extra_args=(
            *base.engine.extra_args,
            f"--speculative-config={json.dumps(speculative)}",
            f"--kv-transfer-config={json.dumps(transfer)}",
        ),
    )
    return replace(base, model=replace(base.model, api_model=served_name), engine=engine)


def _metric_totals(text: str) -> dict[str, float]:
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
def _utilization_log(metrics_url: str) -> Iterator[None]:
    """Log trainer GPU use and the teacher's prompt throughput and queue every interval while training runs."""

    stop = threading.Event()

    def run() -> None:
        previous = None
        while not stop.wait(_UTILIZATION_LOG_INTERVAL.to_seconds()):
            try:
                totals = _metric_totals(requests.get(metrics_url, timeout=10).text)
                now = time.monotonic()
                rate = (totals[_VLLM_PROMPT_TOKENS] - previous[1]) / (now - previous[0]) if previous is not None else 0.0
                previous = (now, totals[_VLLM_PROMPT_TOKENS])
                logger.info(
                    "Utilization: trainer GPUs %s; teacher %.0f prompt tokens/s, %d running, %d waiting",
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


@contextmanager
def _mooncake_teacher_url(python: str, teacher: RemoteInferenceConfig) -> Iterator[str]:
    with _mooncake_master(python), remote_inference(teacher) as session:
        session.wait_until_ready()
        if session.metrics_url is None:
            raise ValueError("The live teacher must expose vLLM metrics")
        with _utilization_log(session.metrics_url):
            yield session.model.endpoint.base_url


def train_live_draft(
    *,
    teacher: str,
    teacher_identity: str,
    recipe: DraftRecipe,
    scratch: Path,
    split: PreparedSplits,
    teacher_inference: RemoteInferenceConfig,
    checkpoint_store: StoragePath,
) -> TrainedDraft:
    """Train against a teacher served as its own Iris job and identify the model files to publish.

    ``scratch/data`` holds the staged prepared dataset, and ``checkpoint_store`` mirrors step checkpoints so a
    preempted attempt resumes. This task runs the Mooncake master and the trainer;
    the teacher writes each requested sequence's hidden states to the store, and the trainer deletes them once
    read, so no activations reach object storage.
    """

    require_supported_vllm_release()
    _require_training_rows(split, recipe.trainer_ranks)
    host = _task_address()
    store = MooncakeStore(master=f"{host}:{_MOONCAKE_RPC_PORT}", local_host=host, sample_bytes=sequence_bytes(recipe))
    teacher_path = scratch / "teacher"
    _stage_frozen_weights(StoragePath(teacher), teacher_path)
    served = mooncake_teacher_inference(teacher_inference, recipe, master=store.master, served_name=str(teacher_path))
    return _fit(
        teacher_path=teacher_path,
        teacher_identity=teacher_identity,
        recipe=recipe,
        scratch=scratch,
        hidden_states=store,
        split=split,
        devices=",".join(_worker_gpu_devices().split(",")[: recipe.trainer_ranks]),
        teacher_endpoint=lambda python: _mooncake_teacher_url(python, served),
        checkpoint_store=checkpoint_store,
    )
