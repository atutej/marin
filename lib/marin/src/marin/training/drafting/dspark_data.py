# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare assistant-masked conversations and inspect a frozen Grug teacher."""

import asyncio
import hashlib
import json
import math
import shutil
import struct
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import partial
from itertools import batched, islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import datasets
import draccus
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets.arrow_writer import ArrowWriter
from levanter.compat.hf_checkpoints import SAFE_TENSORS_INDEX_NAME, SAFE_TENSORS_MODEL
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, _component_cache_path
from levanter.data.text.formats import (
    ChatLmDatasetFormat,
    ChatProcessor,
    LmDatasetFormatBase,
    SerializedChatLmDatasetFormat,
    TextLmDatasetFormat,
)
from levanter.models.snowball import GRUG_MOE_ARCHITECTURE, GRUG_MOE_MODEL_TYPE
from levanter.store.cache import CacheLedger
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.store.tree_store import TreeStore
from levanter.tokenizers import MarinTokenizer, load_tokenizer
from openai_harmony import Message
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from safetensors import safe_open
from transformers.utils import CONFIG_NAME

GRUG_MASK_TOKEN = "<|finetune_right_pad_id|>"
PREPARED_DIR = "prepared"
ARROW_DATASET_DIR = "dataset"
DRAFT_CONFIG_FILE = "draft_config.json"
DRAFT_LAYER_TYPE = "qwen3"
TOKEN_FREQUENCIES_FILE = "token_frequencies.json"
SPLITS_FILE = "splits.json"
STORE_EXEMPLAR = {"input_ids": np.zeros(0, dtype=np.int32)}
CHAT_STORE_EXEMPLAR = {**STORE_EXEMPLAR, "assistant_masks": np.zeros(0, dtype=np.int32)}
# Opening tokens that key the holdout hash of a row supervised from its first token.
HOLDOUT_KEY_TOKENS = 256
# Rows requested from a store at once; TensorStore issues their reads concurrently.
STORE_READ_ROWS = 128
STORE_PREFETCH_BATCHES = 2
# Store shards prepared at once, each in its own process with its own TensorStore read cache.
STORE_WORKERS = 16
STORE_WORKER_CACHE_BYTES = 256 * 1024**2
ROW_DIGEST_BYTES = 16
HOLDOUT_OVERSAMPLE = 2
PROMPT_HASH_BYTES = 8
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
_MAX_SAFETENSORS_HEADER = 100_000_000
EMBEDDING = "model.embed_tokens.weight"
LM_HEAD = "lm_head.weight"
FINAL_NORM = "model.norm.weight"
GATE_DOWN = "model.final_gated_norm.down_proj.weight"
GATE_UP = "model.final_gated_norm.up_proj.weight"


@dataclass(frozen=True)
class GrugShape:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    sconv: bool = False

    @classmethod
    def from_hf_config(cls, config: dict) -> "GrugShape":
        """Read the dimensions needed by the draft from HF metadata."""
        return cls(
            hidden_size=config["hidden_size"],
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=config["num_attention_heads"],
            num_key_value_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            vocab_size=config["vocab_size"],
            sconv=config.get("sconv", False),
        )


@dataclass(frozen=True)
class DraftDataConfig:
    """Teacher and sequence settings that determine the prepared Arrow data."""

    shape: GrugShape
    mask_token_id: int
    max_sequence_length: int

    def __post_init__(self) -> None:
        if not 0 <= self.mask_token_id < self.shape.vocab_size:
            raise ValueError("The mask token must have an embedding in the teacher")


@dataclass(frozen=True)
class PreparedSplits:
    """Prepared Arrow split sizes and the ratio passed to Speculators."""

    train: int
    validation: int
    train_ratio: float

    @classmethod
    def from_counts(cls, train: int, validation: int) -> "PreparedSplits":
        # Speculators floors dataset size times the ratio. Use the midpoint
        # between split boundaries so rounding cannot move a row into validation.
        return cls(train, validation, (train + 0.5) / (train + validation))


def supervised_token_ids(input_ids: list[int], loss_mask: list[bool]) -> Iterator[int]:
    return (token for token, supervised in zip(input_ids, loss_mask, strict=True) if supervised)


def _weight_map(index: Path | StoragePath) -> dict[str, str]:
    return json.loads(index.read_text())["weight_map"]


def tensor_files(root: Path) -> dict[str, str]:
    """Map tensor names to relative safetensors filenames."""

    index = root / SAFE_TENSORS_INDEX_NAME
    if index.is_file():
        return _weight_map(index)
    with safe_open(root / SAFE_TENSORS_MODEL, framework="np") as weights:
        return dict.fromkeys(weights.keys(), SAFE_TENSORS_MODEL)


def _tensor_header(path: StoragePath) -> dict:
    fs, location = url_to_fs(str(path))
    length = cast(bytes, fs.cat_file(location, start=0, end=8))
    (size,) = struct.unpack("<Q", length)
    if not 0 < size <= _MAX_SAFETENSORS_HEADER:
        raise ValueError(f"Invalid safetensors header size in {path}: {size}")
    return json.loads(fs.cat_file(location, start=8, end=8 + size))


def _check_teacher_tensors(root: StoragePath, shape: GrugShape) -> None:
    index = root / SAFE_TENSORS_INDEX_NAME
    if index.isfile():
        weights = _weight_map(index)
        headers = {}
    else:
        name = SAFE_TENSORS_MODEL
        headers = {name: _tensor_header(root / name)}
        weights = dict.fromkeys(headers[name].keys() - {"__metadata__"}, name)
    for shard in set(weights.values()):
        if Path(shard).name != shard or not (root / shard).isfile():
            raise ValueError(f"Missing or invalid HF weight shard {shard!r} below {root}")
    for layer in range(shape.num_hidden_layers):
        if f"model.layers.{layer}.input_layernorm.weight" not in weights:
            raise ValueError(f"Teacher export is missing layer {layer}")

    def tensor_shape(tensor: str) -> tuple[int, ...]:
        shard = weights[tensor]
        if shard not in headers:
            headers[shard] = _tensor_header(root / shard)
        return tuple(headers[shard][tensor]["shape"])

    gate_down = tensor_shape(GATE_DOWN)
    if len(gate_down) != 2 or gate_down[1] != shape.hidden_size:
        raise ValueError(f"Unexpected teacher final gate shape {gate_down}")
    for name, expected in {
        EMBEDDING: (shape.vocab_size, shape.hidden_size),
        LM_HEAD: (shape.vocab_size, shape.hidden_size),
        FINAL_NORM: (shape.hidden_size,),
        GATE_UP: (shape.hidden_size, gate_down[0]),
    }.items():
        if tensor_shape(name) != expected:
            raise ValueError(f"Unexpected shape for teacher tensor {name}, expected {expected}")


def _check_teacher_config(target: dict, config: DraftDataConfig) -> None:
    if (
        target["model_type"] != GRUG_MOE_MODEL_TYPE
        or target["architectures"] != [GRUG_MOE_ARCHITECTURE]
        or target.get("quantization_config")
    ):
        raise ValueError("Expected an unquantized GrugMoE HF SFT export")
    shape = GrugShape.from_hf_config(target)
    if shape != config.shape:
        raise ValueError(f"Teacher shape {shape} disagrees with the selected target {config.shape}")
    if config.max_sequence_length >= target["max_position_embeddings"]:
        raise ValueError("Teacher needs context for the full prefill row and one output token")


def draft_decoder_config(
    target: dict, config: DraftDataConfig, *, layers: int, intermediate_size: int
) -> dict[str, str | int | float | bool | None]:
    """Build the decoder configuration for a particular draft trained on the prepared data."""
    _check_teacher_config(target, config)
    shape = config.shape
    return {
        "model_type": DRAFT_LAYER_TYPE,
        "hidden_size": shape.hidden_size,
        "num_attention_heads": shape.num_attention_heads,
        "num_key_value_heads": shape.num_key_value_heads,
        "head_dim": shape.head_dim,
        "vocab_size": shape.vocab_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": layers,
        "max_position_embeddings": target["max_position_embeddings"],
        "rms_norm_eps": target["rms_norm_eps"],
        "initializer_range": target["initializer_range"],
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
        "sliding_window": None,
    }


def _teacher_inputs(
    root: StoragePath, config: DraftDataConfig, tokenizer_source: str | None = None
) -> tuple[dict, MarinTokenizer]:
    target = json.loads((root / CONFIG_NAME).read_text())
    _check_teacher_config(target, config)
    _check_teacher_tensors(root, config.shape)
    tokenizer = load_tokenizer(tokenizer_source or str(root))
    if not tokenizer.chat_template or tokenizer.vocab_size > config.shape.vocab_size:
        raise ValueError("Teacher export needs its matching tokenizer and chat template")
    if tokenizer.encode(GRUG_MASK_TOKEN) != [config.mask_token_id]:
        raise ValueError("Teacher tokenizer disagrees with the DSpark mask token")
    return target, tokenizer


def inspect_teacher(
    root: StoragePath,
    config: DraftDataConfig,
    *,
    layers: int,
    intermediate_size: int,
    tokenizer_source: str | None = None,
) -> dict[str, str | int | float | bool | None]:
    """Validate pinned metadata and weight headers and return the draft decoder configuration."""

    target, tokenizer = _teacher_inputs(root, config, tokenizer_source)
    ChatProcessor(tokenizer)  # Require a template that marks supervised spans.
    return draft_decoder_config(target, config, layers=layers, intermediate_size=intermediate_size)


def _chat_rows(files: list[StoragePath]) -> Iterator[dict]:
    for path in files:
        with path.open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            columns = ["messages"]
            message_type = parquet.schema_arrow.field("messages").type
            harmony = (
                pa.types.is_list(message_type)
                and pa.types.is_struct(message_type.value_type)
                and message_type.value_type.get_field_index("recipient") >= 0
            )
            if harmony:
                from marin.datakit.chat_render import to_template_messages  # noqa: PLC0415 - Datakit extra
            if "chat_template_kwargs" in parquet.schema_arrow.names:
                columns.append("chat_template_kwargs")
            for batch in parquet.iter_batches(batch_size=64, columns=columns):
                for row in batch.to_pylist():
                    kwargs = row.get("chat_template_kwargs") or {}
                    if isinstance(kwargs, str):
                        kwargs = json.loads(kwargs)
                    if "chat_template" in kwargs:
                        raise ValueError(f"Per-row template override in {path}")
                    if harmony:
                        row["messages"] = list(to_template_messages([Message.from_dict(m) for m in row["messages"]]))
                    row["chat_template_kwargs"] = kwargs
                    yield row


ROW_FEATURES = datasets.Features(
    {
        "input_ids": datasets.Sequence(datasets.Value("int32")),
        "loss_mask": datasets.Sequence(datasets.Value("bool")),
        "seq_len": datasets.Value("int32"),
    }
)


def _clipped_row(
    input_ids: np.ndarray, mask: np.ndarray, config: DraftDataConfig
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip one rendered conversation and its mask, or return None when nothing after the first token is supervised."""
    ids = input_ids[: config.max_sequence_length]
    mask = mask[: config.max_sequence_length].astype(bool)
    if not mask[1:].any():
        return None
    if ids.min() < 0 or ids.max() >= config.shape.vocab_size:
        raise ValueError("Rendered token ID is outside the teacher vocabulary")
    return ids, mask


def _training_row(input_ids: np.ndarray, mask: np.ndarray, config: DraftDataConfig) -> tuple[bytes, dict] | None:
    """Clip one rendered conversation and return its serialized token sequence and training row."""
    clipped = _clipped_row(input_ids, mask, config)
    if clipped is None:
        return None
    ids, mask = clipped
    key = ids.astype("<i4", copy=False).tobytes()
    return key, {"input_ids": ids.tolist(), "loss_mask": mask.tolist(), "seq_len": len(ids)}


def _tokenized_rows(
    files: list[StoragePath], processor: ChatProcessor, config: DraftDataConfig
) -> Iterator[tuple[bytes, dict]]:
    """Yield a serialized token sequence and its training row."""

    for batch in batched(_chat_rows(files), 64):
        for row in processor(batch):
            if training_row := _training_row(row["input_ids"], row["assistant_masks"], config):
                yield training_row


def assistant_header(tokenizer: MarinTokenizer) -> tuple[int, ...]:
    """Return the tokens the chat template emits to open an assistant reply.

    The header is whatever ``add_generation_prompt`` appends after a user message. Its first token must
    also open the user message, so one token id marks the start of every message.
    """
    probe = [{"role": "user", "content": "probe"}]
    plain = cast(list[int], tokenizer.apply_chat_template(probe, tokenize=True))
    prompted = cast(list[int], tokenizer.apply_chat_template(probe, tokenize=True, add_generation_prompt=True))
    if len(prompted) <= len(plain) or prompted[: len(plain)] != plain:
        raise ValueError("The chat template's generation prompt must extend the rendered user message")
    header = tuple(prompted[len(plain) :])
    if header[0] not in plain:
        raise ValueError("The assistant header must begin with the token that opens every message")
    return header


def _header_positions(input_ids: np.ndarray, header: tuple[int, ...]) -> np.ndarray:
    """Return the start positions of every occurrence of ``header``."""
    count, width = len(input_ids), len(header)
    if count < width:
        return np.empty(0, dtype=np.intp)
    windows = np.ones(count - width + 1, dtype=bool)
    for offset, token in enumerate(header):
        windows &= input_ids[offset : count - width + 1 + offset] == token
    return np.flatnonzero(windows)


def assistant_mask(input_ids: np.ndarray, header: tuple[int, ...]) -> np.ndarray:
    """Mark the assistant reply tokens of one rendered conversation.

    A reply starts after each occurrence of ``header`` and runs to the next message-start token
    (``header[0]``) or the end of the sequence. Headers, system, user and tool messages stay unmarked.
    The closing token of a reply is marked because it precedes the next message start.
    """
    count, width = len(input_ids), len(header)
    mask = np.zeros(count, dtype=bool)
    starts = np.flatnonzero(input_ids == header[0])
    for position in _header_positions(input_ids, header):
        following = np.searchsorted(starts, position, side="right")
        end = starts[following] if following < len(starts) else count
        mask[position + width : end] = True
    return mask


@dataclass(frozen=True)
class TokenizedStores:
    """Tokenized Levanter stores of one SFT mix, read as a single dataset.

    ``manifest`` is a Levanter ``LmDataConfig`` JSON file. Every component with a positive weight in its
    ``train_weights`` is read from its train cache. ``train_tokens`` is the number of stored tokens to read,
    before clipping, split over the components by weight; a component asked for more tokens than it holds is
    read whole. Each component's ``format`` decides which tokens of its rows are supervised, as it does in
    Levanter training. ``validation_rows`` rows whose untrained prefix hashes into the holdout form the
    validation split; no training row shares that prefix with them.

    ``manifest_sha256``, when set, is the SHA-256 of the manifest file: it enters the prepared dataset's
    identity, and reading a manifest whose contents differ fails. Unset, it is left out of the identity.
    """

    manifest: str
    train_tokens: int
    validation_rows: int
    manifest_sha256: str | None = field(default=None, metadata={"fingerprint_omit_value": None})
    # Rows the prompt-hash holdout reserves per validation row requested. Rows sharing a prompt fall in or out
    # together, so a small sample can need more than the default.
    holdout_oversample: float = field(default=HOLDOUT_OVERSAMPLE, metadata={"fingerprint_omit_value": HOLDOUT_OVERSAMPLE})

    def __post_init__(self) -> None:
        if self.train_tokens <= 0 or self.validation_rows <= 0 or self.holdout_oversample < 1:
            raise ValueError("The token budget and validation row count must be positive, and the oversample at least 1")


@dataclass(frozen=True)
class StoreShard:
    """One cache shard, the evenly spaced share of its rows to read, and its component's format."""

    path: str
    rows: int
    keep_fraction: float
    format: LmDatasetFormatBase


@dataclass(frozen=True)
class StorePlan:
    """The shards to read, each component's sampled share, and the prefix-hash share held out."""

    tokenizer: str
    shards: tuple[StoreShard, ...]
    keep_fractions: dict[str, float]
    holdout_fraction: float
    validation_rows: int


class Split(StrEnum):
    TRAIN = TRAIN_SPLIT
    VALIDATION = VALIDATION_SPLIT


def _store_mix(stores: TokenizedStores) -> LmDataConfig:
    contents = StoragePath(stores.manifest).read_bytes()
    if stores.manifest_sha256 is not None and hashlib.sha256(contents).hexdigest() != stores.manifest_sha256:
        raise ValueError(f"The store manifest {stores.manifest} no longer matches its pinned SHA-256")
    return draccus.decode(LmDataConfig, json.loads(contents))


def _weighted_caches(mix: LmDataConfig) -> dict[str, tuple[float, str, LmDatasetFormatBase]]:
    """Return each positively weighted component's weight, train cache path and format, by name."""
    if not isinstance(mix.train_weights, dict):
        raise ValueError("The store manifest needs one set of train_weights, not a schedule")
    caches = {}
    for name in sorted(mix.train_weights):
        weight = mix.train_weights[name]
        if weight <= 0:
            continue
        component = mix.components[name]
        if not isinstance(component, DatasetComponent):
            raise ValueError(f"Component {name} must be a cached dataset component")
        path = _component_cache_path(name, component, mix.cache_dir, TRAIN_SPLIT)
        assert path is not None
        caches[name] = (weight, path, component.format)
    if not caches:
        raise ValueError("The store manifest gives no component a positive weight")
    return caches


def store_cache_paths(stores: TokenizedStores) -> list[str]:
    """Return the train cache path of every component the manifest reads."""
    return [path for _, path, _ in _weighted_caches(_store_mix(stores)).values()]


def plan_store_split(stores: TokenizedStores) -> StorePlan:
    """Read the store manifest and ledgers and size each component's sample and the holdout."""
    mix = _store_mix(stores)
    if mix.tokenizer is None:
        raise ValueError("The store manifest must name the tokenizer that built its caches")
    caches = _weighted_caches(mix)
    total_weight = sum(weight for weight, _, _ in caches.values())
    shards: list[StoreShard] = []
    keep_fractions = {}
    sampled_rows = 0.0
    for name, (weight, path, fmt) in caches.items():
        ledger = CacheLedger.load(path)
        tokens = ledger.field_counts["input_ids"]
        # Factored so a weight equal to the component's token count gives exactly the shared by-size fraction.
        keep = min(1.0, (stores.train_tokens / total_weight) * (weight / tokens))
        keep_fractions[name] = keep
        for shard in sorted(ledger.shard_rows):
            shards.append(StoreShard(str(StoragePath(path) / shard), ledger.shard_rows[shard], keep, fmt))
            sampled_rows += keep * ledger.shard_rows[shard]
    holdout = min(1.0, stores.holdout_oversample * stores.validation_rows / sampled_rows)
    return StorePlan(mix.tokenizer, tuple(shards), keep_fractions, holdout, stores.validation_rows)


def _sampled(index: int, fraction: float) -> bool:
    """Select ``fraction`` of the rows, evenly spaced and without randomness."""
    return math.floor((index + 1) * fraction) > math.floor(index * fraction)


def _prompt_fraction(prompt: np.ndarray) -> float:
    digest = hashlib.blake2b(prompt.astype("<i4", copy=False).tobytes(), digest_size=PROMPT_HASH_BYTES).digest()
    return int.from_bytes(digest, "little") / 2 ** (8 * PROMPT_HASH_BYTES)


def _holdout_key(input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The tokens before the first supervised one, or the row's opening tokens when it is supervised from the start."""
    first = int(np.argmax(mask))
    return input_ids[:first] if first else input_ids[:HOLDOUT_KEY_TOKENS]


def _store_exemplar(fmt: LmDatasetFormatBase) -> dict[str, np.ndarray]:
    if isinstance(fmt, ChatLmDatasetFormat) and fmt.mask_user_turns:
        return CHAT_STORE_EXEMPLAR
    return STORE_EXEMPLAR


def _store_row_mask(row: dict, fmt: LmDatasetFormatBase, eos_token_id: int) -> np.ndarray:
    """Mark the tokens of one cached row that Levanter would train on under the component's format.

    A serialized chat supervises its assistant replies. Tokenization appends an EOS after the last turn;
    generation stops at the turn's closing token and never reaches it, so it stays unsupervised.
    """
    ids = np.asarray(row["input_ids"], dtype=np.int32)
    if isinstance(fmt, SerializedChatLmDatasetFormat):
        mask = assistant_mask(ids, fmt.assistant_prefix)
        if len(ids) and ids[-1] == eos_token_id:
            mask[-1] = False
        return mask
    if isinstance(fmt, ChatLmDatasetFormat):
        if fmt.mask_user_turns:
            return np.asarray(row["assistant_masks"], dtype=bool)
        return np.ones(len(ids), dtype=bool)
    if isinstance(fmt, TextLmDatasetFormat):
        return np.ones(len(ids), dtype=bool)
    raise ValueError(f"Store rows of format {type(fmt).__name__} are not supported")


@dataclass(frozen=True)
class _PreparedShard:
    """One store shard's training rows and held-out rows, each an Arrow file in row order."""

    train: str
    holdout: str
    train_rows: int
    holdout_rows: int
    train_digests: bytes
    frequencies: str


def _row_digest(ids: np.ndarray) -> bytes:
    return hashlib.blake2b(ids.astype("<i4", copy=False).tobytes(), digest_size=ROW_DIGEST_BYTES).digest()


def _row_table(rows: list[tuple[np.ndarray, np.ndarray]]) -> pa.Table:
    lengths = np.fromiter((len(ids) for ids, _ in rows), dtype=np.int32, count=len(rows))
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths))).astype(np.int32))
    ids = np.concatenate([ids for ids, _ in rows]).astype(np.int32, copy=False)
    mask = np.concatenate([mask for _, mask in rows])
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(offsets, pa.array(ids)),
            "loss_mask": pa.ListArray.from_arrays(offsets, pa.array(mask)),
            "seq_len": pa.array(lengths),
        }
    )


async def _prepare_shard_async(
    shard: StoreShard,
    plan: StorePlan,
    eos_token_id: int,
    config: DraftDataConfig,
    directory: Path,
    read_rows: int,
) -> _PreparedShard:
    store = await TreeStore.open_async(_store_exemplar(shard.format), shard.path, mode="r", cache_metadata=True)
    sampled = [index for index in range(shard.rows) if _sampled(index, shard.keep_fraction)]
    batches = batched(sampled, read_rows)
    pending = deque(asyncio.ensure_future(store.get_batch(batch)) for batch in islice(batches, STORE_PREFETCH_BATCHES))
    name = hashlib.sha256(shard.path.encode()).hexdigest()[:16]
    paths = {split: directory / f"{name}-{split}.arrow" for split in Split}
    writers = {split: ArrowWriter(features=ROW_FEATURES, path=str(paths[split])) for split in Split}
    counts = dict.fromkeys(Split, 0)
    frequencies = np.zeros(config.shape.vocab_size, dtype=np.int64)
    digests = bytearray()
    while pending:
        stored = await pending.popleft()
        if (batch := next(batches, None)) is not None:
            pending.append(asyncio.ensure_future(store.get_batch(batch)))
        kept: dict[Split, list[tuple[np.ndarray, np.ndarray]]] = {split: [] for split in Split}
        for row in stored:
            ids = np.asarray(row["input_ids"], dtype=np.int32)
            if (clipped := _clipped_row(ids, _store_row_mask(row, shard.format, eos_token_id), config)) is None:
                continue
            held_out = _prompt_fraction(_holdout_key(*clipped)) < plan.holdout_fraction
            kept[Split.VALIDATION if held_out else Split.TRAIN].append(clipped)
        if train := kept[Split.TRAIN]:
            frequencies += np.bincount(
                np.concatenate([ids[mask] for ids, mask in train]), minlength=config.shape.vocab_size
            )
            digests += b"".join(_row_digest(ids) for ids, _ in train)
        for split, rows in kept.items():
            if rows:
                writers[split].write_table(_row_table(rows))
                counts[split] += len(rows)
    for writer in writers.values():
        writer.finalize()
    frequency_path = directory / f"{name}-frequencies.npy"
    np.save(frequency_path, frequencies)
    return _PreparedShard(
        train=str(paths[Split.TRAIN]),
        holdout=str(paths[Split.VALIDATION]),
        train_rows=counts[Split.TRAIN],
        holdout_rows=counts[Split.VALIDATION],
        train_digests=bytes(digests),
        frequencies=str(frequency_path),
    )


def _prepare_shard(
    shard: StoreShard,
    *,
    plan: StorePlan,
    eos_token_id: int,
    config: DraftDataConfig,
    directory: str,
    read_rows: int,
) -> _PreparedShard:
    return asyncio.run(_prepare_shard_async(shard, plan, eos_token_id, config, Path(directory), read_rows))


def _prepare_shards(
    plan: StorePlan, eos_token_id: int, config: DraftDataConfig, directory: Path
) -> list[_PreparedShard]:
    prepare = partial(
        _prepare_shard,
        plan=plan,
        eos_token_id=eos_token_id,
        config=config,
        directory=str(directory),
        read_rows=STORE_READ_ROWS,
    )
    # Spawned workers start without the parent's TensorStore and object-storage clients.
    with ProcessPoolExecutor(
        max_workers=STORE_WORKERS,
        mp_context=get_context("spawn"),
        initializer=set_jagged_array_read_cache_bytes,
        initargs=(STORE_WORKER_CACHE_BYTES,),
    ) as pool:
        return list(pool.map(prepare, plan.shards))


def _store_splits(shards: list[_PreparedShard], validation_rows: int) -> tuple[datasets.Dataset, datasets.Dataset]:
    """Join the shards' rows in shard order into the training split and the first ``validation_rows`` held out."""
    held_out = sum(shard.holdout_rows for shard in shards)
    if held_out < validation_rows:
        raise ValueError(f"Found {held_out} validation conversations, expected {validation_rows}")
    if not any(shard.train_rows for shard in shards):
        raise ValueError("Each split needs at least one usable row")
    validation = datasets.concatenate_datasets(
        [datasets.Dataset.from_file(shard.holdout) for shard in shards if shard.holdout_rows]
    ).select(range(validation_rows))
    validation_digests = {_row_digest(np.asarray(ids)) for ids in validation["input_ids"]}
    for shard in shards:
        for offset in range(0, len(shard.train_digests), ROW_DIGEST_BYTES):
            if shard.train_digests[offset : offset + ROW_DIGEST_BYTES] in validation_digests:
                raise ValueError("A rendered training sequence also appears in validation")
    train = datasets.concatenate_datasets(
        [datasets.Dataset.from_file(shard.train) for shard in shards if shard.train_rows]
    )
    assert isinstance(train, datasets.Dataset) and isinstance(validation, datasets.Dataset)
    return train, validation


def _token_frequencies(shards: list[_PreparedShard], vocab_size: int) -> dict[int, int]:
    frequencies = np.zeros(vocab_size, dtype=np.int64)
    for shard in shards:
        frequencies += np.load(shard.frequencies)
    return {int(token): int(frequencies[token]) for token in np.flatnonzero(frequencies)}


def _write_store_dataset(prepared: Path, plan: StorePlan, eos_token_id: int, config: DraftDataConfig) -> PreparedSplits:
    """Write the Arrow dataset of tokenized Levanter store shards, one stored row per row.

    Each row is supervised as its component's format directs. A row belongs to the holdout when the hash of
    its untrained prefix, the tokens before its first supervised one (its opening tokens when it is supervised
    from the start), falls under ``plan.holdout_fraction``. Validation takes the first ``plan.validation_rows``
    of them in shard order and training takes none, so the two splits never share that prefix.

    Rows keep their shard and row order, so the output does not depend on how many shards are prepared at once.
    """
    directory = prepared.parent / "shards"
    directory.mkdir()
    shards = _prepare_shards(plan, eos_token_id, config, directory)
    train, validation = _store_splits(shards, plan.validation_rows)
    # Speculators compares the reloaded input IDs directly with teacher tensors.
    dataset = datasets.concatenate_datasets([train, validation]).with_format("torch")
    dataset.save_to_disk(str(prepared / ARROW_DATASET_DIR), num_proc=min(STORE_WORKERS, len(dataset)))
    frequencies = _token_frequencies(shards, config.shape.vocab_size)
    (prepared / TOKEN_FREQUENCIES_FILE).write_text(json.dumps(frequencies, sort_keys=True) + "\n")
    shutil.rmtree(directory)
    return PreparedSplits.from_counts(len(train), len(validation))


def inspect_mix(root: StoragePath) -> tuple[list[StoragePath], list[StoragePath]]:
    """Find the train and validation Parquet shards of a completed mix."""
    train, validation = (
        sorted((root / split / "**" / "*.parquet").glob(), key=str) for split in (TRAIN_SPLIT, VALIDATION_SPLIT)
    )
    if not train or not validation:
        raise ValueError(f"The mix at {root} needs Parquet shards under train/ and validation/")
    return train, validation


RowSource = Callable[[], Iterator[tuple[bytes, dict]]]


def _write_masked_dataset(prepared: Path, train_rows: RowSource, validation_rows: RowSource) -> PreparedSplits:
    frequencies: Counter[int] = Counter()
    validation_keys: set[bytes] = set()

    def generate_validation() -> Iterator[dict]:
        for key, row in validation_rows():
            validation_keys.add(key)
            yield row

    def generate_train() -> Iterator[dict]:
        for key, row in train_rows():
            if key in validation_keys:
                raise ValueError("A rendered training sequence also appears in validation")
            frequencies.update(supervised_token_ids(row["input_ids"], row["loss_mask"]))
            yield row

    val = datasets.Dataset.from_generator(generate_validation, features=ROW_FEATURES, cache_dir=str(prepared.parent))
    train = datasets.Dataset.from_generator(generate_train, features=ROW_FEATURES, cache_dir=str(prepared.parent))
    if not len(train) or not len(val):
        raise ValueError("Each split needs at least one usable row")
    # Speculators compares the reloaded input IDs directly with teacher tensors.
    dataset = datasets.concatenate_datasets([train, val]).with_format("torch")
    dataset.save_to_disk(str(prepared / ARROW_DATASET_DIR))

    (prepared / TOKEN_FREQUENCIES_FILE).write_text(json.dumps(frequencies, sort_keys=True) + "\n")
    return PreparedSplits.from_counts(len(train), len(val))


def _publish_prepared(output: str, write: Callable[[Path], PreparedSplits]) -> None:
    """Build the Arrow dataset in a scratch directory and upload it with its split sizes."""
    destination = StoragePath(output) / PREPARED_DIR
    with TemporaryDirectory(prefix="dspark-prepare-") as directory:
        prepared = Path(directory) / PREPARED_DIR
        prepared.mkdir()
        splits = write(prepared)
        for file in sorted(prepared.rglob("*")):
            if file.is_file():
                target = destination / file.relative_to(prepared).as_posix()
                target.parent.mkdirs()
                target.upload_from(str(file))
        (destination / SPLITS_FILE).write_text(json.dumps(asdict(splits), indent=2) + "\n")


def prepare_data(
    *,
    output: str,
    teacher: str,
    teacher_subdirectory: str,
    mix: str,
    config: DraftDataConfig,
    tokenizer_source: str | None = None,
) -> None:
    """Write the Speculators Arrow dataset with a trailing, disjoint holdout."""

    _, tokenizer = _teacher_inputs(StoragePath(teacher) / teacher_subdirectory, config, tokenizer_source)
    train_files, val_files = inspect_mix(StoragePath(mix))
    processor = ChatProcessor(tokenizer)
    _publish_prepared(
        output,
        lambda prepared: _write_masked_dataset(
            prepared,
            lambda: _tokenized_rows(train_files, processor, config),
            lambda: _tokenized_rows(val_files, processor, config),
        ),
    )


def prepare_store_data(
    *,
    output: str,
    teacher: str,
    teacher_subdirectory: str,
    stores: TokenizedStores,
    config: DraftDataConfig,
    tokenizer_source: str | None = None,
) -> None:
    """Write the Speculators Arrow dataset from tokenized Levanter stores with a prefix-disjoint holdout."""

    _, tokenizer = _teacher_inputs(StoragePath(teacher) / teacher_subdirectory, config, tokenizer_source)
    plan = plan_store_split(stores)
    header = assistant_header(tokenizer)
    stored = load_tokenizer(plan.tokenizer)
    if (stored.vocab_size, stored.eos_token_id, assistant_header(stored)) != (
        tokenizer.vocab_size,
        tokenizer.eos_token_id,
        header,
    ):
        raise ValueError("The teacher tokenizer differs from the tokenizer that built the stores")
    for shard in plan.shards:
        fmt = shard.format
        if isinstance(fmt, SerializedChatLmDatasetFormat) and (fmt.message_start_id, fmt.assistant_prefix) != (
            header[0],
            header,
        ):
            raise ValueError(f"{shard.path} marks assistant replies with tokens other than the teacher's header")
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("The tokenizer needs an EOS token")

    _publish_prepared(output, lambda prepared: _write_store_dataset(prepared, plan, eos_token_id, config))
