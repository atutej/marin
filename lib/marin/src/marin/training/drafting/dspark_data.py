# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare assistant-masked conversations and inspect a frozen Grug teacher."""

import hashlib
import json
import math
import struct
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from levanter.compat.hf_checkpoints import SAFE_TENSORS_INDEX_NAME, SAFE_TENSORS_MODEL
from levanter.data.text.formats import ChatProcessor
from levanter.models.snowball import GRUG_MOE_ARCHITECTURE, GRUG_MOE_MODEL_TYPE
from levanter.store.cache import CacheLedger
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
STORE_READ_ROWS = 64
# Store shards read at once; each read mostly waits on object storage.
STORE_READERS = 16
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


def _training_row(input_ids: np.ndarray, mask: np.ndarray, config: DraftDataConfig) -> tuple[bytes, dict] | None:
    """Clip one rendered conversation and return its serialized token sequence and training row."""
    ids = input_ids[: config.max_sequence_length]
    mask = mask[: config.max_sequence_length].astype(bool)
    if not mask[1:].any():
        return None
    if ids.min() < 0 or ids.max() >= config.shape.vocab_size:
        raise ValueError("Rendered token ID is outside the teacher vocabulary")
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

    ``manifest`` is a JSON file with a ``stores`` object mapping each store name to its ``cache_path`` and
    ``tokenizer``. ``train_tokens`` is the number of stored tokens to read, before clipping, spread over the
    stores in proportion to their size. ``validation_rows`` conversations whose prompts hash into the holdout
    form the validation split; no training conversation shares a prompt with them.
    """

    manifest: str
    train_tokens: int
    validation_rows: int

    def __post_init__(self) -> None:
        if self.train_tokens <= 0 or self.validation_rows <= 0:
            raise ValueError("The token budget and validation row count must be positive")


@dataclass(frozen=True)
class StoreShard:
    path: str
    rows: int


@dataclass(frozen=True)
class StorePlan:
    """The shards to read, the sampled share of their rows, and the prompt-hash share held out."""

    tokenizer: str
    shards: tuple[StoreShard, ...]
    keep_fraction: float
    holdout_fraction: float
    validation_rows: int


class Split(StrEnum):
    TRAIN = TRAIN_SPLIT
    VALIDATION = VALIDATION_SPLIT


def plan_store_split(stores: TokenizedStores) -> StorePlan:
    """Read the store manifest and ledgers and size the sample and the holdout."""
    records = json.loads(StoragePath(stores.manifest).read_text())["stores"]
    tokenizers = {record["tokenizer"] for record in records.values()}
    if len(tokenizers) != 1:
        raise ValueError(f"The stores must share one tokenizer, got {sorted(tokenizers)}")
    shards: list[StoreShard] = []
    total_tokens = 0
    for name in sorted(records):
        train = StoragePath(records[name]["cache_path"]) / TRAIN_SPLIT
        ledger = CacheLedger.load(str(train))
        for shard in sorted(ledger.shard_rows):
            shards.append(StoreShard(str(train / shard), ledger.shard_rows[shard]))
            total_tokens += ledger.field_counts_by_shard[shard]["input_ids"]
    keep = min(1.0, stores.train_tokens / total_tokens)
    sampled_rows = keep * sum(shard.rows for shard in shards)
    holdout = min(1.0, HOLDOUT_OVERSAMPLE * stores.validation_rows / sampled_rows)
    return StorePlan(tokenizers.pop(), tuple(shards), keep, holdout, stores.validation_rows)


def _sampled(index: int, fraction: float) -> bool:
    """Select ``fraction`` of the rows, evenly spaced and without randomness."""
    return math.floor((index + 1) * fraction) > math.floor(index * fraction)


def _prompt_fraction(prompt: np.ndarray) -> float:
    digest = hashlib.blake2b(prompt.astype("<i4", copy=False).tobytes(), digest_size=PROMPT_HASH_BYTES).digest()
    return int.from_bytes(digest, "little") / 2 ** (8 * PROMPT_HASH_BYTES)


def _shard_rows(
    shard: StoreShard,
    plan: StorePlan,
    header: tuple[int, ...],
    eos_token_id: int,
    config: DraftDataConfig,
    split: Split,
) -> list[tuple[bytes, dict]]:
    """Return one shard's training rows for ``split``, in row order."""
    rows = []
    store = TreeStore.open(STORE_EXEMPLAR, shard.path, mode="r", cache_metadata=True)
    for start in range(0, shard.rows, STORE_READ_ROWS):
        indices = [
            index
            for index in range(start, min(start + STORE_READ_ROWS, shard.rows))
            if _sampled(index, plan.keep_fraction)
        ]
        if not indices:
            continue
        for row in store.get_batch_sync(indices):
            ids = np.asarray(row["input_ids"], dtype=np.int32)
            headers = _header_positions(ids, header)
            if not len(headers):
                continue
            held_out = _prompt_fraction(ids[: headers[0]]) < plan.holdout_fraction
            if held_out != (split is Split.VALIDATION):
                continue
            mask = assistant_mask(ids, header)
            if ids[-1] == eos_token_id:
                mask[-1] = False
            if training_row := _training_row(ids, mask, config):
                rows.append(training_row)
    return rows


def _store_rows(
    plan: StorePlan, header: tuple[int, ...], eos_token_id: int, config: DraftDataConfig, split: Split
) -> Iterator[tuple[bytes, dict]]:
    """Yield the training rows of one split from tokenized Levanter store shards, one conversation per row.

    The stores keep only ``input_ids``, so the assistant mask is recovered from the token IDs. Tokenization
    appends an EOS after the last turn. Generation stops at the turn's closing token and never reaches it,
    so it stays in the input but is not supervised.

    A conversation belongs to the holdout when the hash of its prompt, the tokens before its first assistant
    header, falls under ``plan.holdout_fraction``. Validation takes the first ``plan.validation_rows`` of them
    and training takes none, so the two splits never share a prompt.

    ``STORE_READERS`` shards are read at once, since reads mostly wait on object storage. Rows are yielded in
    shard order, so the output does not depend on how many shards are read at once.
    """
    read = partial(_shard_rows, plan=plan, header=header, eos_token_id=eos_token_id, config=config, split=split)
    shards = iter(plan.shards)
    yielded = 0
    with ThreadPoolExecutor(max_workers=STORE_READERS, thread_name_prefix="store-reader") as pool:
        pending = deque(pool.submit(read, shard) for shard in islice(shards, STORE_READERS))
        while pending:
            rows = pending.popleft().result()
            if (shard := next(shards, None)) is not None:
                pending.append(pool.submit(read, shard))
            for row in rows:
                yield row
                yielded += 1
                if split is Split.VALIDATION and yielded == plan.validation_rows:
                    for future in pending:
                        future.cancel()
                    return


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

    features = datasets.Features(
        {
            "input_ids": datasets.Sequence(datasets.Value("int32")),
            "loss_mask": datasets.Sequence(datasets.Value("bool")),
            "seq_len": datasets.Value("int32"),
        }
    )
    val = datasets.Dataset.from_generator(generate_validation, features=features, cache_dir=str(prepared.parent))
    train = datasets.Dataset.from_generator(generate_train, features=features, cache_dir=str(prepared.parent))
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
    """Write the Speculators Arrow dataset from tokenized Levanter stores with a prompt-disjoint holdout."""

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
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("The tokenizer needs an EOS token")

    def write(prepared: Path) -> PreparedSplits:
        splits = _write_masked_dataset(
            prepared,
            lambda: _store_rows(plan, header, eos_token_id, config, Split.TRAIN),
            lambda: _store_rows(plan, header, eos_token_id, config, Split.VALIDATION),
        )
        if splits.validation != plan.validation_rows:
            raise ValueError(f"Found {splits.validation} validation conversations, expected {plan.validation_rows}")
        return splits

    _publish_prepared(output, write)
