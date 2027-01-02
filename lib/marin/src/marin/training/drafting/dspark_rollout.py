# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replace the supervised replies of a prepared DSpark dataset with replies the teacher generates."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError
from rigging.filesystem.storage_path import StoragePath

from marin.training.drafting.dspark_data import (
    ARROW_DATASET_DIR,
    PREPARED_DIR,
    ROW_FEATURES,
    SPLITS_FILE,
    TOKEN_FREQUENCIES_FILE,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    PreparedSplits,
    publish_prepared,
    untrained_prefix_length,
)

logger = logging.getLogger(__name__)

ROLLOUT_PARTS_DIR = "rollout-parts"
ROWS_PER_PART = 256
THROUGHPUT_WINDOW = 300
# Picks which training rows a rollout covers when it covers only some of them.
_TRAIN_ROW_SEED = 0
# Parts in flight beyond those the concurrent requests fill, so the next part's rows take the slots a part frees
# while it waits on its longest rows.
_PART_SCHEMA = pa.schema(
    [("input_ids", pa.list_(pa.int32())), ("loss_mask", pa.list_(pa.bool_())), ("seq_len", pa.int32())]
)


@dataclass(frozen=True)
class RolloutSampling:
    """How the teacher generates each reply."""

    temperature: float
    max_reply_tokens: int

    def __post_init__(self) -> None:
        if self.max_reply_tokens < 1:
            raise ValueError("A reply needs room for at least one token")


@dataclass(frozen=True)
class Reply:
    token_ids: list[int]
    finished: bool
    """Whether the teacher ended the reply itself rather than running out of tokens."""


Generate = Callable[[list[int], int], Awaitable[Reply]]
"""Generate a reply to a prompt of token IDs, with at most the given number of tokens."""


def reply_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """The ``[start, end)`` runs of supervised tokens after a row's untrained prefix.

    A row supervised from its first token keeps its first ``HOLDOUT_KEY_TOKENS`` tokens as the prompt, the same
    prefix that assigns it to a split.
    """
    start = untrained_prefix_length(mask)
    padded = np.concatenate(([False], mask[start:].astype(bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]) + start
    return [(int(begin), int(end)) for begin, end in zip(edges[::2], edges[1::2], strict=True)]


async def rolled_out_row(
    generate: Generate,
    input_ids: np.ndarray,
    mask: np.ndarray,
    *,
    max_sequence_length: int,
    max_reply_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Write each supervised reply of a row again with the teacher, in order.

    Each reply is generated after the replies already generated and the stored tokens between replies: the system,
    user and tool messages and the reply headers. Only generated tokens are supervised. The row ends at
    ``max_sequence_length`` or after a reply that ran out of tokens.
    """
    ids: list[int] = []
    supervised: list[bool] = []
    cursor = 0
    for start, end in reply_spans(mask):
        context = input_ids[cursor:start].tolist()
        room = min(max_reply_tokens, max_sequence_length - len(ids) - len(context))
        if room <= 0:
            break
        ids += context
        supervised += [False] * len(context)
        reply = await generate(list(ids), room)
        ids += reply.token_ids
        supervised += [True] * len(reply.token_ids)
        if not reply.finished:
            break
        cursor = end
    return np.asarray(ids, dtype=np.int32), np.asarray(supervised, dtype=bool)


def completion_generator(client: AsyncOpenAI, model: str, temperature: float) -> Generate:
    """Generate with an OpenAI-compatible vLLM completions endpoint that returns the generated token IDs."""

    async def generate(prompt: list[int], max_tokens: int) -> Reply:
        response = await client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body={"return_token_ids": True},
        )
        choice = response.choices[0]
        token_ids = (choice.model_extra or {}).get("token_ids")
        if not token_ids:
            raise ValueError("The teacher returned no generated token IDs")
        return Reply(token_ids=list(token_ids), finished=choice.finish_reason == "stop")

    return generate


def recovering(connect: Callable[[], Generate], attempts: int) -> Generate:
    """Retry a request that fails because the teacher went away, on a new connection to the restarted teacher.

    ``connect`` blocks until the teacher serves and returns a generator bound to its current address. A preempted
    teacher restarts at a new address and loads its weights again, which outlasts the client's own retries. The
    first request to fail on a connection reconnects; requests that fail on the same connection retry on the new one.
    """
    current = connect()
    reconnecting = asyncio.Lock()

    async def generate_through_outages(prompt: list[int], max_tokens: int) -> Reply:
        nonlocal current
        for attempt in range(1, attempts):
            generate = current
            try:
                return await generate(prompt, max_tokens)
            except (APIConnectionError, APITimeoutError, InternalServerError) as error:
                logger.warning("Teacher request failed (%s); waiting for the teacher, attempt %d", error, attempt)
                async with reconnecting:
                    if current is generate:
                        current = await asyncio.to_thread(connect)
        return await current(prompt, max_tokens)

    return generate_through_outages


def limited(generate: Generate, requests: int) -> Generate:
    """Allow at most ``requests`` concurrent calls to ``generate``."""
    slots = asyncio.Semaphore(requests)

    async def bounded(prompt: list[int], max_tokens: int) -> Reply:
        async with slots:
            return await generate(prompt, max_tokens)

    return bounded


@dataclass
class _Window:
    """Replies finished since the last throughput report."""

    tokens: int = 0
    replies: int = 0
    in_flight: int = 0


def _counting(generate: Generate, window: _Window) -> Generate:
    async def counted(prompt: list[int], max_tokens: int) -> Reply:
        window.in_flight += 1
        try:
            reply = await generate(prompt, max_tokens)
        finally:
            window.in_flight -= 1
        window.tokens += len(reply.token_ids)
        window.replies += 1
        return reply

    return counted


async def _report_throughput(window: _Window) -> None:
    """Log the generation rate of each ``THROUGHPUT_WINDOW``, which excludes startup and outages from steady state."""
    while True:
        begin = time.monotonic()
        await asyncio.sleep(THROUGHPUT_WINDOW)
        elapsed = time.monotonic() - begin
        logger.info(
            "Throughput window: %d tokens in %d replies over %.0f seconds, %.0f tokens/second, %d requests open",
            window.tokens,
            window.replies,
            elapsed,
            window.tokens / elapsed,
            window.in_flight,
        )
        window.tokens = window.replies = 0


@dataclass(frozen=True)
class _Part:
    split: str
    index: int
    rows: tuple[int, ...]

    @property
    def name(self) -> str:
        return f"{self.split}/{self.index:06d}.parquet"


def _parts(split: PreparedSplits, train_rows: int) -> list[_Part]:
    """Parts covering ``train_rows`` training rows, a fixed random choice of them, and every validation row."""
    if train_rows > split.train:
        raise ValueError(f"The rollout needs {train_rows} training rows but the prepared dataset has {split.train}")
    chosen = np.sort(np.random.default_rng(_TRAIN_ROW_SEED).permutation(split.train)[:train_rows])
    validation = np.arange(split.train, split.train + split.validation)
    parts = []
    for name, rows in ((TRAIN_SPLIT, chosen), (VALIDATION_SPLIT, validation)):
        for index, begin in enumerate(range(0, len(rows), ROWS_PER_PART)):
            parts.append(_Part(name, index, tuple(int(row) for row in rows[begin : begin + ROWS_PER_PART])))
    return parts


def _part_table(rows: Sequence[tuple[np.ndarray, np.ndarray]]) -> pa.Table:
    """The rows that supervise a token after the first, the condition for a prepared row."""
    kept = [(ids, mask) for ids, mask in rows if mask[1:].any()]
    return pa.table(
        {
            "input_ids": [ids.tolist() for ids, _ in kept],
            "loss_mask": [mask.tolist() for _, mask in kept],
            "seq_len": [len(ids) for ids, _ in kept],
        },
        schema=_PART_SCHEMA,
    )


async def _roll_out_parts(
    dataset: datasets.Dataset,
    parts: list[_Part],
    generators: Sequence[Generate],
    write: Callable[[_Part, pa.Table], None],
    *,
    requests: int,
    max_sequence_length: int,
    max_reply_tokens: int,
) -> None:
    # Rows, not parts, hold the request slots: a part waits on its slowest row, and parts that hold slots while a
    # few long rows finish starve the teacher. Waiters take free slots in order, so parts finish roughly in order.
    row_slots = asyncio.Semaphore(requests)
    started = time.monotonic()
    generated = 0
    window = _Window()
    counted = [_counting(generate, window) for generate in generators]

    async def row(index: int) -> tuple[np.ndarray, np.ndarray]:
        async with row_slots:
            stored = dataset[index]
            return await rolled_out_row(
                counted[index % len(counted)],
                np.asarray(stored["input_ids"], dtype=np.int32),
                np.asarray(stored["loss_mask"], dtype=bool),
                max_sequence_length=max_sequence_length,
                max_reply_tokens=max_reply_tokens,
            )

    async def roll_out_part(part: _Part) -> None:
        nonlocal generated
        rows = await asyncio.gather(*(row(index) for index in part.rows))
        table = _part_table(rows)
        await asyncio.to_thread(write, part, table)
        generated += sum(int(mask.sum()) for _, mask in rows)
        elapsed = time.monotonic() - started
        logger.info(
            "Rolled out %s: %d of %d rows kept, %d generated tokens so far, %.0f tokens/second",
            part.name,
            table.num_rows,
            len(part.rows),
            generated,
            generated / elapsed,
        )

    reporter = asyncio.create_task(_report_throughput(window))
    try:
        await asyncio.gather(*(roll_out_part(part) for part in parts))
    finally:
        reporter.cancel()


def _write_rolled_out_dataset(prepared: Path, parts: list[Path], vocab_size: int) -> PreparedSplits:
    """Join the parts into the Speculators Arrow dataset, training rows first, with the training token counts."""
    split_files = {
        name: sorted(path for path in parts if path.parent.name == name) for name in (TRAIN_SPLIT, VALIDATION_SPLIT)
    }
    frequencies = np.zeros(vocab_size, dtype=np.int64)
    for path in split_files[TRAIN_SPLIT]:
        table = pq.read_table(path)
        ids = table.column("input_ids").combine_chunks().flatten().to_numpy()
        mask = table.column("loss_mask").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        frequencies += np.bincount(ids[mask], minlength=vocab_size)
    splits = {
        name: datasets.Dataset.from_parquet(
            [str(path) for path in files], features=ROW_FEATURES, cache_dir=str(prepared.parent)
        )
        for name, files in split_files.items()
    }
    train, validation = splits[TRAIN_SPLIT], splits[VALIDATION_SPLIT]
    assert isinstance(train, datasets.Dataset) and isinstance(validation, datasets.Dataset)
    if not len(train) or not len(validation):
        raise ValueError("Each split needs at least one rolled-out row")
    # Speculators compares the reloaded input IDs directly with teacher tensors.
    dataset = datasets.concatenate_datasets([train, validation]).with_format("torch")
    dataset.save_to_disk(str(prepared / ARROW_DATASET_DIR))
    counts = {int(token): int(frequencies[token]) for token in np.flatnonzero(frequencies)}
    (prepared / TOKEN_FREQUENCIES_FILE).write_text(json.dumps(counts, sort_keys=True) + "\n")
    return PreparedSplits.from_counts(len(train), len(validation))


def roll_out_prepared(
    *,
    source: str,
    output: str,
    generators: Sequence[Generate],
    requests: int,
    sampling: RolloutSampling,
    train_rows: int,
    max_sequence_length: int,
    vocab_size: int,
) -> None:
    """Write a prepared dataset whose replies the teacher generated from the prompts of ``source``'s rows.

    ``train_rows`` of the training rows and every validation row are rolled out. Each row keeps its untrained
    prefix, so the splits still never share one. Rows
    are rolled out in parts saved under ``output``; a retried attempt keeps the saved parts. ``requests`` is the
    total number of concurrent requests across ``generators``.
    """
    store = StoragePath(output) / ROLLOUT_PARTS_DIR
    with TemporaryDirectory(prefix="dspark-rollout-") as directory:
        scratch = Path(directory)
        (StoragePath(source) / PREPARED_DIR).download_to(str(scratch / "source"), recursive=True)
        split = PreparedSplits(**json.loads((scratch / "source" / SPLITS_FILE).read_text()))
        dataset = datasets.load_from_disk(str(scratch / "source" / ARROW_DATASET_DIR)).with_format(None)
        assert isinstance(dataset, datasets.Dataset)
        parts = _parts(split, train_rows)
        pending = [part for part in parts if not (store / part.name).exists()]
        logger.info("Rolling out %d of %d parts of %d rows", len(pending), len(parts), ROWS_PER_PART)

        def write(part: _Part, table: pa.Table) -> None:
            local = scratch / "parts" / part.name
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, local)
            target = store / part.name
            target.parent.mkdirs()
            target.upload_from(str(local))
            local.unlink()

        asyncio.run(
            _roll_out_parts(
                dataset,
                pending,
                generators,
                write,
                requests=requests,
                max_sequence_length=max_sequence_length,
                max_reply_tokens=sampling.max_reply_tokens,
            )
        )
        local_parts = [scratch / "parts" / part.name for part in parts]
        for part, local in zip(parts, local_parts, strict=True):
            local.parent.mkdir(parents=True, exist_ok=True)
            (store / part.name).download_to(str(local))
        publish_prepared(output, lambda prepared: _write_rolled_out_dataset(prepared, local_parts, vocab_size))
    store.rmtree()
