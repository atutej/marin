# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path

import datasets
import httpx
import numpy as np
import pyarrow.parquet as pq
import pytest
from marin.training.drafting import dspark_rollout
from marin.training.drafting.dspark_data import (
    ARROW_DATASET_DIR,
    HOLDOUT_KEY_TOKENS,
    PREPARED_DIR,
    SPLITS_FILE,
    TOKEN_FREQUENCIES_FILE,
    PreparedSplits,
)
from marin.training.drafting.dspark_rollout import (
    ROLLOUT_PARTS_DIR,
    Generate,
    Reply,
    RolloutSampling,
    recovering,
    roll_out_prepared,
    rolled_out_row,
)
from openai import APIConnectionError


class ScriptedTeacher:
    """Replies with fresh token IDs per call and records each prompt."""

    def __init__(self, reply_length: int = 2, finished: bool = True):
        self.prompts: list[list[int]] = []
        self.reply_length = reply_length
        self.finished = finished

    async def __call__(self, prompt: list[int], max_tokens: int) -> Reply:
        first = 1000 + 10 * len(self.prompts)
        self.prompts.append(prompt)
        tokens = list(range(first, first + min(self.reply_length, max_tokens)))
        return Reply(token_ids=tokens, finished=self.finished)


def _roll_out(teacher, ids, mask, *, max_sequence_length=1 << 16, max_reply_tokens=1 << 16):
    rolled = rolled_out_row(
        teacher,
        np.asarray(ids, dtype=np.int32),
        np.asarray(mask, dtype=bool),
        max_sequence_length=max_sequence_length,
        max_reply_tokens=max_reply_tokens,
    )
    ids, mask = asyncio.run(rolled)
    return ids.tolist(), mask.tolist()


def test_each_reply_follows_the_replies_the_teacher_already_wrote():
    teacher = ScriptedTeacher()
    ids, mask = _roll_out(
        teacher,
        [1, 2, 3, 10, 11, 12, 4, 5, 20, 21, 9],
        [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0],
    )

    assert teacher.prompts == [[1, 2, 3], [1, 2, 3, 1000, 1001, 4, 5]]
    assert ids == [1, 2, 3, 1000, 1001, 4, 5, 1010, 1011]
    assert mask == [False, False, False, True, True, False, False, True, True]


def test_a_row_supervised_from_its_first_token_is_continued_after_its_opening_tokens():
    teacher = ScriptedTeacher()
    text = list(range(1, 400))

    ids, mask = _roll_out(teacher, text, [1] * len(text))

    assert teacher.prompts == [text[:HOLDOUT_KEY_TOKENS]]
    assert ids == [*text[:HOLDOUT_KEY_TOKENS], 1000, 1001]
    assert mask == [False] * HOLDOUT_KEY_TOKENS + [True, True]


def test_a_reply_cut_short_ends_the_row():
    teacher = ScriptedTeacher(finished=False)

    ids, mask = _roll_out(teacher, [1, 10, 2, 20], [0, 1, 0, 1])

    assert len(teacher.prompts) == 1
    assert ids == [1, 1000, 1001]
    assert mask == [False, True, True]


def test_rollout_rows_stay_within_the_sequence_length():
    teacher = ScriptedTeacher(reply_length=5)

    ids, mask = _roll_out(teacher, [1, 10, 2, 3, 20], [0, 1, 0, 0, 1], max_sequence_length=6)

    # The first reply fills five of six positions; the next prompt would leave no room for a reply.
    assert ids == [1, 1000, 1001, 1002, 1003, 1004]
    assert mask == [False, True, True, True, True, True]


def _write_prepared(root: Path, rows: list[tuple[list[int], list[int]]], train: int) -> None:
    prepared = root / PREPARED_DIR
    data = datasets.Dataset.from_dict(
        {
            "input_ids": [ids for ids, _ in rows],
            "loss_mask": [[bool(value) for value in mask] for _, mask in rows],
            "seq_len": [len(ids) for ids, _ in rows],
        }
    )
    data.save_to_disk(str(prepared / ARROW_DATASET_DIR))
    splits = PreparedSplits.from_counts(train, len(rows) - train)
    (prepared / SPLITS_FILE).write_text(json.dumps(splits.__dict__))


def test_a_rolled_out_dataset_keeps_saved_parts_and_counts_generated_training_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(dspark_rollout, "ROWS_PER_PART", 2)
    rows = [([7, index, 8], [0, 1, 1]) for index in range(5)]
    _write_prepared(tmp_path / "source", rows, train=3)
    output = tmp_path / "rolled"
    # A previous attempt saved the first training part.
    saved = output / ROLLOUT_PARTS_DIR / "train" / "000000.parquet"
    saved.parent.mkdir(parents=True)
    pq.write_table(dspark_rollout._part_table([(np.array([7, 5, 5], np.int32), np.array([0, 1, 1], bool))]), saved)
    teacher = ScriptedTeacher(reply_length=1)

    roll_out_prepared(
        source=str(tmp_path / "source"),
        output=str(output),
        generators=[teacher],
        requests=1,
        sampling=RolloutSampling(temperature=1.0, max_reply_tokens=8),
        train_rows=3,
        max_sequence_length=32,
        vocab_size=2048,
    )

    # Rows 2 to 4 are rolled out: the third training row and both validation rows.
    assert len(teacher.prompts) == 3
    prepared = output / PREPARED_DIR
    data = datasets.load_from_disk(str(prepared / ARROW_DATASET_DIR)).with_format(None)
    split = PreparedSplits(**json.loads((prepared / SPLITS_FILE).read_text()))
    assert (split.train, split.validation) == (2, 2)
    assert data["input_ids"][0] == [7, 5, 5]
    assert all(ids[0] == 7 and ids[1] >= 1000 for ids in data["input_ids"][1:])
    frequencies = json.loads((prepared / TOKEN_FREQUENCIES_FILE).read_text())
    train_tokens = [
        token
        for ids, mask in zip(data["input_ids"][:2], data["loss_mask"][:2], strict=True)
        for token, kept in zip(ids, mask, strict=True)
        if kept
    ]
    assert frequencies == {str(token): train_tokens.count(token) for token in set(train_tokens)}
    assert not (output / ROLLOUT_PARTS_DIR).exists()


def test_a_rollout_covers_the_requested_number_of_training_rows(tmp_path):
    rows = [([7, index, 8, 9], [0, 0, 1, 1]) for index in range(6)]
    _write_prepared(tmp_path / "source", rows, train=5)
    output = tmp_path / "rolled"
    teacher = ScriptedTeacher(reply_length=1)

    roll_out_prepared(
        source=str(tmp_path / "source"),
        output=str(output),
        generators=[teacher],
        requests=1,
        sampling=RolloutSampling(temperature=1.0, max_reply_tokens=8),
        train_rows=3,
        max_sequence_length=32,
        vocab_size=2048,
    )

    split = PreparedSplits(**json.loads((output / PREPARED_DIR / SPLITS_FILE).read_text()))
    assert (split.train, split.validation) == (3, 1)
    # Each prompt carries its source row's index, so the prompts name the rows rolled out.
    sources = sorted(prompt[1] for prompt in teacher.prompts)
    assert len(set(sources[:-1])) == 3 and all(row < 5 for row in sources[:-1]) and sources[-1] == 5


def test_a_rollout_needs_enough_training_rows(tmp_path):
    _write_prepared(tmp_path / "source", [([7, 1, 8], [0, 1, 1])] * 3, train=2)

    with pytest.raises(ValueError, match="needs 3 training rows"):
        roll_out_prepared(
            source=str(tmp_path / "source"),
            output=str(tmp_path / "rolled"),
            generators=[ScriptedTeacher()],
            requests=1,
            sampling=RolloutSampling(temperature=1.0, max_reply_tokens=8),
            train_rows=3,
            max_sequence_length=32,
            vocab_size=2048,
        )


class MovingTeacher:
    """A teacher that serves at one address until it is preempted, then restarts at the next address."""

    def __init__(self, restarts: int):
        self.address = 0
        self.restarts = restarts
        self.connections: list[int] = []

    def connect(self) -> Generate:
        if self.connections and self.restarts:
            self.address += 1
            self.restarts -= 1
        address = self.address
        self.connections.append(address)
        replies = ScriptedTeacher()

        async def generate(prompt: list[int], max_tokens: int) -> Reply:
            await asyncio.sleep(0)
            if address != self.address or self.restarts:
                raise APIConnectionError(request=httpx.Request("POST", f"http://teacher-{address}/v1/completions"))
            return await replies(prompt, max_tokens)

        return generate


def test_requests_reconnect_once_to_a_teacher_that_restarted_elsewhere():
    teacher = MovingTeacher(restarts=1)
    generate = recovering(teacher.connect, attempts=3)

    async def requests():
        return await asyncio.gather(*(generate([1, 2], 4) for _ in range(5)))

    replies = asyncio.run(requests())

    assert sorted(reply.token_ids[0] for reply in replies) == [1000, 1010, 1020, 1030, 1040]
    assert teacher.connections == [0, 1]


def test_a_teacher_that_keeps_failing_fails_the_request():
    teacher = MovingTeacher(restarts=5)

    with pytest.raises(APIConnectionError):
        asyncio.run(recovering(teacher.connect, attempts=3)([1, 2], 4))
