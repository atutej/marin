# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import datasets
import numpy as np
import pytest
from levanter.models.snowball import GRUG_MOE_ARCHITECTURE
from levanter.store.cache import consolidate_shard_cache_ledgers, write_levanter_cache
from levanter.tokenizers import MarinTokenizer, load_tokenizer
from marin.execution.fingerprint import canonical_json
from marin.training.drafting import dspark_data
from marin.training.drafting.dspark_data import (
    EMBEDDING,
    FINAL_NORM,
    GATE_DOWN,
    GATE_UP,
    GRUG_MASK_TOKEN,
    LM_HEAD,
    STORE_EXEMPLAR,
    DraftDataConfig,
    GrugShape,
    TokenizedStores,
    assistant_header,
    assistant_mask,
    prepare_store_data,
)
from safetensors.numpy import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

START, END, EOS = "<|start|>", "<|end|>", "<|eos|>"
PROMPTS = [f"p{index}" for index in range(40)]
ANSWERS = ["a0", "a1", "a2"]
WORDS = (
    "[UNK]", START, END, "system", "user", "assistant", "question", "answer", "done", "hello", "world", "held",
    EOS, GRUG_MASK_TOKEN, *PROMPTS, *ANSWERS,
)  # fmt: skip
TEMPLATE = (
    "{% for m in messages %}" + START + " {{ m.role }} {{ m.content }} " + END + " {% endfor %}"
    "{% if add_generation_prompt %}" + START + " assistant{% endif %}"
)
HIDDEN, LAYERS = 16, 4


def _save_tokenizer(root: Path, words: tuple[str, ...]) -> None:
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(START, special=True), AddedToken(END, special=True)])
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token=EOS)
    hf.chat_template = TEMPLATE
    hf.save_pretrained(root)


@pytest.fixture
def teacher(tmp_path: Path) -> Path:
    """A toy Grug export whose tokenizer renders chat with message-start tokens."""
    root = tmp_path / "teacher"
    root.mkdir()
    _save_tokenizer(root, WORDS)
    vocab = len(WORDS)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "grug_moe",
                "architectures": [GRUG_MOE_ARCHITECTURE],
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": vocab,
                "max_position_embeddings": 64,
                "initializer_range": 0.02,
                "rms_norm_eps": 1e-5,
            }
        )
    )
    weights = {
        EMBEDDING: np.ones((vocab, HIDDEN), dtype=np.float32),
        LM_HEAD: np.ones((vocab, HIDDEN), dtype=np.float32),
        FINAL_NORM: np.ones((HIDDEN,), dtype=np.float32),
        GATE_DOWN: np.full((2, HIDDEN), 0.25, dtype=np.float32),
        GATE_UP: np.full((HIDDEN, 2), 0.5, dtype=np.float32),
        **{f"model.layers.{i}.input_layernorm.weight": np.ones((HIDDEN,), dtype=np.float32) for i in range(LAYERS)},
    }
    save_file(weights, root / "model.safetensors")
    return root


@pytest.fixture
def tokenizer(teacher: Path) -> MarinTokenizer:
    return load_tokenizer(str(teacher))


@pytest.fixture
def config() -> DraftDataConfig:
    shape = GrugShape(HIDDEN, LAYERS, 2, 1, 8, len(WORDS))
    return DraftDataConfig(shape=shape, mask_token_id=WORDS.index(GRUG_MASK_TOKEN), max_sequence_length=32)


def _render(tokenizer: MarinTokenizer, *turns: tuple[str, str]) -> np.ndarray:
    messages = [{"role": role, "content": content} for role, content in turns]
    return np.asarray(tokenizer.apply_chat_template(messages, tokenize=True), dtype=np.int32)


def test_mask_selects_only_assistant_replies_of_a_rendered_conversation(tokenizer: MarinTokenizer) -> None:
    ids = _render(
        tokenizer,
        ("system", "system"),
        ("user", "question"),
        ("assistant", "answer done"),
        ("user", "hello"),
        ("assistant", "world"),
    )

    mask = assistant_mask(ids, assistant_header(tokenizer))

    assert ids[mask].tolist() == tokenizer.encode(f"answer done {END} world {END}")


def test_mask_keeps_a_reply_that_is_cut_off_before_its_closing_token(tokenizer: MarinTokenizer) -> None:
    ids = _render(tokenizer, ("user", "question"), ("assistant", "answer done"))[:-2]

    mask = assistant_mask(ids, assistant_header(tokenizer))

    assert ids[mask].tolist() == tokenizer.encode("answer")


def test_conversation_without_an_assistant_turn_has_no_supervised_tokens(tokenizer: MarinTokenizer) -> None:
    ids = _render(tokenizer, ("system", "system"), ("user", "question"))

    assert not assistant_mask(ids, assistant_header(tokenizer)).any()


def _conversations(tokenizer: MarinTokenizer) -> list[np.ndarray]:
    """Three replies to each of 40 prompts, each followed by the EOS that tokenization appends."""
    eos = tokenizer.encode(EOS)
    return [
        np.asarray(
            [*_render(tokenizer, ("system", "system"), ("user", prompt), ("assistant", answer)), *eos], dtype=np.int32
        )
        for prompt in PROMPTS
        for answer in ANSWERS
    ]


def _write_cache(root: Path, rows: list[dict[str, np.ndarray]], exemplar: dict) -> str:
    shard = str(root / "part-00000-of-00001")
    write_levanter_cache(iter(rows), shard, metadata={}, batch_size=16)
    consolidate_shard_cache_ledgers([shard], str(root), exemplar)
    return str(root)


def _serialized_chat(tokenizer: MarinTokenizer) -> dict:
    header = [int(token) for token in assistant_header(tokenizer)]
    return {"type": "serialized_chat", "message_start_id": header[0], "assistant_prefix": header}


def _write_manifest(root: Path, tokenizer_path: str, components: dict[str, tuple[str, dict]], weights: dict) -> str:
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "tokenizer": tokenizer_path,
                "components": {
                    name: {"type": "cached", "cache_dir": cache, "flat_cache": True, "format": fmt}
                    for name, (cache, fmt) in components.items()
                },
                "train_weights": weights,
            }
        )
    )
    return str(manifest)


def _write_stores(root: Path, tokenizer: MarinTokenizer, tokenizer_path: str, weights: dict | None = None) -> str:
    """Write two serialized-chat stores splitting the conversations between them, and return their manifest."""
    conversations = _conversations(tokenizer)
    components = {
        name: (
            _write_cache(root / name, [{"input_ids": ids} for ids in conversations[number::2]], STORE_EXEMPLAR),
            _serialized_chat(tokenizer),
        )
        for number, name in enumerate(("alpha", "beta"))
    }
    return _write_manifest(root, tokenizer_path, components, weights or {"alpha": 1.0, "beta": 1.0})


def _prepare(
    tmp_path: Path, teacher: Path, config: DraftDataConfig, manifest: str, *, train_tokens: int, validation_rows: int
) -> tuple[datasets.Dataset, dict]:
    output = tmp_path / "output"
    prepare_store_data(
        output=str(output),
        teacher=str(teacher),
        teacher_subdirectory="",
        stores=TokenizedStores(manifest, train_tokens=train_tokens, validation_rows=validation_rows),
        config=config,
    )
    rows = datasets.load_from_disk(str(output / "prepared" / "dataset"))
    return rows, json.loads((output / "prepared" / "splits.json").read_text())


def test_store_data_holds_out_whole_prompts_and_supervises_only_replies(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig
) -> None:
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher))

    rows, splits = _prepare(tmp_path, teacher, config, manifest, train_tokens=10**9, validation_rows=5)

    train, validation = splits["train"], splits["validation"]
    assert validation == 5
    assert len(rows) == train + validation
    # A prompt is the system and user messages: the first eight tokens of every row.
    prompts = [tuple(row["input_ids"][:8].tolist()) for row in rows]
    assert set(prompts[:train]).isdisjoint(prompts[train:])
    eos, end = tokenizer.encode(EOS)[0], tokenizer.encode(END)[0]
    for row in rows:
        ids, mask = row["input_ids"].tolist(), row["loss_mask"].tolist()
        assert ids[-1] == eos
        assert not mask[-1]
        supervised = [token for token, marked in zip(ids, mask, strict=True) if marked]
        assert len(supervised) == 2  # one answer token and its closing token
        assert supervised[-1] == end


def test_store_data_reads_about_the_requested_number_of_tokens(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig
) -> None:
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher))
    row_tokens = 13  # system, user and assistant messages of 4 tokens each, plus the EOS

    _, splits = _prepare(tmp_path, teacher, config, manifest, train_tokens=50 * row_tokens, validation_rows=3)

    assert splits["validation"] == 3
    assert splits["train"] + splits["validation"] <= 50


def test_store_plan_splits_the_budget_by_weight(tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer) -> None:
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher), weights={"alpha": 3.0, "beta": 1.0})
    store_tokens = 60 * 13  # each store holds 60 conversations of 13 tokens

    plan = dspark_data.plan_store_split(TokenizedStores(manifest, train_tokens=400, validation_rows=3))

    assert plan.keep_fractions == pytest.approx({"alpha": 300 / store_tokens, "beta": 100 / store_tokens})


def test_store_plan_with_token_count_weights_reads_every_store_at_one_fraction(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer
) -> None:
    # A store's token count as its weight reproduces the by-size split exactly, row for row.
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher), weights={"alpha": 780, "beta": 780})

    plan = dspark_data.plan_store_split(TokenizedStores(manifest, train_tokens=400, validation_rows=3))

    assert plan.keep_fractions == {"alpha": 400 / 1560, "beta": 400 / 1560}


def test_store_data_supervises_each_component_as_its_format_directs(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig
) -> None:
    root = tmp_path / "stores"
    conversations = _conversations(tokenizer)
    header = assistant_header(tokenizer)
    words = [WORDS.index(word) for word in ("hello", "world", "held", "done")]
    texts = [np.asarray([*words, WORDS.index(prompt), *words], dtype=np.int32) for prompt in PROMPTS]
    # Chat tokenization records the reply mask itself; the EOS it appends is not part of the reply.
    chats = [
        {"input_ids": ids, "assistant_masks": np.append(assistant_mask(ids, header)[:-1], False).astype(np.int32)}
        for ids in conversations[:60]
    ]
    manifest = _write_manifest(
        root,
        str(teacher),
        {
            "serialized": (
                _write_cache(root / "serialized", [{"input_ids": ids} for ids in conversations[60:]], STORE_EXEMPLAR),
                _serialized_chat(tokenizer),
            ),
            "chat": (_write_cache(root / "chat", chats, dspark_data.CHAT_STORE_EXEMPLAR), {"type": "chat"}),
            "text": (
                _write_cache(root / "text", [{"input_ids": ids} for ids in texts], STORE_EXEMPLAR),
                {"type": "text"},
            ),
        },
        {"serialized": 1.0, "chat": 1.0, "text": 1.0},
    )

    rows, splits = _prepare(tmp_path, teacher, config, manifest, train_tokens=10**9, validation_rows=5)

    chat_prompts = {WORDS.index(prompt) for prompt in PROMPTS[:20]}  # the first 60 conversations
    components = set()
    for row in rows:
        ids, mask = row["input_ids"], row["loss_mask"].tolist()
        if ids[0] == words[0]:
            assert all(mask)
            components.add("text")
        else:
            # Stored chat masks and recovered serialized-chat masks both supervise the reply, not the EOS.
            assert mask == [*assistant_mask(ids.numpy(), header)[:-1].tolist(), False]
            components.add("chat" if chat_prompts & set(ids.tolist()) else "serialized")
    assert components == {"text", "chat", "serialized"}
    # A text row's key is its opening tokens; a conversation's is its prompt. Both fit in the first eight tokens.
    keys = [tuple(row["input_ids"][:8].tolist()) for row in rows]
    assert set(keys[: splits["train"]]).isdisjoint(keys[splits["train"] :])


def test_store_data_does_not_depend_on_how_shards_are_split_into_reads(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig, monkeypatch
) -> None:
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher))
    prepared = {}
    for workers, read_rows in ((1, 256), (4, 7)):
        monkeypatch.setattr(dspark_data, "STORE_WORKERS", workers)
        monkeypatch.setattr(dspark_data, "STORE_READ_ROWS", read_rows)
        output = tmp_path / str(workers)
        rows, splits = _prepare(output, teacher, config, manifest, train_tokens=10**9, validation_rows=5)
        frequencies = (output / "output" / "prepared" / "token_frequencies.json").read_text()
        prepared[workers] = ([row["input_ids"].tolist() for row in rows], splits, frequencies)

    assert prepared[1] == prepared[4]


def test_store_data_refuses_a_teacher_tokenizer_that_differs_from_the_stores(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig
) -> None:
    other = tmp_path / "other-tokenizer"
    other.mkdir()
    _save_tokenizer(other, (*WORDS, "extra"))
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(other))

    with pytest.raises(ValueError, match="tokenizer"):
        _prepare(tmp_path, teacher, config, manifest, train_tokens=10**9, validation_rows=5)


def test_store_data_refuses_a_manifest_that_no_longer_matches_its_pinned_hash(
    tmp_path: Path, teacher: Path, tokenizer: MarinTokenizer, config: DraftDataConfig
) -> None:
    manifest = _write_stores(tmp_path / "stores", tokenizer, str(teacher))
    pinned = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    records = json.loads(Path(manifest).read_text())
    records["components"].pop("beta")
    records["train_weights"].pop("beta")
    Path(manifest).write_text(json.dumps(records))

    with pytest.raises(ValueError, match="manifest"):
        prepare_store_data(
            output=str(tmp_path / "output"),
            teacher=str(teacher),
            teacher_subdirectory="",
            stores=TokenizedStores(manifest, train_tokens=10**9, validation_rows=5, manifest_sha256=pinned),
            config=config,
        )


def test_unpinned_stores_keep_the_identity_they_had_before_the_hash_field() -> None:
    stores = TokenizedStores("manifest.json", train_tokens=10, validation_rows=5)

    assert json.loads(canonical_json(stores)) == {"manifest": "manifest.json", "train_tokens": 10, "validation_rows": 5}
