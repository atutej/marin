# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets.exceptions import DatasetGenerationError
from levanter.models.snowball import GRUG_MOE_ARCHITECTURE
from marin.datakit.chat_normalize import CHAT_SCHEMA
from marin.training.drafting import activation_store
from marin.training.drafting.dspark_data import (
    EMBEDDING,
    FINAL_NORM,
    GATE_DOWN,
    GATE_UP,
    GRUG_MASK_TOKEN,
    LM_HEAD,
    DraftDataConfig,
    GrugShape,
    inspect_teacher,
    prepare_data,
)
from marin.training.drafting.dspark_distillation import (
    ActivationFiles,
    DraftRecipe,
    MooncakeStore,
    TrainerInputs,
    _stage_initial_draft,
    _write_config_and_build_command,
    extraction_config,
    generation_lookahead,
    mooncake_extraction_config,
    sequence_bytes,
    validate_draft,
)
from marin.training.drafting.mooncake_runtime import metric_totals
from marin.training.drafting.trainer_gang import RENDEZVOUS_PORT, TrainerNode
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from safetensors.numpy import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast


@pytest.fixture
def recipe() -> DraftRecipe:
    return DraftRecipe(
        draft_layers=3,
        data=DraftDataConfig(shape=GrugShape(16, 4, 2, 1, 8, 8), mask_token_id=7, max_sequence_length=16),
        feature_taps=(1, 3),
        max_anchors=8,
        max_steps=1,
        trainer_ranks=1,
        teacher_replicas=1,
        cross_entropy_weight=0.1,
        total_variation_weight=0.9,
        optimizer="muon",
        lr_schedule="linear",
        draft_vocab_size=3,
        markov_rank=4,
    )


@pytest.fixture
def teacher(tmp_path: Path) -> Path:
    root = tmp_path / "teacher"
    root.mkdir()
    vocab = {
        word: index
        for index, word in enumerate(("[UNK]", "system", "prompt", "answer", "held", "done", "tag", GRUG_MASK_TOKEN))
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(GRUG_MASK_TOKEN, special=True)])
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    hf.chat_template = (
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }} {% endgeneration %}"
        "{% else %}{{ m.content }} {% endif %}{% endfor %}"
    )
    hf.save_pretrained(root)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "grug_moe",
                "architectures": [GRUG_MOE_ARCHITECTURE],
                "hidden_size": 16,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": 8,
                "max_position_embeddings": 32,
                "initializer_range": 0.02,
                "rms_norm_eps": 1e-5,
            }
        )
    )
    weights = {
        EMBEDDING: np.ones((8, 16), dtype=np.float32),
        LM_HEAD: np.arange(128, dtype=np.float32).reshape(8, 16) / 128,
        FINAL_NORM: np.ones((16,), dtype=np.float32),
        GATE_DOWN: np.full((2, 16), 0.25, dtype=np.float32),
        GATE_UP: np.full((16, 2), 0.5, dtype=np.float32),
        **{f"model.layers.{i}.input_layernorm.weight": np.ones((16,), dtype=np.float32) for i in range(4)},
    }
    save_file(weights, root / "model.safetensors")
    return root


def _mix(tmp_path: Path, *, overlapping: bool, harmony: bool) -> Path:
    def chat(prompt: str, answer: str) -> dict:
        messages = [("system", "system"), ("user", prompt), ("assistant", answer)]
        if not harmony:
            return {"messages": [{"role": role, "content": content} for role, content in messages]}
        return {
            "id": prompt,
            "messages": [
                {
                    "role": role,
                    "channel": "final" if role == "assistant" else None,
                    "content": [{"type": "text", "text": content}],
                }
                for role, content in messages
            ],
        }

    train = tmp_path / "train" / "rows.parquet"
    val = tmp_path / "validation" / "rows.parquet"
    train.parent.mkdir()
    val.parent.mkdir()
    schema = CHAT_SCHEMA if harmony else None
    pq.write_table(pa.Table.from_pylist([chat("prompt", "answer done")], schema=schema), train)
    rows = [chat("held", "tag"), chat("prompt", "answer done" if overlapping else "done")]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), val)
    return tmp_path


@pytest.mark.parametrize("overlapping", [False, True])
@pytest.mark.parametrize("harmony", [False, True], ids=["openai", "datakit"])
def test_prepare_data_masks_and_holds_out_rendered_rows(
    tmp_path: Path, teacher: Path, recipe: DraftRecipe, overlapping: bool, harmony: bool
) -> None:
    storage = StoragePath(f"memory://{tmp_path.name}")
    output = storage / "output"
    mix = _mix(tmp_path, overlapping=overlapping, harmony=harmony)
    for file in teacher.iterdir():
        directory = "tokenizer" if harmony and file.name not in {"config.json", "model.safetensors"} else "teacher"
        (storage / f"{directory}/{file.name}").upload_from(str(file))
    for name in ("train/rows.parquet", "validation/rows.parquet"):
        (storage / f"mix/{name}").upload_from(str(mix / name))
    kwargs = dict(
        output=str(output),
        teacher=str(storage / "teacher"),
        teacher_subdirectory="",
        mix=str(storage / "mix"),
        config=recipe.data,
        tokenizer_source=str(storage / "tokenizer") if harmony else None,
    )
    if overlapping:
        with pytest.raises(DatasetGenerationError):
            prepare_data(**kwargs)
        assert not (output / "prepared").exists()
        return

    prepare_data(**kwargs)
    prepared = tmp_path / "staged-data"
    (output / "prepared").download_to(str(prepared), recursive=True)
    rows = datasets.load_from_disk(str(prepared / "dataset"))
    split = json.loads((prepared / "splits.json").read_text())
    assert int(len(rows) * split["train_ratio"]) == 1
    assert torch.equal(rows[0]["input_ids"], torch.tensor([1, 2, 3, 5]))
    assert torch.equal(rows[0]["loss_mask"], torch.tensor([False, False, True, True]))
    assert rows[1]["input_ids"].tolist() == [1, 4, 6]
    assert json.loads((prepared / "token_frequencies.json").read_text()) == {"3": 1, "5": 1}


def test_teacher_preflight_rejects_an_incomplete_sharded_export(teacher: Path, recipe: DraftRecipe) -> None:
    (teacher / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {EMBEDDING: "missing.safetensors"}}))
    with pytest.raises(ValueError, match=r"missing\.safetensors"):
        inspect_teacher(
            StoragePath(str(teacher)),
            recipe.data,
            layers=recipe.draft_layers,
            intermediate_size=recipe.intermediate_size,
        )


def _write_draft(ckpt: Path, decoder: dict, mapping: np.ndarray) -> dict[str, np.ndarray]:
    """Write a toy DSpark checkpoint of the ``recipe`` fixture's shape and return its tensors."""
    ckpt.mkdir()
    config = {
        "speculators_model_type": "dspark",
        "layer_type": "qwen3",
        "sample_from_anchor": True,
        "block_size": 8,
        "aux_hidden_state_layer_ids": [1, 3],
        "mask_token_id": 7,
        "draft_vocab_size": 3,
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "transformer_layer_config": decoder,
        "speculators_config": {"proposal_methods": [{"speculative_tokens": 8}]},
    }
    (ckpt / "config.json").write_text(json.dumps(config))
    weights = {
        "fc.weight": np.zeros((16, 32), dtype=np.float32),
        LM_HEAD: np.zeros((3, 16), dtype=np.float32),
        "markov_head.markov_w1.weight": np.zeros((8, 4), dtype=np.float32),
        "markov_head.markov_w2.weight": np.zeros((3, 4), dtype=np.float32),
        "confidence_head.proj.weight": np.zeros((1, 20), dtype=np.float32),
        "d2t": mapping.astype(np.int64),
    }
    save_file(weights, ckpt / "model.safetensors")
    return weights


def test_draft_config_preserves_feature_taps_and_vocab_mapping(
    tmp_path: Path, teacher: Path, recipe: DraftRecipe
) -> None:
    decoder = inspect_teacher(
        StoragePath(str(teacher)), recipe.data, layers=recipe.draft_layers, intermediate_size=recipe.intermediate_size
    )
    speculative, _ = extraction_config(recipe, tmp_path / "hidden_states")
    assert speculative["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"] == [1, 3, 4]
    ckpt = tmp_path / "draft"
    weights = _write_draft(ckpt, decoder, np.array([0, 2, 5]))
    weight_file = ckpt / "model.safetensors"
    validate_draft(ckpt, recipe, np.array([0, 2, 5]))
    save_file({**weights, "d2t": np.array([0, 3, 5])}, weight_file)
    with pytest.raises(ValueError, match="vocabulary mapping"):
        validate_draft(ckpt, recipe, np.array([0, 2, 5]))


def test_live_teacher_and_trainer_share_one_mooncake_store(tmp_path: Path, recipe: DraftRecipe) -> None:
    master = "10.0.0.1:50051"
    speculative, transfer = mooncake_extraction_config(recipe, master)
    command = _write_config_and_build_command(
        tmp_path / "teacher",
        recipe,
        "python",
        tmp_path / "data",
        tmp_path,
        tmp_path / "checkpoints",
        MooncakeStore(master, local_host="10.0.0.1", sample_bytes=3 * 1024**3, lookahead=24),
        train_ratio=0.9,
        inputs=TrainerInputs(steps=3, epoch_steps=3, packages={}),
        endpoint="http://teacher:8000/v1",
    )
    train = json.loads((tmp_path / "train.json").read_text())

    assert speculative["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"] == [1, 3, 4]
    teacher_store = transfer["kv_connector_extra_config"]["mooncake"]
    assert teacher_store["master_server_address"] == train["backend"]["mooncake_master"] == master
    # One serialized config reaches every teacher node, so each host must resolve its own address.
    assert "local_hostname" not in teacher_store
    assert train["data"]["hidden_states_backend"] == "mooncake"
    # Each reader stages one 3 GiB sample; each teacher GPU holds sixteen full-length sequences and stages four.
    assert train["backend"]["mooncake_local_buffer_gib"] == 4
    assert teacher_store["global_segment_size"] == 16 * sequence_bytes(recipe)
    assert teacher_store["local_buffer_size"] >= 4 * sequence_bytes(recipe)
    assert (train["data"]["num_workers"], train["data"]["prefetch_factor"]) == (8, 1)
    assert train["generation"] == {
        "vllm_endpoint": "http://teacher:8000/v1",
        "on_missing": "generate",
        "on_generate": "delete",
        "generation_lookahead": 24,
    }
    assert command[1:3] == ["-m", "speculators.train"]


def test_lookahead_keeps_four_requests_per_teacher_gpu(recipe: DraftRecipe) -> None:
    # Eight data workers per rank already keep one request each outstanding.
    assert generation_lookahead(replace(recipe, teacher_replicas=32, trainer_ranks=4)) == 24
    assert generation_lookahead(replace(recipe, teacher_replicas=16, trainer_ranks=4)) == 8
    assert generation_lookahead(replace(recipe, teacher_replicas=8, trainer_ranks=4)) == 0
    # Two 16-GPU teachers feeding eight ranks keep the same load on each teacher GPU as one feeding four.
    assert generation_lookahead(replace(recipe, teacher_replicas=16, teacher_jobs=2, trainer_ranks=8)) == 8


def test_a_follower_node_joins_the_leaders_rendezvous(tmp_path: Path, recipe: DraftRecipe) -> None:
    command = _write_config_and_build_command(
        tmp_path / "teacher",
        replace(recipe, trainer_ranks=8),
        "python",
        tmp_path / "data",
        tmp_path,
        tmp_path / "checkpoints",
        MooncakeStore("10.0.0.1:50051", local_host="10.0.0.2", sample_bytes=3 * 1024**3, lookahead=8),
        train_ratio=0.9,
        inputs=TrainerInputs(steps=3, epoch_steps=3, packages={}),
        endpoint="http://teacher:8000/v1",
        node=TrainerNode(rank=1, count=2, leader_host="10.0.0.1"),
    )

    launcher = command[: command.index("speculators.train") - 1]
    assert launcher == [
        "python",
        "-m",
        "torch.distributed.run",
        "--nnodes=2",
        "--node-rank=1",
        "--nproc-per-node=4",
        "--master-addr=10.0.0.1",
        f"--master-port={RENDEZVOUS_PORT}",
    ]


def test_teacher_metrics_sum_over_engines() -> None:
    exposition = "\n".join(
        [
            "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
            'vllm:prompt_tokens_total{engine="0",model_name="m"} 1000.0',
            'vllm:prompt_tokens_total{engine="1",model_name="m"} 500.0',
            'vllm:num_requests_running{engine="0",model_name="m"} 3.0',
            'vllm:num_requests_waiting{engine="1",model_name="m"} 2.0',
            'vllm:prompt_tokens_created{engine="0",model_name="m"} 1.7e9',
        ]
    )

    assert metric_totals(exposition) == {
        "vllm:prompt_tokens_total": 1500.0,
        "vllm:num_requests_running": 3.0,
        "vllm:num_requests_waiting": 2.0,
    }


def test_activation_cache_reuses_completed_rows_until_the_reuse_window_ends(tmp_path, monkeypatch):
    now = 0.0
    monkeypatch.setattr(activation_store, "time", lambda: now)
    root = StoragePath(str(tmp_path / "cached"))
    reusable_for = Duration.from_hours(48)

    def populate(path):
        activation_store.activation_path(path, 0).write_bytes(b"activation")

    cache = activation_store.get_or_build_activation_cache(root, reusable_for=reusable_for, populate=populate)
    assert activation_store.read_activation_cache(root, reusable_for=reusable_for) == cache
    reused = activation_store.get_or_build_activation_cache(
        root, reusable_for=reusable_for, populate=lambda _: pytest.fail("recomputed existing activations")
    )
    assert reused == cache
    assert activation_store.activation_path(reused, 0).read_bytes() == b"activation"

    now += reusable_for.to_seconds()
    assert activation_store.read_activation_cache(root, reusable_for=reusable_for) is None
    replacement = activation_store.get_or_build_activation_cache(root, reusable_for=reusable_for, populate=populate)
    assert replacement != cache
    assert activation_store.activation_path(replacement, 0).read_bytes() == b"activation"
    assert activation_store.activation_path(cache, 0).read_bytes() == b"activation"


def test_activation_cache_retries_without_exposing_partial_rows(tmp_path):
    root = StoragePath(str(tmp_path / "cached"))
    reusable_for = Duration.from_hours(48)

    def fail(path):
        activation_store.activation_path(path, 0).write_bytes(b"partial")
        raise RuntimeError("teacher stopped")

    with pytest.raises(RuntimeError):
        activation_store.get_or_build_activation_cache(root, reusable_for=reusable_for, populate=fail)
    assert activation_store.read_activation_cache(root, reusable_for=reusable_for) is None

    def populate(path):
        activation_store.activation_path(path, 0).write_bytes(b"complete")
        activation_store.activation_path(path, 1).write_bytes(b"complete")

    cache = activation_store.get_or_build_activation_cache(root, reusable_for=reusable_for, populate=populate)
    assert [activation_store.activation_path(cache, row).read_bytes() for row in range(2)] == [b"complete"] * 2


def test_trainer_saves_step_checkpoints_and_resumes_from_them(tmp_path: Path, recipe: DraftRecipe) -> None:
    recipe = replace(recipe, checkpoint_every_steps=250)
    _write_config_and_build_command(
        tmp_path,
        recipe,
        "python",
        tmp_path / "data",
        tmp_path,
        tmp_path / "checkpoints",
        ActivationFiles(StoragePath(str(tmp_path / "hidden"))),
        train_ratio=0.9,
        inputs=TrainerInputs(steps=500, epoch_steps=1000, packages={}),
        endpoint=None,
    )

    trainer = json.loads((tmp_path / "train.json").read_text())["trainer"]

    assert trainer["checkpoint_freq"] == 0.25
    assert trainer["checkpoint_layout"] == "step"
    assert trainer["max_steps"] == 500
    assert "no_resume_from_checkpoint" not in trainer


def test_a_run_from_a_trained_draft_loads_it_and_keeps_its_vocabulary(
    tmp_path: Path, teacher: Path, recipe: DraftRecipe
) -> None:
    decoder = inspect_teacher(
        StoragePath(str(teacher)), recipe.data, layers=recipe.draft_layers, intermediate_size=recipe.intermediate_size
    )
    _write_draft(tmp_path / "trained", decoder, np.array([0, 2, 5]))
    recipe = replace(recipe, initial_draft=str(tmp_path / "trained"))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # Maps built from this run's token counts, which the trained draft's head does not score.
    np.save(scratch / "d2t.npy", np.array([1, 1, 1]))

    _stage_initial_draft(StoragePath(recipe.initial_draft), scratch, recipe)
    _write_config_and_build_command(
        tmp_path / "teacher",
        recipe,
        "python",
        tmp_path / "data",
        scratch,
        tmp_path / "checkpoints",
        ActivationFiles(StoragePath(str(tmp_path / "hidden"))),
        train_ratio=0.9,
        inputs=TrainerInputs(steps=3, epoch_steps=3, packages={}),
        endpoint=None,
    )

    draft = json.loads((scratch / "train.json").read_text())["draft"]
    assert draft["from_pretrained"] == str(scratch / "initial-draft")
    assert "draft_config" not in draft
    assert np.load(scratch / "d2t.npy").tolist() == [0, 2, 5]
    # Draft token i is target token i + d2t[i]: targets 0, 3 and 7.
    assert np.flatnonzero(np.load(scratch / "t2d.npy")).tolist() == [0, 3, 7]


def test_a_trained_draft_of_another_shape_is_refused(tmp_path: Path, teacher: Path, recipe: DraftRecipe) -> None:
    decoder = inspect_teacher(
        StoragePath(str(teacher)), recipe.data, layers=recipe.draft_layers, intermediate_size=recipe.intermediate_size
    )
    _write_draft(tmp_path / "trained", decoder, np.array([0, 2, 5]))
    recipe = replace(recipe, initial_draft=str(tmp_path / "trained"), markov_rank=8)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    with pytest.raises(ValueError, match="markov_rank"):
        _stage_initial_draft(StoragePath(recipe.initial_draft), scratch, recipe)
