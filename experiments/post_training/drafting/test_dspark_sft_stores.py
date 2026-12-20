# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

from marin.execution.lazy import resolve
from marin.training.drafting.dspark_data import TokenizedStores

from experiments.post_training.drafting import dspark_sft


def test_store_recipe_prepares_its_data_from_the_tokenized_stores(tmp_path, monkeypatch):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    config = tmp_path / "recipe.json"
    config.write_text(
        json.dumps(
            {
                "teacher": {"family": "snowball", "source": str(teacher), "artifact_version": "2026.11.24"},
                "stores": {
                    "manifest": "s3://bucket/stores.json",
                    "train_tokens": 10_000_000_000,
                    "validation_rows": 4000,
                },
                "max_steps": 100,
                "teacher_replicas": 4,
                "trainer_ranks": 2,
                "draft_layers": 3,
                "draft_intermediate_size": 7936,
            }
        )
    )
    calls = []

    def prepare_store_data(*, output, teacher, teacher_subdirectory, stores, config, tokenizer_source=None):
        calls.append({"teacher": teacher, "stores": stores, "sequence_length": config.max_sequence_length})

    monkeypatch.setattr(dspark_sft, "prepare_store_data", prepare_store_data)

    recipe, mix = dspark_sft._resolve_recipe(str(config), None, str(tmp_path))
    prepared, _ = dspark_sft.artifacts(recipe, teacher=dspark_sft._teacher_artifact(recipe.teacher), mix=mix)
    resolve(replace(prepared, output_path_prefix=f"memory://{tmp_path.name}"))

    assert mix is None
    assert calls == [
        {
            "teacher": str(teacher),
            "stores": TokenizedStores("s3://bucket/stores.json", train_tokens=10_000_000_000, validation_rows=4000),
            "sequence_length": 32768,
        }
    ]
