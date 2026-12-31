# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage Mochi activations and token samples, build constructed DSpark drafts, and publish them with a report.

Runs as one GPU Iris task after ``dspark_sft --stage prefill`` of ``mochi-constructed-fit`` and
``--stage prepare`` of ``mochi-constructed-counts``. The worker in ``constructed_draft_worker.py`` runs in the
pinned Speculators environment. Each draft it writes is checked against the DSpark serving contract.
"""

import json
import logging
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import numpy as np
from marin.execution.lazy import artifact_identity
from marin.training.drafting.activation_store import read_activation_cache
from marin.training.drafting.dspark_data import ARROW_DATASET_DIR, PREPARED_DIR, SPLITS_FILE, PreparedSplits
from marin.training.drafting.dspark_distillation import (
    _install_speculators,
    _speculators_environment,
    _stage_frozen_weights,
    validate_draft,
)
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.post_training.drafting import dspark_sft, mochi
from experiments.post_training.drafting.dspark_presets import PRESETS

logger = logging.getLogger(__name__)

_FIT_PRESET = "mochi-constructed-fit"
_COUNTS_PRESET = "mochi-constructed-counts"
_REFERENCE_ROOT = "s3://marin-us-east-08a/marin/checkpoints/dspark/mochi-live"
# Trained drafts read only for their config and as comparison points.
_REFERENCES = {"1layer": "2bf61c82", "3layer-r256": "b9f0d9de", "5layer-4b": "809e2c4b"}
_CONTRACT_REFERENCE = "1layer"
_REFERENCE_VERSION = "2026.12.22"
_WORKER = Path(__file__).with_name("constructed_draft_worker.py")


def _prepared_path(preset: str, prefix: str) -> tuple[str, object, object]:
    recipe, _ = PRESETS[preset](prefix)
    teacher = dspark_sft._teacher_artifact(recipe.teacher)
    prepared, _ = dspark_sft.artifacts(recipe, teacher=teacher, mix=None)
    return prepared.path(prefix), prepared, (recipe, teacher)


@click.command()
@click.option("--output", required=True, help="Object-storage prefix for the drafts and report.")
def main(output: str) -> None:
    configure_logging()
    configure_coreweave_s3()
    prefix = marin_prefix()

    fit_path, fit_prepared, (fit_recipe, teacher) = _prepared_path(_FIT_PRESET, prefix)
    counts_path, _, _ = _prepared_path(_COUNTS_PRESET, prefix)
    training = mochi.cached_recipe(fit_recipe.training_recipe(), fit_recipe.mochi_sample)
    key = mochi.activation_cache_key(artifact_identity(teacher), fit_prepared, training, fit_recipe.mochi_sample)
    cache = read_activation_cache(mochi._activation_cache_root(key, prefix), reusable_for=mochi._ACTIVATION_REUSE_WINDOW)
    if cache is None:
        raise ValueError("No complete Mochi activation cache for mochi-constructed-fit; run its prefill stage")

    with TemporaryDirectory(prefix="constructed-draft-", dir="/cache") as directory:
        scratch = Path(directory)
        fit_local = scratch / "fit"
        (StoragePath(fit_path) / PREPARED_DIR).download_to(str(fit_local), recursive=True)
        split = PreparedSplits(**json.loads((fit_local / SPLITS_FILE).read_text()))
        counts_local = scratch / "counts"
        (StoragePath(counts_path) / PREPARED_DIR).download_to(str(counts_local), recursive=True)
        activations = scratch / "activations"
        logger.info("Downloading activations from %s", cache)
        cache.download_to(str(activations), recursive=True)
        teacher_local = scratch / "teacher"
        _stage_frozen_weights(StoragePath(teacher.path(prefix)) / fit_recipe.teacher.relative_path, teacher_local)
        references = {}
        for name, fingerprint in _REFERENCES.items():
            local = scratch / "references" / name
            StoragePath(f"{_REFERENCE_ROOT}/{fingerprint}/{_REFERENCE_VERSION}/hf").download_to(str(local), recursive=True)
            references[name] = local

        env = _speculators_environment("0")
        python = _install_speculators(scratch, env, ())
        out = scratch / "out"
        command = [
            python, "-I", str(_WORKER),
            "--teacher", str(teacher_local),
            "--fit-data", str(fit_local / ARROW_DATASET_DIR),
            "--train-rows", str(split.train),
            "--validation-rows", str(split.validation),
            "--activations", str(activations),
            "--counts-data", str(counts_local / ARROW_DATASET_DIR),
            "--config", str(references[_CONTRACT_REFERENCE] / "config.json"),
            "--out", str(out),
        ]
        for name, local in references.items():
            command += ["--reference", f"{name}={local}"]
        subprocess.run(command, env=env, check=True)

        reference_config = json.loads((references[_CONTRACT_REFERENCE] / "config.json").read_text())
        layer = reference_config["transformer_layer_config"]
        recipe = replace(
            training,
            draft_layers=layer["num_hidden_layers"],
            draft_intermediate_size=layer["intermediate_size"],
            markov_rank=reference_config["markov_rank"],
        )
        mapping = np.load(out / "d2t.npy")
        report = json.loads((out / "report.json").read_text())
        report["contract"] = {}
        for draft in sorted((out / "drafts").iterdir()):
            validate_draft(draft, recipe, mapping)
            report["contract"][draft.name] = "passed"
        (out / "report.json").write_text(json.dumps(report, indent=2))
        StoragePath(output).mkdirs()
        for path in sorted(out.rglob("*")):
            if path.is_file():
                (StoragePath(output) / str(path.relative_to(out))).upload_from(str(path))
        click.echo(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
