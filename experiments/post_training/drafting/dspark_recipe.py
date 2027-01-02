# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline DSpark recipes: the teacher, its training data, and the draft training budget."""

from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from levanter.models.snowball import SnowballConfig
from marin.training.drafting.dspark_data import DraftDataConfig, GrugShape, TokenizedStores
from marin.training.drafting.dspark_distillation import (
    DEFAULT_CHECKPOINT_EVERY_STEPS,
    DEFAULT_DRAFT_SEED,
    DEFAULT_LEARNING_RATE,
    DraftRecipe,
)
from marin.training.drafting.dspark_rollout import RolloutSampling

from experiments.grug.moe_hero_ep.heuristic import HERO_MODEL
from experiments.post_training.drafting import mochi
from experiments.post_training.mochi_assets import (
    MOCHI_SFT2_STEP_404731_EXPORT,
    MOCHI_STEP_400407_EXPORT,
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)


class TeacherFamily(StrEnum):
    SNOWBALL = "snowball"
    MOCHI = "mochi"


class HiddenStateSource(StrEnum):
    """Where draft training reads the teacher's hidden states."""

    LIVE_TEACHER = "live_teacher"
    """A vLLM teacher extracts them as training runs: Snowball's on the training worker, Mochi's as its own
    Iris job that writes them to a Mooncake store."""
    CACHED_ACTIVATIONS = "cached_activations"
    """The prefill stage stores them in object storage, and training reads that cache."""


_SNOWBALL = SnowballConfig()
_TARGETS = MappingProxyType(
    {
        TeacherFamily.SNOWBALL: (
            GrugShape.from_hf_config(_SNOWBALL.to_hf_config(_SNOWBALL.vocab_size).to_dict()),
            (2, 12, 22),
        ),
        TeacherFamily.MOCHI: (
            GrugShape.from_hf_config(HERO_MODEL.to_hf_config(HERO_MODEL.vocab_size).to_dict()),
            (2, 24, 45),
        ),
    }
)

# Snowball's teacher fits on the training worker, so it only runs live. Mochi's teacher is a multi-node gang that
# either prefills the activation cache or serves the trainer live.
_HIDDEN_STATE_SOURCES = MappingProxyType(
    {
        TeacherFamily.SNOWBALL: frozenset({HiddenStateSource.LIVE_TEACHER}),
        TeacherFamily.MOCHI: frozenset({HiddenStateSource.LIVE_TEACHER, HiddenStateSource.CACHED_ACTIVATIONS}),
    }
)


@dataclass(frozen=True)
class CompletedSFT:
    """A Hub commit or a completed Marin producer and its HF subdirectory."""

    family: TeacherFamily
    source: str
    relative_path: str = ""
    tokenizer_source: str | None = None
    artifact_version: str | None = None


MOCHI_STEP_400407 = CompletedSFT(
    family=TeacherFamily.MOCHI,
    source=MOCHI_STEP_400407_EXPORT,
    tokenizer_source=f"hf://{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    artifact_version="2026.11.13",
)

MOCHI_SFT2_STEP_404731 = CompletedSFT(
    family=TeacherFamily.MOCHI,
    source=MOCHI_SFT2_STEP_404731_EXPORT,
    tokenizer_source=f"hf://{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    artifact_version="2026.12.29",
)


@dataclass(frozen=True)
class TargetRollout:
    """Train on replies the teacher generates for the prepared rows' prompts in place of the stored replies."""

    sampling: RolloutSampling
    train_rows: int
    """Training rows rolled out, a fixed random choice from the prepared rows. Training makes one pass over them."""
    serving: mochi.RolloutServing


@dataclass(frozen=True)
class OfflineDSpark:
    """A teacher, its training data, and the draft training budget.

    Set exactly one of ``data``, a completed train/validation chat mix, and ``stores``, tokenized SFT stores.
    """

    teacher: CompletedSFT
    hidden_states: HiddenStateSource
    max_steps: int
    teacher_replicas: int
    trainer_ranks: int
    draft_layers: int
    draft_intermediate_size: int | None
    data: str | None = None
    stores: TokenizedStores | None = None
    max_sequence_length: int = 32768
    max_anchors: int = 12288
    seed: int = DEFAULT_DRAFT_SEED
    mochi_sample: mochi.Sample = mochi.Sample.ALL
    markov_rank: int = 256
    checkpoint_every_steps: int = DEFAULT_CHECKPOINT_EVERY_STEPS
    # Copies of the live teacher, each its own Iris job on ``teacher_replicas`` GPUs.
    teacher_jobs: int = 1
    learning_rate: float = DEFAULT_LEARNING_RATE
    # Teacher layers whose hidden states feed the draft; None uses the family's default taps.
    feature_taps: tuple[int, ...] | None = None
    # The HF directory of a trained draft of this shape to continue training from.
    initial_draft: str | None = field(default=None, metadata={"fingerprint_omit_value": None})
    rollout: TargetRollout | None = None

    def __post_init__(self) -> None:
        if (self.data is None) == (self.stores is None):
            raise ValueError("Set exactly one of data and stores")
        if self.rollout is not None and self.teacher.family is not TeacherFamily.MOCHI:
            raise ValueError("Only Mochi teachers generate rollouts")
        supported = _HIDDEN_STATE_SOURCES[self.teacher.family]
        if self.hidden_states not in supported:
            raise ValueError(
                f"{self.teacher.family} teachers read hidden states from {sorted(supported)}, not {self.hidden_states}"
            )

    def training_recipe(self) -> DraftRecipe:
        shape, default_taps = _TARGETS[self.teacher.family]
        return DraftRecipe(
            data=DraftDataConfig(
                shape=shape,
                mask_token_id=128004,
                max_sequence_length=self.max_sequence_length,
            ),
            draft_layers=self.draft_layers,
            draft_intermediate_size=self.draft_intermediate_size,
            markov_rank=self.markov_rank,
            checkpoint_every_steps=self.checkpoint_every_steps,
            feature_taps=self.feature_taps or default_taps,
            max_anchors=self.max_anchors,
            max_steps=self.max_steps,
            trainer_ranks=self.trainer_ranks,
            teacher_replicas=self.teacher_replicas,
            teacher_jobs=self.teacher_jobs,
            cross_entropy_weight=0.1,
            total_variation_weight=0.9,
            optimizer="muon",
            lr_schedule="linear",
            learning_rate=self.learning_rate,
            seed=self.seed,
            initial_draft=self.initial_draft,
        )
