# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Named offline DSpark recipes."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from types import MappingProxyType

from marin.execution.lazy import ArtifactStep
from marin.training.drafting.dspark_data import TokenizedStores
from marin.training.drafting.dspark_rollout import RolloutSampling

from experiments.post_training.drafting import mochi
from experiments.post_training.drafting.dspark_recipe import (
    MOCHI_SFT2_STEP_404731,
    MOCHI_STEP_400407,
    HiddenStateSource,
    OfflineDSpark,
    TargetRollout,
)
from experiments.post_training.drafting.mochi_mix import scaled_mix, smoke_mix

# A preset builds a complete recipe for an output prefix and returns the mix it trains on, or None when it reads
# tokenized stores.
Preset = Callable[[str], tuple[OfflineDSpark, ArtifactStep | None]]

# The Hero SFT run's tokenized stores (experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json) as a Levanter
# data config. They share Mochi's tokenizer and live in CoreWeave storage. Each store is weighted by its token count,
# so a token budget reads every store at the same fraction.
_HERO_SFT_MIX = "experiments/post_training/drafting/hero_sft_mix_2026_09_29.json"
# The data config Mochi SFT2 trained from (#13703): its new SFT stores and 10% clean-books replay.
_SFT2_MIX = "s3://marin-us-east-08a/marin/experiments/mochi-sft2/manifests/ricardo-lean-repair-books/data.json"
_SFT2_MIX_SHA256 = "62328517324d92b304c28b7b580a9c5a20c5612e0a2eaf37e954d9fc095e37ac"
# The final draft of the mochi-live-4b run.
_MOCHI_LIVE_4B_DRAFT = "s3://marin-us-east-08a/marin/checkpoints/dspark/mochi-live/809e2c4b/2026.12.22/hf"
# SFT2's training tokens relative to Mochi SFT's: 36.3B over about 319B.
_SFT2_TOKEN_RATIO = 0.11
# Optimizer steps of the mochi-live-4b run. Each step packs at most 4 x 32,768 tokens, so steps measure the tokens
# trained on after rows are clipped; the store budget counts them before clipping.
_MOCHI_LIVE_4B_STEPS = 26_708
# Stored tokens for the SFT2 run: enough for its steps, since SFT2 rows clip to about 278K stored tokens per step.
_SFT2_STORED_TOKENS = 850_000_000
# The rollout run spends the 4B run's budget, about 600 GB200-hours, on SFT2 rollouts and on one pass of training
# over them. A 16-GPU teacher generated about 2,300 tokens/second at 512 concurrent requests with replies capped at
# 4,096 tokens; rolled-out rows averaged 4,500 tokens, 73% generated, and packed 26 to a 4 x 32,768-token step.
# Training at about 4.5 seconds per step then needs about 135 GPU-hours of rollouts per hour, so the budget splits
# into about 3.9 hours (3,100 steps) of training and 520 GPU-hours of rollouts.
_SFT2_ROLLOUT_REPLY_TOKENS = 4096
_SFT2_ROLLOUT_TRAIN_ROWS = 81_400
# SFT2 rows average about 31K stored tokens, so this sample holds about 100K rows, more than the rollout needs.
_SFT2_ROLLOUT_STORED_TOKENS = 3_200_000_000
_SFT2_ROLLOUT_VALIDATION_ROWS = 200
_SFT2_ROLLOUT_TEACHER_JOBS = 4

# The Mochi teacher's deployment, shared by every Mochi preset.
_on_mochi = partial(
    OfflineDSpark,
    teacher=MOCHI_STEP_400407,
    hidden_states=HiddenStateSource.CACHED_ACTIVATIONS,
    teacher_replicas=8,
    trainer_ranks=1,
)

# Training against Mochi served live: an eight-node EP32 teacher job and one four-GPU trainer task.
_on_live_mochi = partial(
    OfflineDSpark,
    teacher=MOCHI_STEP_400407,
    hidden_states=HiddenStateSource.LIVE_TEACHER,
    teacher_replicas=32,
    trainer_ranks=4,
)


def _mochi_agentic(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = smoke_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.SMOKE,
        max_steps=3,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_epoch(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = smoke_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=4_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_50m(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = scaled_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=15_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_50m_two_layer(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = scaled_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=15_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=2,
        draft_intermediate_size=6144,
    )
    return recipe, mix


def _mochi_live_smoke(prefix: str) -> tuple[OfflineDSpark, None]:
    recipe = _on_live_mochi(
        stores=TokenizedStores(manifest=_HERO_SFT_MIX, train_tokens=20_000_000, validation_rows=50),
        max_steps=3,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, None


def _mochi_live_4b(prefix: str) -> tuple[OfflineDSpark, None]:
    """A 4B-token run of a 5-layer, 3x-FFN draft against a four-node EP16 teacher."""

    recipe = _on_live_mochi(
        stores=TokenizedStores(manifest=_HERO_SFT_MIX, train_tokens=4_000_000_000, validation_rows=1000),
        teacher_replicas=16,
        max_steps=100_000,
        max_sequence_length=32768,
        max_anchors=12288,
        draft_layers=5,
        draft_intermediate_size=18432,
        markov_rank=1024,
        seed=47,
        checkpoint_every_steps=250,
    )
    return recipe, None


def _mochi_live_sft2_from_4b(prefix: str, *, smoke: bool = False) -> tuple[OfflineDSpark, None]:
    """The 4B run's final draft, trained on against the SFT2 teacher with SFT2's mix for 11% of the 4B run's steps.

    Steps rather than stored tokens set the length, because most SFT2 rows are clipped to 32,768 tokens; the trainer
    shuffles the prepared rows, so stopping before the end of the sample keeps its mix.

    It keeps the 4B run's 32,768-token sequences: one teacher GPU holds the KV cache of one sequence, which caps
    the length near 37,000 tokens. ``smoke`` reads a small sample for three steps.
    """

    recipe, _ = _mochi_live_4b(prefix)
    assert recipe.stores is not None
    stores = TokenizedStores(
        manifest=_SFT2_MIX,
        train_tokens=20_000_000 if smoke else _SFT2_STORED_TOKENS,
        validation_rows=50 if smoke else recipe.stores.validation_rows,
        manifest_sha256=_SFT2_MIX_SHA256,
    )
    recipe = replace(
        recipe,
        teacher=MOCHI_SFT2_STEP_404731,
        stores=stores,
        initial_draft=_MOCHI_LIVE_4B_DRAFT,
    )
    return replace(recipe, max_steps=3 if smoke else round(_SFT2_TOKEN_RATIO * _MOCHI_LIVE_4B_STEPS)), None


def _mochi_live_sft2_rollout(prefix: str, *, smoke: bool = False) -> tuple[OfflineDSpark, None]:
    """A new 4B-run draft trained against the SFT2 teacher on replies it generates for SFT2's prompts.

    Four EP16 teacher jobs roll out a fixed number of training rows, and training makes one pass over them; the
    4B run's step limit is never reached. ``smoke`` rolls out a few rows with replies of at most 2,048 tokens on one
    teacher job and trains three steps.
    """

    recipe, _ = _mochi_live_4b(prefix)
    stores = TokenizedStores(
        manifest=_SFT2_MIX,
        train_tokens=2_000_000 if smoke else _SFT2_ROLLOUT_STORED_TOKENS,
        validation_rows=8 if smoke else _SFT2_ROLLOUT_VALIDATION_ROWS,
        manifest_sha256=_SFT2_MIX_SHA256,
    )
    rollout = TargetRollout(
        sampling=RolloutSampling(temperature=1.0, max_reply_tokens=2048 if smoke else _SFT2_ROLLOUT_REPLY_TOKENS),
        train_rows=32 if smoke else _SFT2_ROLLOUT_TRAIN_ROWS,
        serving=mochi.RolloutServing(
            teacher_replicas=16, teacher_jobs=1 if smoke else _SFT2_ROLLOUT_TEACHER_JOBS, requests_per_job=512
        ),
    )
    recipe = replace(recipe, teacher=MOCHI_SFT2_STEP_404731, stores=stores, rollout=rollout)
    return (replace(recipe, max_steps=3) if smoke else recipe), None


PRESETS: MappingProxyType[str, Preset] = MappingProxyType(
    {
        "mochi-agentic": _mochi_agentic,
        "mochi-agentic-epoch": _mochi_agentic_epoch,
        "mochi-agentic-50m": _mochi_agentic_50m,
        "mochi-agentic-50m-two-layer": _mochi_agentic_50m_two_layer,
        "mochi-live-smoke": _mochi_live_smoke,
        "mochi-live-4b": _mochi_live_4b,
        "mochi-live-sft2-from-4b": _mochi_live_sft2_from_4b,
        "mochi-live-sft2-from-4b-smoke": partial(_mochi_live_sft2_from_4b, smoke=True),
        "mochi-live-sft2-rollout": _mochi_live_sft2_rollout,
        "mochi-live-sft2-rollout-smoke": partial(_mochi_live_sft2_rollout, smoke=True),
    }
)
