# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Named offline DSpark recipes."""

from collections.abc import Callable
from functools import partial
from types import MappingProxyType

from marin.execution.lazy import ArtifactStep
from marin.training.drafting.dspark_data import TokenizedStores

from experiments.post_training.drafting import mochi
from experiments.post_training.drafting.dspark_recipe import MOCHI_STEP_400407, HiddenStateSource, OfflineDSpark
from experiments.post_training.drafting.mochi_mix import scaled_mix, smoke_mix

# A preset builds a complete recipe for an output prefix and returns the mix it trains on, or None when it reads
# tokenized stores.
Preset = Callable[[str], tuple[OfflineDSpark, ArtifactStep | None]]

# The Hero SFT run's tokenized stores (experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json) as a Levanter
# data config. They share Mochi's tokenizer and live in CoreWeave storage. Each store is weighted by its token count,
# so a token budget reads every store at the same fraction.
_HERO_SFT_MIX = "experiments/post_training/drafting/hero_sft_mix_2026_09_29.json"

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


PRESETS: MappingProxyType[str, Preset] = MappingProxyType(
    {
        "mochi-agentic": _mochi_agentic,
        "mochi-agentic-epoch": _mochi_agentic_epoch,
        "mochi-agentic-50m": _mochi_agentic_50m,
        "mochi-agentic-50m-two-layer": _mochi_agentic_50m_two_layer,
        "mochi-live-smoke": _mochi_live_smoke,
        "mochi-live-4b": _mochi_live_4b,
    }
)
