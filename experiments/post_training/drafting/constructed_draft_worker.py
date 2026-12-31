# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build DSpark draft weights for Mochi without gradient steps, and score them offline.

Runs inside the pinned Speculators environment. Every weight comes from one of:
Mochi's own tensors (embeddings, final head), token statistics of the SFT stores (vocabulary, bigram
table), closed-form least squares on Mochi's hidden states and logits, or a hand-designed attention circuit.
The only search is a small grid over global scalars, chosen on training rows held out of the fit.

Constructions, scored by per-slot acceptance ``sum_t min(p_t, q_t)`` against Mochi with the true prefix:

- ``markov``: the backbone head is zero; the Markov head is a low-rank, row-centered log bigram table.
- ``backbone``: the Markov head is zero; ``fc`` is a reduced-rank regression from the taps, an attention
  circuit copies the previous position's features to the anchor slot, and ``lm_head`` is a ridge fit.
- ``full``: both, with the backbone fit to what the Markov head leaves unexplained.

Inputs are local directories staged by ``constructed_draft.py``.
"""

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from safetensors import safe_open
from safetensors.torch import load_file
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.models.utils import apply_verifier_gate
from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution

logger = logging.getLogger("constructed_draft")

DRAFT_VOCAB = 32000
BLOCK = 8
NUM_TAPS = 3
# RMS of the anchor slot's target residual; Mochi's token embeddings have an RMS of about 0.3.
KAPPA_GRID = (1.0, 2.0, 4.0, 8.0)
# Ridge of the o_proj refit on normalized fc outputs, relative to the mean eigenvalue.
OUT_PROJ_RIDGE = 1e-3
# Dirichlet smoothing of the bigram table toward the unigram, in pseudo-counts.
BIGRAM_SMOOTHING = 20.0
# Ridge strengths tried, relative to the mean eigenvalue of the (standardized) feature second moment.
RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
# Per-slot weight in the backbone fit: later slots count less because acceptance is a running product.
SLOT_DECAY = 0.6
# Score margin of the recency circuit between the previous position and any other context position.
RECENCY_MARGIN = 30.0
# Largest distance the recency circuit is designed for.
RECENCY_RANGE = 131072
# The recency heads' context key reads this coordinate of the fc output; the block's own keys see it zeroed.
KEY_COORD = 0
EVAL_ANCHORS = 1024
FIT_ANCHORS = 1024
HEADS = 48
HEAD_DIM = 128
ANCHOR_SEED = 1234

SCALE_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
MARKOV_SCALE_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
MARKOV_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class Row:
    input_ids: torch.Tensor  # [T] long
    loss_mask: torch.Tensor  # [T] long
    taps: torch.Tensor  # [T, 3 * H] bf16
    last: torch.Tensor  # [T, H] bf16, the final layer before Mochi's head


def _cuda() -> torch.device:
    return torch.device("cuda")


# ---------------------------------------------------------------- data


def load_row(dataset, activations: Path, index: int) -> Row:
    item = dataset[index]
    tensors = load_file(str(activations / f"hs_{index}.safetensors"))
    ids = torch.as_tensor(item["input_ids"], dtype=torch.long)
    if not torch.equal(tensors["token_ids"].long(), ids):
        raise ValueError(f"Activation tokens disagree with dataset row {index}")
    hidden = tensors["hidden_states"]  # [T, taps + 1, H]
    if hidden.shape[1] != NUM_TAPS + 1:
        raise ValueError(f"Expected {NUM_TAPS + 1} stored layers, got {hidden.shape}")
    return Row(
        input_ids=ids.to(_cuda()),
        loss_mask=torch.as_tensor(item["loss_mask"], dtype=torch.long).to(_cuda()),
        taps=hidden[:, :NUM_TAPS].flatten(1).to(_cuda(), torch.bfloat16),
        last=hidden[:, NUM_TAPS].to(_cuda(), torch.bfloat16),
    )


class Teacher:
    """Mochi's final norm, gated norm and full LM head, applied to its last hidden states."""

    def __init__(self, model: DSparkDraftModel, teacher_dir: Path):
        index = json.loads((teacher_dir / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(teacher_dir / index["lm_head.weight"]), framework="pt") as f:
            self.lm_head = f.get_tensor("lm_head.weight").to(_cuda(), torch.bfloat16)
        with safe_open(str(teacher_dir / index["model.embed_tokens.weight"]), framework="pt") as f:
            self.embed = f.get_tensor("model.embed_tokens.weight").to(_cuda(), torch.bfloat16)
        self.model = model

    @torch.no_grad()
    def head_input(self, last: torch.Tensor) -> torch.Tensor:
        """The vector Mochi's LM head reads: final norm, then the gated norm, of [N, H] final hidden states."""
        h = self.model.verifier_norm(last)
        return apply_verifier_gate(h, self.model.verifier_gate_down_weight, self.model.verifier_gate_up_weight)

    @torch.no_grad()
    def logits(self, last: torch.Tensor) -> torch.Tensor:
        """Full-vocabulary fp32 logits for [N, H] final hidden states."""
        return (self.head_input(last).to(torch.bfloat16) @ self.lm_head.T).float()


# ---------------------------------------------------------------- vocabulary and bigram table


def count_tokens(counts_dir: Path, vocab: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unigram counts of supervised tokens, and (prev, next) token pairs whose next token is supervised."""
    data = load_from_disk(str(counts_dir)).with_format("numpy")
    unigram = np.zeros(vocab, dtype=np.int64)
    pairs_prev, pairs_next = [], []
    for start in range(0, len(data), 1024):
        batch = data[start : start + 1024]
        for ids, mask in zip(batch["input_ids"], batch["loss_mask"], strict=True):
            ids = np.asarray(ids, dtype=np.int64)
            mask = np.asarray(mask).astype(bool)
            unigram += np.bincount(ids[mask], minlength=vocab)
            pairs_prev.append(ids[:-1][mask[1:]])
            pairs_next.append(ids[1:][mask[1:]])
    return (
        torch.from_numpy(unigram).double().to(_cuda()),
        torch.from_numpy(np.concatenate(pairs_prev)),
        torch.from_numpy(np.concatenate(pairs_next)),
    )


def build_vocabulary(unigram: torch.Tensor, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    freq = {int(t): int(c) for t, c in enumerate(unigram.round().long().tolist()) if c > 0}
    d2t, t2d = build_vocab_mappings_from_distribution(freq, DRAFT_VOCAB, vocab)
    return d2t, t2d


def build_markov(
    unigram: torch.Tensor,
    prev: torch.Tensor,
    nxt: torch.Tensor,
    target_ids: torch.Tensor,
    vocab: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """W1 [vocab, rank] and W2 [draft, rank] whose product approximates the centered log bigram table.

    The last column is a constant: ``W1[:, -1] = 1`` and ``W2[:, -1]`` is the centered log unigram, so every
    row carries the unigram prior. The other ``rank - 1`` columns are a truncated SVD of the centered log
    ratio log P(next | prev) - log P(next), with rows weighted by the square root of the prev token's count.
    """
    to_draft = torch.full((vocab,), -1, dtype=torch.long, device=_cuda())
    to_draft[target_ids] = torch.arange(DRAFT_VOCAB, device=_cuda())
    nd = to_draft[nxt.to(_cuda())]
    keep = nd >= 0
    p = prev.to(_cuda())[keep]
    nd = nd[keep]
    counts = torch.zeros(vocab * DRAFT_VOCAB, dtype=torch.float32, device=_cuda())
    counts.index_add_(0, p * DRAFT_VOCAB + nd, torch.ones_like(p, dtype=torch.float32))
    counts = counts.view(vocab, DRAFT_VOCAB)
    uni = unigram[target_ids].float()
    uni = uni / uni.sum()
    row_total = counts.sum(1, keepdim=True)
    log_uni = uni.log()
    # In place: counts becomes log P(next | prev) - log P(next), row-centered.
    counts.add_(BIGRAM_SMOOTHING * uni).div_(row_total + BIGRAM_SMOOTHING).log_().sub_(log_uni)
    counts.sub_(counts.mean(1, keepdim=True))
    exact = counts.to(torch.bfloat16)
    weight = row_total.sqrt()
    counts.mul_(weight)
    u, s, v = torch.svd_lowrank(counts, q=rank - 1 + 16, niter=4)
    del counts
    u, s, v = u[:, : rank - 1], s[: rank - 1], v[:, : rank - 1]
    root = s.sqrt()
    w1 = torch.where(weight > 0, u * root / weight.clamp_min(1e-12), torch.zeros_like(u))
    w2 = v * root
    bias = log_uni - log_uni.mean()
    w1 = torch.cat([w1, torch.ones(vocab, 1, device=_cuda())], 1)
    w2 = torch.cat([w2, bias[:, None]], 1)
    return w1, w2, exact, bias


# ---------------------------------------------------------------- shared numerics


def teacher_probs(teacher: "Teacher", last: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Mochi's next-token probabilities on the draft vocabulary (softmax over its full vocabulary)."""
    return torch.softmax(teacher.logits(last), -1)[:, target_ids]


def unit_rms(x: torch.Tensor) -> torch.Tensor:
    return x / x.float().pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)


@dataclass
class HiddenMoments:
    """Moments for least squares from features at p - 1 to Mochi's head input at p and the anchor's embedding."""

    gram: torch.Tensor  # sum x x^T
    cross_head: torch.Tensor  # sum x z^T, z = unit-RMS head input of Mochi at p
    cross_embed: torch.Tensor  # sum x e^T, e = embedding of x_p
    head_rms: float  # sum of the RMS of Mochi's head input
    total: int

    @classmethod
    def zeros(cls, width: int, hidden: int) -> "HiddenMoments":
        z = partial(torch.zeros, device=_cuda(), dtype=torch.float64)
        return cls(z(width, width), z(width, hidden), z(width, hidden), 0.0, 0)

    def add(self, x: torch.Tensor, head: torch.Tensor, embed: torch.Tensor) -> None:
        x = x.float()
        self.gram += (x.T @ x).double()
        self.cross_head += (x.T @ unit_rms(head.float())).double()
        self.cross_embed += (x.T @ embed.float()).double()
        self.head_rms += float(head.float().pow(2).mean(-1).sqrt().sum())
        self.total += x.shape[0]


def anchor_positions(row: Row) -> torch.Tensor:
    """Anchor positions p >= 1 whose token is supervised, as the trainer samples anchors."""
    return torch.nonzero(row.loss_mask[1:].bool()).squeeze(-1) + 1


def hidden_moments(rows, teacher: "Teacher", features) -> HiddenMoments:
    """Accumulate moments of ``features(row, p)`` (features of context position p - 1) for every anchor."""
    moments = None
    for row in rows():
        for chunk in anchor_positions(row).split(4096):
            x = features(row, chunk)
            if moments is None:
                moments = HiddenMoments.zeros(x.shape[1], teacher.embed.shape[1])
            moments.add(x, teacher.head_input(row.last[chunk]), teacher.embed[row.input_ids[chunk]])
    return moments


def ridge_maps(m: HiddenMoments, ridges, standardize: bool) -> dict:
    """Ridge maps (B_head, B_embed) per strength, for raw features; ridge is relative to the mean eigenvalue."""
    n = m.total
    scale = (torch.diagonal(m.gram) / n).clamp_min(1e-12).rsqrt() if standardize else torch.ones(m.gram.shape[0], device=_cuda(), dtype=torch.float64)
    gram = (m.gram / n) * scale[:, None] * scale[None, :]
    evals, evecs = torch.linalg.eigh((gram + gram.T) / 2)
    del gram
    evals = evals.clamp_min(0)
    head = evecs.T @ ((m.cross_head / n) * scale[:, None])
    embed = evecs.T @ ((m.cross_embed / n) * scale[:, None])
    maps = {}
    for lam in ridges:
        inverse = (evals + lam * evals.mean()).reciprocal()[:, None]
        maps[lam] = (
            (scale[:, None] * (evecs @ (inverse * head))).float(),
            (scale[:, None] * (evecs @ (inverse * embed))).float(),
        )
    return maps


def markov_residual(w1: torch.Tensor, w2: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """The Markov table's bigram part, without its unigram column."""
    return w1[prev, :-1] @ w2[:, :-1].T


# ---------------------------------------------------------------- the draft model and its circuit


def make_model(config_path: Path, teacher_dir: Path, d2t: torch.Tensor, t2d: torch.Tensor) -> DSparkDraftModel:
    """A DSpark draft with the reference config's contract fields, full-width KV heads and Mochi as verifier."""
    raw = json.loads(config_path.read_text())
    raw["speculators_config"]["verifier"]["name_or_path"] = str(teacher_dir)
    layer = raw["transformer_layer_config"]
    layer["num_attention_heads"] = HEADS
    layer["num_key_value_heads"] = HEADS
    layer["head_dim"] = HEAD_DIM
    layer["attention_bias"] = False
    config = DSparkSpeculatorConfig.from_dict(raw)
    model = DSparkDraftModel(config)
    model.load_vocab_mappings(t2d, d2t)
    model.load_verifier_weights()
    return model.to(_cuda(), torch.bfloat16).eval()


def recency_gains(model: DSparkDraftModel) -> torch.Tensor:
    """Per-rotary-pair weights c_i so that sum_i c_i cos(theta_i * d) peaks at d = 1 over d in [1, range].

    Uses every pair with equal weight, then scales so the score of the previous position beats every
    other context position by RECENCY_MARGIN. Returns the q/k norm gain for one head (head_dim,).
    """
    inv_freq = model.rotary_emb.inv_freq.double().cpu()
    scaling = float(getattr(model.rotary_emb, "attention_scaling", 1.0))
    d = torch.arange(1, RECENCY_RANGE + 1, dtype=torch.float64)
    kernel = torch.cos(d[:, None] * inv_freq[None, :]).sum(1) * scaling**2
    margin = float(kernel[0] - kernel[1:].max())
    if margin <= 0 or kernel[0] <= 0:
        raise ValueError(f"The rotary kernel does not peak at distance 1 (margin {margin})")
    # score(d) = (1 / sqrt(head_dim)) * sum_i (sqrt2 g_i)^2 cos(theta_i d) * scaling^2 with g_q = g_k = g.
    c = RECENCY_MARGIN * math.sqrt(HEAD_DIM) / (2 * margin)
    half = HEAD_DIM // 2
    gain = torch.zeros(HEAD_DIM)
    gain[:half] = math.sqrt(c)
    logger.info("Recency kernel: margin %.4f per unit, c=%.2f, score(1)=%.1f", margin, c, 2 * c * kernel[0] / math.sqrt(HEAD_DIM))
    return gain


@torch.no_grad()
def install_backbone(
    model: DSparkDraftModel,
    fc: torch.Tensor,
    query_direction: torch.Tensor,
    out_proj: torch.Tensor,
) -> None:
    """Set the fc projection and the one-layer copy circuit; the MLP adds nothing.

    Every head is a recency head: its key is the fc output's KEY_COORD (a nearly always positive feature),
    its query the projection of the slot's normalized embedding on ``query_direction``. After the q/k RMS
    norms both are constant vectors up to sign, and RoPE turns their product into a kernel of distance
    that peaks at the previous context position. Block positions have a zero key, because input_layernorm
    zeroes KEY_COORD. Values copy the fc output (head slices of the identity) and ``out_proj`` maps it into
    the residual stream.
    """
    hidden = fc.shape[0]
    model.fc.weight.copy_(fc)
    model.hidden_norm.weight.fill_(1.0)
    layer = model.layers[0]
    layer.input_layernorm.weight.fill_(1.0)
    layer.input_layernorm.weight[KEY_COORD] = 0.0
    layer.post_attention_layernorm.weight.fill_(1.0)
    attn = layer.self_attn
    half = HEAD_DIM // 2
    pattern = torch.zeros(HEAD_DIM, device=fc.device)
    pattern[:half] = 1.0
    q = torch.zeros(HEADS * HEAD_DIM, hidden, device=fc.device)
    k = torch.zeros(HEADS * HEAD_DIM, hidden, device=fc.device)
    for h in range(HEADS):
        rows = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
        q[rows] = pattern[:, None] * query_direction[None, :]
        k[rows, KEY_COORD] = pattern
    attn.q_proj.weight.copy_(q)
    attn.k_proj.weight.copy_(k)
    gain = recency_gains(model).to(fc.device)
    attn.q_norm.weight.copy_(gain)
    attn.k_norm.weight.copy_(gain)
    attn.v_proj.weight.copy_(torch.eye(hidden, device=fc.device))
    attn.o_proj.weight.copy_(out_proj)
    for proj in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
        proj.weight.zero_()
    model.norm.weight.fill_(1.0)
    model.confidence_head.proj.weight.zero_()
    model.confidence_head.proj.bias.fill_(10.0)


@torch.no_grad()
def set_heads(model: DSparkDraftModel, lm_head: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> None:
    model.lm_head.weight.copy_(lm_head)
    model.markov_head.markov_w1.weight.copy_(w1)
    model.markov_head.markov_w2.weight.copy_(w2)


@torch.no_grad()
def draft_forward(model: DSparkDraftModel, row: Row, anchors: int, seed: int):
    """Normalized final hidden states, prev tokens, valid mask and target positions of sampled blocks."""
    torch.manual_seed(seed)
    t = row.input_ids.numel()
    hidden, _, _, mask, block_indices = model._backbone_forward(
        row.taps[None],
        row.input_ids[None],
        row.loss_mask[None],
        row.last[None],
        torch.zeros(1, t, dtype=torch.long, device=_cuda()),
        None,
        max_anchors=anchors,
    )
    prev = row.input_ids[block_indices]
    return hidden[0], prev, mask[0].bool(), block_indices


def draft_logits(model: DSparkDraftModel, hidden: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    logits = model.lm_head(hidden).float()
    return logits + model.markov_head.markov_w2(model.markov_head.markov_w1(prev)).float()


# ---------------------------------------------------------------- fitting


@torch.no_grad()
def fit_fc(rows, search_rows, teacher: Teacher, head_weight, target_ids, w1, w2, hidden: int) -> tuple[torch.Tensor, dict]:
    """fc from the least-squares map of the taps at p - 1 to the residual the anchor slot should end with.

    The anchor slot's residual is e(x_p) + copied features. It should point along Mochi's head input at p, so
    the copied part targets kappa * unit_rms(z_p) - e(x_p). kappa (how much the copy outweighs the embedding)
    and the ridge strength are chosen by the slot-0 acceptance of the full-width map on the search rows, decoded
    with Mochi's own head. fc keeps the top ``hidden - 1`` right-singular directions of the chosen map.
    """
    moments = hidden_moments(rows, teacher, lambda row, p: row.taps[p - 1])
    head_scale = moments.head_rms / moments.total
    maps = ridge_maps(moments, RIDGE_GRID, standardize=True)
    oracle = {}
    for lam, (b_head, b_embed) in maps.items():
        oracle[lam] = hidden_oracle(search_rows, teacher, head_weight, target_ids, b_head, b_embed, head_scale, w1, w2)
        logger.info("fc ridge %g: hidden-space oracle %s", lam, json.dumps(oracle[lam]))
    lam, kappa = max(
        ((lam, kappa) for lam in oracle for kappa in KAPPA_GRID),
        key=lambda c: max(v for k, v in oracle[c[0]].items() if k.startswith(f"kappa_{c[1]}_")),
    )
    b_head, b_embed = maps[lam]
    mapping = kappa * b_head - b_embed  # [width, hidden]
    u, _, _ = torch.linalg.svd(mapping.double(), full_matrices=False)
    projection = u[:, : hidden - 1].T.float()
    width = mapping.shape[0]
    del maps, moments
    fc = torch.cat([projection[:KEY_COORD], torch.zeros(1, width, device=_cuda()), projection[KEY_COORD:]])
    return fc, {"ridge": lam, "kappa": kappa, "head_scale": head_scale, "oracle": {str(k): v for k, v in oracle.items()}}


@torch.no_grad()
def tap_mean_direction(rows) -> torch.Tensor:
    total, n = None, 0
    for row in rows():
        s = row.taps.float().sum(0)
        total = s if total is None else total + s
        n += row.taps.shape[0]
    return (total / n) / (total / n).norm()


@torch.no_grad()
def fit_out_proj(model: DSparkDraftModel, rows, teacher: Teacher, kappa: float) -> torch.Tensor:
    """o_proj so that e(x_p) + o_proj(f(p - 1)) points along Mochi's head input at p, f being the fc output."""
    moments = hidden_moments(rows, teacher, lambda row, p: model.hidden_norm(model.fc(row.taps[p - 1])))
    (b_head, b_embed), = ridge_maps(moments, (OUT_PROJ_RIDGE,), standardize=False).values()
    return (kappa * b_head - b_embed).T.contiguous()  # [hidden out, hidden in]


@torch.no_grad()
def finish_fc(fc: torch.Tensor, mean_dir: torch.Tensor, rows) -> tuple[torch.Tensor, float]:
    """Set fc's key row to the taps' mean direction, scaled to unit mean, and measure how often it is positive."""
    total, positive, n = 0.0, 0, 0
    for row in rows():
        s = row.taps.float() @ mean_dir
        total += float(s.sum())
        positive += int((s > 0).sum())
        n += s.numel()
    fc = fc.clone()
    fc[KEY_COORD] = mean_dir * (n / total)
    return fc, positive / n


@torch.no_grad()
def embedding_direction(teacher: Teacher, model: DSparkDraftModel, unigram: torch.Tensor, mode: str):
    """Query direction over normalized embeddings, and the token-weighted share of anchors it keeps positive.

    ``uniform`` mask slots: the direction is orthogonal to the mask embedding, so mask slots get a zero
    query and attend uniformly. ``recency``: the mask slot gets a positive projection and attends to the
    previous position like the anchor.
    """
    layer = model.layers[0]
    x = layer.input_layernorm(teacher.embed).float()
    weight = (unigram / unigram.sum()).float()
    direction = (weight[:, None] * x).sum(0)
    mask = x[model.mask_token_id]
    m_hat = mask / mask.norm()
    if mode == "uniform":
        direction = direction - (direction @ m_hat) * m_hat
    elif mode == "recency":
        if direction @ m_hat <= 0:
            direction = direction + (1e-3 - float(direction @ m_hat)) * m_hat * direction.norm()
    else:
        raise ValueError(mode)
    direction = direction / direction.norm()
    positive = float((weight * ((x @ direction) > 0).float()).sum())
    return direction, positive


@torch.no_grad()
def hidden_oracle(rows, teacher: Teacher, head_weight, target_ids, b_head, b_embed, head_scale, w1, w2) -> dict:
    """Slot-0 acceptance when the residual is e(x_p) + (kappa B_head - B_embed) taps(p - 1), RMS-normalized and
    read by Mochi's head at ``head_scale`` times a temperature, plus beta times the bigram on x_p."""
    totals: dict = {}
    n = 0
    for row in rows():
        for chunk in anchor_positions(row).split(4096):
            x = row.taps[chunk - 1].float()
            ph, pe = x @ b_head, x @ b_embed
            e = teacher.embed[row.input_ids[chunk]].float()
            probs = teacher_probs(teacher, row.last[chunk], target_ids)
            bigram = markov_residual(w1, w2, row.input_ids[chunk])
            for kappa in KAPPA_GRID:
                logits = unit_rms(e + kappa * ph - pe) @ head_weight.float().T * head_scale
                for beta in (0.0, 1.0):
                    for temp in (0.75, 1.0, 1.5):
                        q = torch.softmax(temp * logits + beta * bigram, -1)
                        key = f"kappa_{kappa}_beta_{beta}_scale_{temp}"
                        totals[key] = totals.get(key, 0.0) + float(torch.minimum(probs, q).sum())
            n += chunk.numel()
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def attention_diagnostics(model: DSparkDraftModel, row: Row, teacher: Teacher) -> dict:
    """For anchor slots of one row: attention mass on p - 1 (head 0, block keys included), and the sizes of the
    embedding and copied parts of the residual stream."""
    layer = model.layers[0]
    attn = layer.self_attn
    t = row.input_ids.numel()
    fc_out = model.hidden_norm(model.fc(row.taps))
    positions = torch.arange(t + BLOCK, device=_cuda())[None]
    cos, sin = model.rotary_emb(fc_out[None], positions)
    cos, sin = cos[0].float(), sin[0].float()

    def rope(x, pos):
        half = x.shape[-1] // 2
        rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
        return x * cos[pos] + rotated * sin[pos]

    k_ctx = attn.k_norm(attn.k_proj(fc_out).view(t, HEADS, HEAD_DIM))[:, 0].float()
    k_ctx = rope(k_ctx, torch.arange(t, device=_cuda()))
    anchors = torch.nonzero(row.loss_mask.bool()).squeeze(-1)
    anchors = anchors[(anchors >= 2) & (anchors < t - BLOCK)][:256]
    mass, cosines, e_rms, a_rms, qpos = [], [], [], [], []
    for p in anchors.tolist():
        x = layer.input_layernorm(teacher.embed[row.input_ids[p]][None])
        q = attn.q_norm(attn.q_proj(x).view(1, HEADS, HEAD_DIM))[:, 0].float()
        q = rope(q, torch.tensor([p], device=_cuda()))
        scores = (k_ctx[:p] @ q[0]) / math.sqrt(HEAD_DIM)
        block_keys = attn.k_norm(attn.k_proj(layer.input_layernorm(teacher.embed[row.input_ids[p : p + 1]])).view(1, HEADS, HEAD_DIM))[:, 0].float()
        mask_keys = attn.k_norm(attn.k_proj(layer.input_layernorm(teacher.embed[model.mask_token_id][None])).view(1, HEADS, HEAD_DIM))[:, 0].float()
        block = torch.cat([block_keys, mask_keys.expand(BLOCK - 1, -1)])
        block = rope(block, torch.arange(p, p + BLOCK, device=_cuda()))
        all_scores = torch.cat([scores, (block @ q[0]) / math.sqrt(HEAD_DIM)])
        prob = torch.softmax(all_scores, -1)
        mass.append(float(prob[p - 1]))
        copied = prob[:p] @ fc_out[:p].float()
        cosines.append(float(torch.nn.functional.cosine_similarity(copied, fc_out[p - 1].float(), dim=0)))
        e_rms.append(float(teacher.embed[row.input_ids[p]].float().pow(2).mean().sqrt()))
        a_rms.append(float(attn.o_proj(copied.to(torch.bfloat16)).float().pow(2).mean().sqrt()))
        qpos.append(float(q[0].norm()))
    return {
        "anchors": len(mass),
        "mass_on_previous_mean": float(np.mean(mass)),
        "mass_on_previous_min": float(np.min(mass)),
        "copied_cosine_to_previous_mean": float(np.mean(cosines)),
        "embedding_rms_mean": float(np.mean(e_rms)),
        "copied_rms_mean": float(np.mean(a_rms)),
        "query_norm_mean": float(np.mean(qpos)),
    }


# ---------------------------------------------------------------- scoring


@torch.no_grad()
def collect(model, rows, teacher: Teacher, target_ids, seed_offset: int):
    """Draft hidden states, prev tokens and Mochi's probabilities on the draft vocabulary, kept on the host.

    Mochi's softmax is over its full vocabulary; only the draft-vocabulary entries are kept (fp16), which is
    all that sum_t min(p_t, q_t) and the coverage need.
    """
    out = []
    for i, row in enumerate(rows()):
        h, prev, mask, idx = draft_forward(model, row, EVAL_ANCHORS, seed=seed_offset + i)
        probs = torch.cat([torch.softmax(teacher.logits(row.last[s]), -1)[:, target_ids] for s in idx.split(4096)])
        out.append((h.cpu(), prev.cpu(), mask.cpu(), probs.to(torch.float16).cpu()))
    return out


@torch.no_grad()
def score_blocks(blocks, head_fn) -> dict:
    """Per-slot mean acceptance and the estimated acceptance length 1 + sum_k prod_{j<=k} alpha_j per block."""
    per_slot = torch.zeros(BLOCK, dtype=torch.float64)
    counts = torch.zeros(BLOCK, dtype=torch.float64)
    lengths, covered = [], []
    for h, prev, mask, probs in blocks:
        h, prev, mask, probs = h.to(_cuda()), prev.to(_cuda()), mask.to(_cuda()), probs.to(_cuda())
        alpha = torch.cat(
            [
                torch.minimum(probs[s].float(), torch.softmax(head_fn(h[s], prev[s]).float(), -1)).sum(-1)
                for s in torch.arange(h.shape[0], device=_cuda()).split(4096)
            ]
        )
        a = alpha.view(-1, BLOCK)
        m = mask.view(-1, BLOCK)
        per_slot += (a * m).sum(0).double().cpu()
        counts += m.sum(0).double().cpu()
        full = m.all(1)
        lengths.append((1 + torch.cumprod(a[full], 1).sum(1)).cpu())
        covered.append(probs[mask].float().sum(-1).cpu())
    alpha_mean = (per_slot / counts).tolist()
    return {
        "alpha_per_slot": alpha_mean,
        "acceptance_length_estimate": float(torch.cat(lengths).double().mean()),
        "acceptance_length_from_means": 1 + float(np.cumprod(alpha_mean).sum()),
        "draft_vocab_coverage": float(torch.cat(covered).double().mean()),
        "blocks": int(torch.cat(lengths).numel()),
    }


def score_reference(path: Path, teacher_dir: Path, rows, teacher: Teacher, seed_offset: int) -> dict:
    raw = json.loads((path / "config.json").read_text())
    raw["speculators_config"]["verifier"]["name_or_path"] = str(teacher_dir)
    config = DSparkSpeculatorConfig.from_dict(raw)
    model = DSparkDraftModel.from_pretrained(str(path), config=config)
    model.load_verifier_weights()
    model = model.to(_cuda(), torch.bfloat16).eval()
    target_ids = model.d2t.to(_cuda()) + torch.arange(model.d2t.numel(), device=_cuda())
    blocks = collect(model, rows, teacher, target_ids, seed_offset)
    result = score_blocks(blocks, lambda h, prev: draft_logits(model, h, prev))
    del model, blocks
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--fit-data", type=Path, required=True, help="Prepared Arrow dataset of the prefilled rows")
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--validation-rows", type=int, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--counts-data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Reference config.json for the contract fields")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="name=dir of a trained draft")
    parser.add_argument("--search-rows", type=int, default=24, help="Training rows left out of the fit for the grid")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report: dict = {"settings": {
        "kappa_grid": KAPPA_GRID, "out_proj_ridge": OUT_PROJ_RIDGE, "bigram_smoothing": BIGRAM_SMOOTHING, "ridge_grid": RIDGE_GRID, "slot_decay": SLOT_DECAY,
        "recency_margin": RECENCY_MARGIN, "eval_anchors": EVAL_ANCHORS, "fit_anchors": FIT_ANCHORS,
    }}

    raw_config = json.loads(args.config.read_text())
    vocab = raw_config["transformer_layer_config"]["vocab_size"]
    hidden = raw_config["transformer_layer_config"]["hidden_size"]
    rank = raw_config["markov_rank"]
    report["reference_config"] = {
        "layers": raw_config["transformer_layer_config"]["num_hidden_layers"],
        "intermediate_size": raw_config["transformer_layer_config"]["intermediate_size"],
        "markov_rank": rank,
        "heads": raw_config["transformer_layer_config"].get("num_attention_heads"),
        "kv_heads": raw_config["transformer_layer_config"].get("num_key_value_heads"),
        "rope": {k: raw_config["transformer_layer_config"].get(k) for k in ("rope_theta", "rope_scaling", "rope_parameters")},
    }

    # 1. Vocabulary and bigram table from token counts.
    unigram, prev, nxt = count_tokens(args.counts_data, vocab)
    d2t, t2d = build_vocabulary(unigram, vocab)
    target_ids = d2t.to(_cuda()) + torch.arange(DRAFT_VOCAB, device=_cuda())
    w1, w2, exact_bigram, unigram_bias = build_markov(unigram, prev, nxt, target_ids, vocab, rank)
    report["counts"] = {"supervised_tokens": float(unigram.sum()), "bigram_pairs": int(prev.numel())}
    logger.info("Counts: %s", json.dumps(report["counts"]))
    del prev, nxt
    torch.cuda.empty_cache()
    logger.info("Vocabulary and Markov table built (%.0fs)", time.time() - started)

    model = make_model(args.config, args.teacher, d2t, t2d)
    teacher = Teacher(model, args.teacher)
    dataset = load_from_disk(str(args.fit_data)).with_format(None)

    fit_rows = range(0, args.train_rows - args.search_rows)
    search_rows = range(args.train_rows - args.search_rows, args.train_rows)
    eval_rows = range(args.train_rows, args.train_rows + args.validation_rows)

    def rows(indices):
        return lambda: (load_row(dataset, args.activations, i) for i in indices)

    # 2. fc: least squares from the taps toward Mochi's head input, plus the positive key coordinate.
    head_weight = teacher.lm_head[target_ids]  # Mochi's own LM head on the draft vocabulary
    fc, stats = fit_fc(rows(fit_rows), rows(search_rows), teacher, head_weight, target_ids, w1, w2, hidden)
    fc, key_positive = finish_fc(fc, tap_mean_direction(rows(fit_rows)), rows(fit_rows))
    kappa, head_scale = stats["kappa"], stats["head_scale"]
    report["fc"] = {**stats, "key_positive_fraction": key_positive}
    logger.info("fc: ridge %g, kappa %g, head scale %.3f; key coordinate positive on %.4f (%.0fs)",
                stats["ridge"], kappa, head_scale, key_positive, time.time() - started)
    del stats
    torch.cuda.empty_cache()

    zero_head = torch.zeros(DRAFT_VOCAB, hidden, device=_cuda())
    out_proj = None
    results: dict = {}

    def markov_only(scale):
        return lambda h, p: scale * (w1[p] @ w2.T)

    def composed(scale: float, beta: float):
        def fn(h, p):
            out = (scale * head_scale) * (h.float() @ head_weight.float().T)
            return out + beta * markov_residual(w1, w2, p) if beta else out
        return fn

    def weights(choice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """lm_head is Mochi's head times a temperature; the Markov table keeps only its bigram part."""
        m1 = torch.cat([choice["beta"] * w1[:, :-1], torch.ones_like(w1[:, -1:])], 1)
        m2 = torch.cat([w2[:, :-1], torch.zeros_like(w2[:, -1:])], 1)
        return (choice["scale"] * head_scale) * head_weight.float(), m1, m2

    for mode in ("uniform", "recency"):
        direction, query_positive = embedding_direction(teacher, model, unigram, mode)
        if out_proj is None:
            install_backbone(model, fc.to(torch.bfloat16).float(), direction, torch.zeros(hidden, hidden, device=_cuda()))
            out_proj = fit_out_proj(model, rows(fit_rows), teacher, kappa)
        install_backbone(model, fc.to(torch.bfloat16).float(), direction, out_proj)
        first_search = next(rows(search_rows)())
        report[f"attention-{mode}"] = attention_diagnostics(model, first_search, teacher)
        logger.info("Attention diagnostics (%s): %s", mode, json.dumps(report[f"attention-{mode}"]))
        del first_search
        search = collect(model, rows(search_rows), teacher, target_ids, seed_offset=10_000)

        if mode == "uniform":
            report["markov_exact_vs_lowrank"] = {
                str(sc): {
                    "exact": score_blocks(search, lambda h, p, sc=sc: sc * (exact_bigram[p].float() + unigram_bias))["acceptance_length_estimate"],
                    "lowrank": score_blocks(search, markov_only(sc))["acceptance_length_estimate"],
                }
                for sc in (1.0, 2.0, 4.0)
            }
            logger.info("Markov exact vs low-rank: %s", json.dumps(report["markov_exact_vs_lowrank"]))

        grid = []
        for beta in MARKOV_WEIGHT_GRID:
            for sc in SCALE_GRID:
                r = score_blocks(search, composed(sc, beta))
                grid.append({"beta": beta, "scale": sc, "length": r["acceptance_length_estimate"], "alpha_per_slot": r["alpha_per_slot"]})
        markov_grid = [
            {"scale": sc, "length": score_blocks(search, markov_only(sc))["acceptance_length_estimate"]}
            for sc in MARKOV_SCALE_GRID
        ]
        best_full = max(grid, key=lambda g: g["length"])
        best_backbone = max((g for g in grid if g["beta"] == 0.0), key=lambda g: g["length"])
        best_markov = max(markov_grid, key=lambda g: g["length"])
        del search
        torch.cuda.empty_cache()

        chosen = {
            "markov": (zero_head, best_markov["scale"] * w1, w2),
            "backbone": weights(best_backbone),
            "full": weights(best_full),
        }
        evaluation = collect(model, rows(eval_rows), teacher, target_ids, seed_offset=20_000)
        for name, (lm, m1, m2) in chosen.items():
            if mode == "recency" and name == "markov":
                continue  # identical to the uniform run: no backbone
            key = name if name == "markov" else f"{name}-{mode}"
            set_heads(model, lm.to(torch.bfloat16), m1.to(torch.bfloat16), m2.to(torch.bfloat16))
            results[key] = score_blocks(evaluation, lambda h, p: draft_logits(model, h, p))
            results[key]["query_positive_fraction"] = query_positive
            directory = args.out / "drafts" / key
            model.save_pretrained(str(directory))
            logger.info("%s: %s", key, json.dumps(results[key]))
        results[f"grid-{mode}"] = {"full": grid, "markov": markov_grid}
        results[f"chosen-{mode}"] = {"full": best_full, "markov": best_markov, "backbone": best_backbone}
        logger.info("Chosen (%s): %s", mode, json.dumps(results[f"chosen-{mode}"]))
        del evaluation
        torch.cuda.empty_cache()

    np.save(args.out / "d2t.npy", d2t.cpu().numpy())
    np.save(args.out / "t2d.npy", t2d.cpu().numpy())
    del model, teacher
    torch.cuda.empty_cache()

    # 3. Trained references, scored on the same validation rows and anchors (their outputs are not used to build).
    model0 = make_model(args.config, args.teacher, d2t, t2d)
    teacher = Teacher(model0, args.teacher)
    del model0
    for spec in args.reference:
        name, path = str(spec).split("=", 1)
        results[f"reference-{name}"] = score_reference(Path(path), args.teacher, rows(eval_rows), teacher, seed_offset=20_000)
        logger.info("reference %s: %s", name, json.dumps(results[f"reference-{name}"]))

    report["results"] = results
    report["seconds"] = time.time() - started
    (args.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
