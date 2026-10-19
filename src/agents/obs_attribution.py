"""Obs block attribution for GambitNet (dense obs path).

Three methods, increasing cost / faithfulness:

  1. attention_token_weight  — decoder attention on the dense token vs sparse tokens.
     Single forward pass. Tells you whether the dense obs is attended to AT ALL; does
     not discriminate between blocks (they all share the same projected token).

  2. gradient_saliency  — |∂logit_top / ∂dense_input| summed by block slice.
     One forward + one backward pass. Continuous attribution per block. Fast (~2×
     inference). Captures which dims within the dense input steer the chosen action.

  3. ablation_kl  — zero each block's slice, re-run forward, measure
     KL(full_logits || ablated_logits) + whether the top action flips.
     13 forward passes per decision. Causal / gold standard.

Architecture note
-----------------
The 204-dim dense obs feeds ``dense_fc: Linear(204, 128)`` → ONE extra token APPENDED
to the encoder output at position ``net.num_words_encoder`` (the last memory slot).
The decoder cross-attends over ALL memory tokens (sparse + dense). There is no per-block
tokenisation — the whole 204-dim vector is fused as a single token, so attention only
gives a coarse "dense vs sparse" split. Per-block resolution requires gradient or
ablation.

Usage
-----
    from agents.obs_attribution import GambitObsAttribution
    attr = GambitObsAttribution(model_dir="DATA/gambit/models/cynthia-ab-armB-content-v1")
    # sparse_inputs = (ei, ev, eo, di, dv, do) — all torch.LongTensor / FloatTensor
    # dense = torch.FloatTensor shape [1, 204]
    result = attr.attribute(sparse_inputs, dense)
    print(result)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn.functional as F

from agents.obs_layout import OFFSETS

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class SparseInputs(NamedTuple):
    """Six tensors the GambitNet forward() expects for sparse encoder+decoder."""
    ei: torch.Tensor  # encoder indices   [N_ei]
    ev: torch.Tensor  # encoder values    [N_ei]
    eo: torch.Tensor  # encoder offsets   [num_words]
    di: torch.Tensor  # decoder indices   [N_di]
    dv: torch.Tensor  # decoder values    [N_di]
    do: torch.Tensor  # decoder offsets   [num_actions]


@dataclass
class BlockAttribution:
    """Attribution scores for a single obs block."""
    name: str
    offset: int
    length: int
    # gradient saliency: mean |∂logit / ∂dim| over this block's slice
    grad_saliency: float = 0.0
    # ablation: KL divergence (nats) when this block is zeroed
    ablation_kl: float = 0.0
    # ablation: whether zeroing this block changed the argmax action
    ablation_top_flip: bool = False


@dataclass
class AttributionResult:
    """Full attribution for one decision."""
    # Fraction of decoder attention on the dense token (vs all sparse tokens).
    dense_token_attn: float = 0.0
    # Per-block breakdown.
    blocks: list[BlockAttribution] = field(default_factory=list)
    # Index of the action the model would choose (argmax of full logits).
    top_action: int = 0

    def sorted_by_saliency(self) -> list[BlockAttribution]:
        return sorted(self.blocks, key=lambda b: b.grad_saliency, reverse=True)

    def sorted_by_ablation(self) -> list[BlockAttribution]:
        return sorted(self.blocks, key=lambda b: b.ablation_kl, reverse=True)

    def __str__(self) -> str:
        lines = [
            f"top_action={self.top_action}  dense_token_attn={self.dense_token_attn:.3f}",
            f"{'block':<32} {'off':>5} {'len':>4} {'saliency':>9} {'abl_kl':>8} {'flip':>5}",
            "-" * 70,
        ]
        for b in self.sorted_by_ablation():
            lines.append(
                f"{b.name:<32} {b.offset:>5} {b.length:>4}"
                f" {b.grad_saliency:>9.4f} {b.ablation_kl:>8.4f}"
                f" {'YES' if b.ablation_top_flip else 'no':>5}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class GambitObsAttribution:
    """Load a GambitNet checkpoint and run obs block attribution.

    Parameters
    ----------
    model_dir:
        Path to the model directory (contains config.json + model.pt or model_int8.pt).
    device:
        Torch device string. Defaults to 'cpu' (attribution is fast enough).
    """

    def __init__(self, model_dir: str, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model_dir = model_dir
        self.net = self._load_net(model_dir)
        self.net.eval()
        # Position of the dense obs token in the encoder memory (last slot).
        self._dense_pos: int = self.net.num_words_encoder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def attribute(
        self,
        sparse: SparseInputs,
        dense: torch.Tensor,
        *,
        methods: tuple[str, ...] = ("attention", "gradient", "ablation"),
    ) -> AttributionResult:
        """Run all requested attribution methods and return a combined result.

        Parameters
        ----------
        sparse:
            Six-tensor SparseInputs (encoder + decoder bags).
        dense:
            Float tensor shape ``[1, TOTAL]`` (the 204-dim obs vector for one decision).
        methods:
            Subset of ``("attention", "gradient", "ablation")``. Omit slow methods
            for hot paths; include all for analysis.
        """
        dense = dense.to(self.device)
        sparse = SparseInputs(*(t.to(self.device) for t in sparse))

        blocks = {name: BlockAttribution(name=name, offset=off, length=length)
                  for name, (off, length) in OFFSETS.items()}

        result = AttributionResult()

        # Full-obs logits (needed by gradient + ablation; compute once).
        with torch.no_grad():
            _, logits_full = self.net(
                sparse.ei, sparse.ev, sparse.eo,
                sparse.di, sparse.dv, sparse.do,
                dense=dense,
            )
        result.top_action = int(logits_full[0].argmax())

        if "attention" in methods:
            result.dense_token_attn = self._attention_token_weight(sparse, dense)

        if "gradient" in methods:
            saliency = self._gradient_saliency(sparse, dense, result.top_action)
            for name, (off, length) in OFFSETS.items():
                blocks[name].grad_saliency = float(saliency[off:off + length].mean())

        if "ablation" in methods:
            abl = self._ablation_kl(sparse, dense, logits_full)
            for name, (kl, flip) in abl.items():
                blocks[name].ablation_kl = kl
                blocks[name].ablation_top_flip = flip

        result.blocks = list(blocks.values())
        return result

    def attention_only(self, sparse: SparseInputs, dense: torch.Tensor) -> float:
        """Fast single-method: dense token attention fraction. Returns float in [0, 1]."""
        return self._attention_token_weight(
            SparseInputs(*(t.to(self.device) for t in sparse)),
            dense.to(self.device),
        )

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _attention_token_weight(
        self, sparse: SparseInputs, dense: torch.Tensor
    ) -> float:
        """Fraction of mean decoder cross-attention on the dense obs token."""
        enc = self._encode_sparse_and_dense(sparse, dense)  # [S, 1, d]
        p = self._decode_bag(sparse)  # [A, 1, d]
        # Call the first decoder layer's attention with need_weights=True.
        # DecoderLayer.forward hard-codes need_weights=False, so we call the
        # underlying MultiheadAttention directly here (analysis path only).
        with torch.no_grad():
            _, attn_w = self.net.decoder[0].attention(p, enc, enc, need_weights=True)
        # attn_w: [1, A, S] — mean over action queries → per-memory-slot weight
        mean_attn = attn_w[0].mean(dim=0)  # [S]
        return float(mean_attn[self._dense_pos].item())

    def _gradient_saliency(
        self,
        sparse: SparseInputs,
        dense: torch.Tensor,
        top_action: int,
    ) -> torch.Tensor:
        """Absolute gradient of top-action logit w.r.t. each dense input dim.

        Returns a [TOTAL] float tensor — sum by OFFSETS slice for per-block scores.
        """
        dense_g = dense.detach().clone().requires_grad_(True)

        # Encoder sparse path (no grad needed — not connected to dense_g).
        with torch.no_grad():
            v = (
                self.net.encoder_bag(sparse.ei, sparse.eo, sparse.ev)
                .reshape(-1, self.net.num_words_encoder, self.net.d_model)
                .transpose(0, 1)
            )
            enc_sparse = self.net.encoder(v)  # [num_words, 1, d]

        # Dense fusion with grad.
        dense_tok = self.net.dense_fc(dense_g).unsqueeze(0)  # [1, 1, d]
        enc = torch.cat([enc_sparse, dense_tok], dim=0)  # [S, 1, d]

        # Decoder (grad flows through cross-attention keys/values).
        p = self._decode_bag(sparse).detach()
        for layer in self.net.decoder:
            p = layer(p, enc)
        logits = self.net.decoder_fc(p).transpose(0, 1).view(1, -1)  # [1, A]

        logits[0, top_action].backward()
        return dense_g.grad[0].abs()  # [TOTAL]

    def _ablation_kl(
        self,
        sparse: SparseInputs,
        dense: torch.Tensor,
        logits_full: torch.Tensor,
    ) -> dict[str, tuple[float, bool]]:
        """KL(full || ablated) and top-action flip for each block zeroed.

        Returns dict mapping block name → (kl_nats, top_flip_bool).
        """
        probs_full = F.softmax(logits_full[0], dim=0)
        top_full = int(logits_full[0].argmax())
        results: dict[str, tuple[float, bool]] = {}
        with torch.no_grad():
            for name, (off, length) in OFFSETS.items():
                d = dense.clone()
                d[0, off:off + length] = 0.0
                _, logits_abl = self.net(
                    sparse.ei, sparse.ev, sparse.eo,
                    sparse.di, sparse.dv, sparse.do,
                    dense=d,
                )
                probs_abl = F.softmax(logits_abl[0], dim=0)
                kl = float(
                    F.kl_div(
                        (probs_abl + 1e-12).log(), probs_full, reduction="sum"
                    ).item()
                )
                flip = int(logits_abl[0].argmax()) != top_full
                results[name] = (kl, flip)
        return results

    def _encode_sparse_and_dense(
        self, sparse: SparseInputs, dense: torch.Tensor
    ) -> torch.Tensor:
        """Encoder bag → TransformerEncoder → append dense token. Returns enc [S, 1, d]."""
        with torch.no_grad():
            v = (
                self.net.encoder_bag(sparse.ei, sparse.eo, sparse.ev)
                .reshape(-1, self.net.num_words_encoder, self.net.d_model)
                .transpose(0, 1)
            )
            enc = self.net.encoder(v)
            if self.net.dense_dim > 0 and dense is not None:
                dense_tok = self.net.dense_fc(dense).unsqueeze(0)
                enc = torch.cat([enc, dense_tok], dim=0)
        return enc

    def _decode_bag(self, sparse: SparseInputs) -> torch.Tensor:
        """Decoder embedding bag → [A, 1, d] action vectors."""
        with torch.no_grad():
            B = 1
            p = (
                self.net.decoder_bag(sparse.di, sparse.do, sparse.dv)
                .reshape(B, -1, self.net.d_model)
                .transpose(0, 1)
            )
        return p

    def _load_net(self, model_dir: str):
        from training.model import GambitNet

        from agents.net_loader import load_model_weights

        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        net = GambitNet(
            cfg["encoder_size"],
            cfg["decoder_size"],
            cfg["num_words_encoder"],
            d_model=cfg.get("d_model", 128),
            num_heads=cfg.get("num_heads", 2),
            d_ff=cfg.get("d_ff", 256),
            n_enc=cfg.get("n_enc", 1),
            n_dec=cfg.get("n_dec", 1),
            dense_dim=int(cfg.get("dense_obs_width", 0)),
            decomposed=bool(cfg.get("decomposed", False)),
            value_dense_skip=bool(cfg.get("value_dense_skip", False)),
        )
        net = load_model_weights(net, model_dir, torch)
        return net.to(self.device)


# ---------------------------------------------------------------------------
# Helpers for building minimal SparseInputs without a live game state
# (useful for smoke tests and offline analysis from saved dense tensors)
# ---------------------------------------------------------------------------

def minimal_sparse_inputs(
    num_words: int,
    num_actions: int,
    encoder_size: int,
    decoder_size: int,
) -> SparseInputs:
    """Build the smallest valid SparseInputs tensors (all zero-index, zero-value).

    Every word / action has exactly one index (row 0 of the embedding table, weight 0),
    so the EmbeddingBag returns the zero vector for each slot. This lets you run attribution
    on the DENSE obs path while holding the sparse path at a neutral baseline.

    Use this for smoke tests and for analysing dense-obs contributions in isolation.
    """
    # Encoder: num_words words, each with 1 index at row 0, value 0.
    ei = torch.zeros(num_words, dtype=torch.long)
    ev = torch.zeros(num_words, dtype=torch.float)
    eo = torch.arange(num_words, dtype=torch.long)
    # Decoder: num_actions candidates, each with 1 index at row 0, value 0.
    di = torch.zeros(num_actions, dtype=torch.long)
    dv = torch.zeros(num_actions, dtype=torch.float)
    do_ = torch.arange(num_actions, dtype=torch.long)
    return SparseInputs(ei, ev, eo, di, dv, do_)
