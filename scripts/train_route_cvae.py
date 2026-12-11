from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from _workflow_config import PROJECT_ROOT
from torch import nn
from torch.optim import AdamW

from data_preprocessing.route_preprocessing import (
    build_training_samples_from_db,
    split_route_samples,
)
from model_training.model_utils import (
    filter_samples_by_decoder_max_len,
    iter_minibatches,
    select_device,
)
from model_training.route_vae_bottleneck import (
    RouteConditionalVAE,
    RouteVAEBottleneck,
    RouteVAEBottleneckConfig,
    kl_divergence_loss,
)
from model_training.route_vae_decoder import (
    RouteTransformerDecoder,
    RouteVAEDecoderConfig,
)
from model_training.route_vae_encoder import RouteTransformerEncoder
from model_training.route_vae_mlp_encoder import RouteMlpEncoder, RouteMlpEncoderConfig
from model_training.route_vae_parallel_decoder import (
    RouteParallelDecoder,
    RouteVAEParallelDecoderConfig,
)
from model_training.training_config import TrainingConfig, load_training_config
from model_training.training_utils import (
    DecoderEOSIds,
    masked_mse,
    prepare_cvae_training_batch,
)


@dataclass
class EpochMetrics:
    total_loss: float
    categorical_loss: float
    numeric_loss: float
    kl_raw: float       # unweighted KL before applying free bits
    num_batches: int
    pairwise_loss: float = 0.0      # unweighted pairwise distance MSE (0 when pairwise_weight=0)
    move_vector_loss: float = 0.0   # unweighted move-vector MSE (0 when move_vector_weight=0)


def _log(message: str) -> None:
    print(message, flush=True)


def _loss_components(
    metrics: EpochMetrics, args: TrainingConfig, *, include_auxiliary: bool = True
) -> dict[str, float]:
    reconstruction = metrics.categorical_loss + args.numeric_weight * metrics.numeric_loss
    pairwise = args.numeric_weight * args.pairwise_weight * metrics.pairwise_loss
    move_vector = args.numeric_weight * args.move_vector_weight * metrics.move_vector_loss
    components = {
        "loss": metrics.total_loss,
        "reconstruction": reconstruction,
        "weighted KL": metrics.total_loss - reconstruction - pairwise - move_vector,
        "raw KL": metrics.kl_raw,
    }
    if include_auxiliary and args.pairwise_weight > 0:
        components["weighted pairwise"] = pairwise
    if include_auxiliary and args.move_vector_weight > 0:
        components["weighted move vector"] = move_vector
    return components


def _format_losses(components: dict[str, float]) -> str:
    return " | ".join(f"{name} {value:.4f}" for name, value in components.items())


def _compute_kl_beta(
    *,
    epoch: int,
    target_kl_beta: float,
    kl_warmup_epochs: int,
    kl_warmup_offset: int = 0,
    kl_cycle_epochs: int = 0,
    kl_cycle_ratio: float = 0.5,
) -> float:
    """Compute the KL beta for this epoch.

    Cyclic annealing (kl_cycle_epochs > 0): each cycle linearly ramps beta from
    0 → target over the first (cycle_epochs × ratio) epochs, then holds at target
    for the remainder.  Repeats every kl_cycle_epochs epochs throughout training.
    This forces repeated z-expansion phases where the decoder must learn to use z.

    Linear warmup fallback (kl_cycle_epochs == 0): kl_beta stays at 0 for the
    first kl_warmup_offset epochs, then ramps linearly from 0 → target over the
    next kl_warmup_epochs epochs, then holds at target.
    """
    if kl_cycle_epochs > 0:
        cycle_pos = (epoch - 1) % kl_cycle_epochs   # 0-indexed within current cycle
        ramp_len = max(1, int(kl_cycle_epochs * kl_cycle_ratio))
        if cycle_pos < ramp_len:
            return float(target_kl_beta) * (cycle_pos / ramp_len)
        return float(target_kl_beta)
    if epoch <= kl_warmup_offset:
        return 0.0
    if kl_warmup_epochs <= 0:
        return float(target_kl_beta)
    ramp_epoch = epoch - kl_warmup_offset
    ratio = min(max(ramp_epoch, 0), kl_warmup_epochs) / float(kl_warmup_epochs)
    return float(target_kl_beta) * ratio


def _compute_ss_ratio(*, epoch: int, target_ss_ratio: float, ss_warmup_epochs: int) -> float:
    """Linear warmup for scheduled sampling ratio: 0 → target over ss_warmup_epochs."""
    if target_ss_ratio <= 0.0:
        return 0.0
    if ss_warmup_epochs <= 0:
        return float(target_ss_ratio)
    ratio = min(max(epoch, 0), ss_warmup_epochs) / float(ss_warmup_epochs)
    return float(target_ss_ratio) * ratio


def _compute_move_vector_loss(
    x_pred: torch.Tensor,
    y_pred: torch.Tensor,
    x_tgt: torch.Tensor,
    y_tgt: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE on consecutive directed move vectors (Δx, Δy) in sequence order.

    Unlike pairwise distance loss (which is rotation-invariant and cannot distinguish
    left-leaning from right-leaning routes), move vectors directly supervise the
    directional shape features that ``step_x_var`` and ``move_size`` measure.

    Args:
        x_pred, y_pred: predicted positions [B, L], normalised to [0, 1].
        x_tgt,  y_tgt:  target  positions  [B, L], normalised to [0, 1].
        valid_mask:     [B, L] bool — True for non-padded positions.

    Returns:
        Scalar mean loss (0.0 when fewer than 2 valid positions per sample).
    """
    if x_pred.shape[1] < 2:
        return x_pred.new_tensor(0.0)

    dx_pred = x_pred[:, 1:] - x_pred[:, :-1]   # [B, L-1]
    dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
    dx_tgt  = x_tgt[:, 1:]  - x_tgt[:, :-1]
    dy_tgt  = y_tgt[:, 1:]  - y_tgt[:, :-1]

    # Include a pair only when both adjacent positions are non-padded.
    pair_mask = valid_mask[:, 1:] & valid_mask[:, :-1]   # [B, L-1]
    return masked_mse(dx_pred, dx_tgt, pair_mask) + masked_mse(dy_pred, dy_tgt, pair_mask)


def _compute_mask_max(*, epoch: int, warmup_epochs: int) -> float:
    """Return the upper bound for mask-rate sampling at this epoch.

    During warmup (epoch < warmup_epochs) the maximum mask rate ramps linearly
    from 0 → 1.  After warmup it stays at 1.0 so each training batch samples
    mask_rate ~ Uniform[0, 1).
    """
    if warmup_epochs <= 0:
        return 1.0
    return min(epoch / warmup_epochs, 1.0)


def _mix_predictions_into_batch(
    gt_batch: dict[str, torch.Tensor],
    model_out: dict[str, torch.Tensor],
    ss_ratio: float,
    dec_cfg: RouteVAEDecoderConfig,
) -> dict[str, torch.Tensor]:
    """Replace decoder input positions 1..L-1 with own predictions from position i-1.

    For each position i ∈ [1, L-1], flips a coin: with probability ss_ratio use the
    model's prediction from output position i-1 (denormalised to raw batch values);
    otherwise keep the ground-truth input.

    Categorical argmax excludes the EOS slot so EOS never feeds back mid-sequence.
    Continuous values are denormalised identically to _autoregressive_forward.
    """
    B, L = gt_batch["type_encoded_id"].shape
    device = gt_batch["type_encoded_id"].device
    if L <= 1:
        return gt_batch

    # Output positions 0..L-2 become candidate inputs at positions 1..L-1.
    # Exclude EOS from argmax (last logit index) to prevent EOS propagating mid-sequence.
    pred_type = model_out["type_logits"][:, :L-1, :-1].argmax(-1)   # [B, L-1]
    pred_role = model_out["role_logits"][:, :L-1, :-1].argmax(-1)
    pred_hole = model_out["hole_logits"][:, :L-1, :-1].argmax(-1)

    pred_x       = model_out["x_pred"][:, :L-1] * (dec_cfg.x_max - dec_cfg.x_min) + dec_cfg.x_min
    pred_y       = model_out["y_pred"][:, :L-1] * (dec_cfg.y_max - dec_cfg.y_min) + dec_cfg.y_min
    pred_ori_sin = model_out["orientation_sin_pred"][:, :L-1] * 2.0 - 1.0
    pred_ori_cos = model_out["orientation_cos_pred"][:, :L-1] * 2.0 - 1.0
    pred_size    = model_out["size_pred"][:, :L-1] * 3.0 + 2.0

    use_pred = torch.rand(B, L - 1, device=device) < ss_ratio  # [B, L-1]

    def _mix_cat(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        out = gt.clone()
        out[:, 1:] = torch.where(use_pred, pred, gt[:, 1:])
        return out

    def _mix_float(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        out = gt.clone()
        out[:, 1:] = torch.where(use_pred, pred.to(gt.dtype), gt[:, 1:])
        return out

    return {
        **gt_batch,
        "type_encoded_id":  _mix_cat(gt_batch["type_encoded_id"],   pred_type),
        "role_encoded_id":  _mix_cat(gt_batch["role_encoded_id"],   pred_role),
        "hole_encoded_id":  _mix_cat(gt_batch["hole_encoded_id"],   pred_hole),
        "x":               _mix_float(gt_batch["x"],                pred_x),
        "y":               _mix_float(gt_batch["y"],                pred_y),
        "orientation_sin": _mix_float(gt_batch["orientation_sin"],  pred_ori_sin),
        "orientation_cos": _mix_float(gt_batch["orientation_cos"],  pred_ori_cos),
        "size":            _mix_float(gt_batch["size"],             pred_size),
    }


def _save_loss_curve(
    *,
    epochs: list[int],
    train_total: list[float],
    val_total: list[float],
    train_recon: list[float],
    val_recon: list[float],
    train_kl: list[float],
    val_kl: list[float],
    output_path: Path,
) -> None:
    if not epochs:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))

    for ax, train, val, title in [
        (ax1, train_total, val_total, "Total Loss"),
        (ax2, train_recon, val_recon, "Reconstruction Loss"),
        (ax3, train_kl, val_kl, "KL Divergence Loss"),
    ]:
        ax.plot(epochs, train, label="Train", linewidth=2)
        ax.plot(epochs, val, label="Val", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _set_decoder_self_attn_frozen(model: RouteConditionalVAE, frozen: bool) -> int:
    """Freeze or unfreeze self-attention in every decoder layer.

    Supports both the old nn.TransformerDecoder backbone (model.decoder.decoder)
    and the new AdaLN decoder (model.decoder.layers with AdaLNTransformerLayer).
    Returns the number of affected parameters (0 for parallel decoder or any
    decoder without identifiable self-attention layers).
    """
    # New AdaLN decoder: model.decoder.layers is a ModuleList of AdaLNTransformerLayer
    layers_direct = getattr(model.decoder, "layers", None)
    if layers_direct is not None and hasattr(layers_direct, "__iter__"):
        count = 0
        for layer in layers_direct:
            sa = getattr(layer, "self_attn", None)
            if sa is not None:
                for p in sa.parameters():
                    p.requires_grad_(not frozen)
                    count += p.numel()
        if count > 0:
            return count

    # Legacy fallback: old nn.TransformerDecoder backbone (model.decoder.decoder)
    transformer = getattr(model.decoder, "decoder", None)
    if transformer is None or not hasattr(transformer, "layers"):
        return 0
    count = 0
    for layer in transformer.layers:
        sa = getattr(layer, "self_attn", None)
        if sa is not None:
            for p in sa.parameters():
                p.requires_grad_(not frozen)
                count += p.numel()
    return count


def _build_model(
    vocabs: Any,
    device: torch.device,
    *,
    latent_dim: int,
    encoder_d_model: int,
    encoder_nhead: int,
    encoder_num_layers: int,
    encoder_dim_feedforward: int,
    decoder_d_model: int,
    decoder_num_layers: int,
    decoder_dim_feedforward: int,
    use_absolute_pos: bool = True,
    use_type_feature: bool = True,
    use_cls_token: bool = False,
    shape_desc_dim: int = 9,
    use_mlp_encoder: bool = False,
    decoder_token_dropout: float = 0.0,
    decoder_mask_rate: float = 0.0,
    use_parallel_decoder: bool = False,
) -> tuple[RouteConditionalVAE, DecoderEOSIds]:
    # --- Build encoder ---
    if use_mlp_encoder:
        mlp_enc_cfg = RouteMlpEncoderConfig(
            shape_desc_dim=shape_desc_dim,
            d_model=encoder_d_model,
            num_layers=encoder_num_layers,
        )
        encoder: RouteTransformerEncoder | RouteMlpEncoder = RouteMlpEncoder(mlp_enc_cfg)
        enc_d_model = encoder_d_model
        # Vocab sizes still needed for decoder heads; borrow from vocabs.
        _vcfg = vocabs.to_transformer_config(d_model=encoder_d_model, nhead=8,
                                              num_layers=1, dim_feedforward=256)
        type_vocab_size   = _vcfg.type_vocab_size
        role_vocab_size   = _vcfg.role_vocab_size
        hole_id_vocab_size = _vcfg.hole_id_vocab_size
        x_min, x_max = _vcfg.x_min, _vcfg.x_max
        y_min, y_max = _vcfg.y_min, _vcfg.y_max
    else:
        if encoder_d_model % encoder_nhead != 0:
            raise ValueError(
                f"--encoder-d-model ({encoder_d_model}) must be divisible by --encoder-nhead ({encoder_nhead})"
            )
        enc_cfg = vocabs.to_transformer_config(
            d_model=encoder_d_model,
            nhead=encoder_nhead,
            num_layers=encoder_num_layers,
            dim_feedforward=encoder_dim_feedforward,
        )
        enc_cfg.use_absolute_pos = use_absolute_pos
        enc_cfg.use_type_feature = use_type_feature
        enc_cfg.use_cls_token = use_cls_token
        if use_cls_token:
            enc_cfg.shape_desc_dim = shape_desc_dim
        encoder = RouteTransformerEncoder(enc_cfg)
        enc_d_model        = enc_cfg.d_model
        type_vocab_size    = enc_cfg.type_vocab_size
        role_vocab_size    = enc_cfg.role_vocab_size
        hole_id_vocab_size = enc_cfg.hole_id_vocab_size
        x_min, x_max = enc_cfg.x_min, enc_cfg.x_max
        y_min, y_max = enc_cfg.y_min, enc_cfg.y_max

    bottleneck_cfg = RouteVAEBottleneckConfig(
        encoder_embedding_dim=enc_d_model,
        latent_dim=latent_dim,
        hidden_dim=enc_d_model,
    )

    if use_parallel_decoder:
        dec_cfg: RouteVAEParallelDecoderConfig | RouteVAEDecoderConfig = RouteVAEParallelDecoderConfig(
            type_vocab_size=type_vocab_size,
            role_vocab_size=role_vocab_size,
            hole_id_vocab_size=hole_id_vocab_size,
            latent_dim=latent_dim,
            d_model=decoder_d_model,
            mlp_depth=decoder_num_layers,
        )
        decoder = RouteParallelDecoder(dec_cfg)
    else:
        if decoder_d_model % 8 != 0:
            raise ValueError(f"--decoder-d-model ({decoder_d_model}) must be divisible by nhead=8")
        dec_cfg = RouteVAEDecoderConfig(
            type_vocab_size=type_vocab_size,
            role_vocab_size=role_vocab_size,
            hole_id_vocab_size=hole_id_vocab_size,
            latent_dim=latent_dim,
            d_model=decoder_d_model,
            num_layers=decoder_num_layers,
            dim_feedforward=decoder_dim_feedforward,
            use_absolute_pos=use_absolute_pos,
            use_type_feature=use_type_feature,
            token_dropout=decoder_token_dropout,
            mask_rate=decoder_mask_rate,
            x_min=x_min, x_max=x_max,
            y_min=y_min, y_max=y_max,
        )
        decoder = RouteTransformerDecoder(dec_cfg)

    model = RouteConditionalVAE(
        encoder=encoder,
        bottleneck=RouteVAEBottleneck(bottleneck_cfg),
        decoder=decoder,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    if use_mlp_encoder:
        _log(
            f"Encoder     MLP, {mlp_enc_cfg.num_layers} layers, width {mlp_enc_cfg.d_model}, "
            f"{mlp_enc_cfg.shape_desc_dim} shape features"
        )
    else:
        _log(
            f"Encoder     Transformer, {enc_cfg.num_layers} layers, width {enc_cfg.d_model}, "
            f"{enc_cfg.nhead} attention heads, feed-forward width {enc_cfg.dim_feedforward}"
        )
    if use_parallel_decoder:
        _log(
            f"Decoder     Parallel MLP, depth {dec_cfg.mlp_depth}, width {dec_cfg.d_model}"
        )
    elif decoder_mask_rate > 0.0:
        _log(
            f"Decoder     Masked bidirectional Transformer (AdaLN), {dec_cfg.num_layers} layers, "
            f"width {dec_cfg.d_model}, {dec_cfg.nhead} attention heads, mask rate {dec_cfg.mask_rate:g}"
        )
    else:
        _log(
            f"Decoder     Autoregressive Transformer (AdaLN), {dec_cfg.num_layers} layers, "
            f"width {dec_cfg.d_model}, {dec_cfg.nhead} attention heads"
        )
    _log(f"Model       {latent_dim} latent dimensions, {total_params:,} parameters")

    eos_ids = DecoderEOSIds(
        type_eos_id=model.decoder.type_eos_id,
        role_eos_id=model.decoder.role_eos_id,
        hole_eos_id=model.decoder.hole_eos_id,
    )
    return model, eos_ids


def _load_or_build_samples_and_vocabs(args: TrainingConfig) -> tuple[list[Any], Any]:
    cache_path = Path(args.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache_key = {
        "db_path": str(Path(args.db_path).resolve()),
        "metadata_source": args.metadata_source,
        "metadata_product_id": args.metadata_product_id,
        "required_product_id": 1,
        "require_full_metadata": args.require_full_metadata,
        "max_routes": args.max_routes,
        "min_holds": args.min_holds,
        "min_quality_average": args.min_quality_average,
        "min_ascensionist_count": args.min_ascensionist_count,
    }

    if cache_path.exists() and not args.rebuild_cache:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("cache_key") == cache_key:
            _log(f"Dataset     Loaded {len(payload['samples']):,} routes from {cache_path}")
            return payload["samples"], payload["vocabs"]

    _log(f"Dataset     Preprocessing routes from {args.db_path}")
    samples, vocabs = build_training_samples_from_db(
        args.db_path,
        require_full_metadata=args.require_full_metadata,
        metadata_source=args.metadata_source,
        metadata_product_id=args.metadata_product_id,
        max_routes=args.max_routes,
        min_holds=args.min_holds,
        min_quality_average=args.min_quality_average,
        min_ascensionist_count=args.min_ascensionist_count,
    )
    torch.save({"cache_key": cache_key, "samples": samples, "vocabs": vocabs}, cache_path)
    _log(f"Dataset     Cached {len(samples):,} routes at {cache_path}")
    return samples, vocabs



def _autoregressive_forward(
    model: RouteConditionalVAE,
    prepared: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Autoregressive forward pass with no teacher forcing.

    Encodes normally (mean z), then decodes one token at a time, feeding each
    step's predicted token back as the next step's input.  All B sequences in
    the batch are processed in parallel; only the L time-steps are sequential.

    Denormalisation constants must match training_utils.prepare_cvae_training_batch:
      x   : raw ∈ [x_min, x_max]  →  target = (x − x_min) / (x_max − x_min)
      y   : raw ∈ [y_min, y_max]  →  target = (y − y_min) / (y_max − y_min)
      ori : raw ∈ [−1, 1]         →  target = (ori + 1) / 2
      size: raw ∈ [2, 5]          →  target = (size − 2) / 3
    """
    enc_out = model.encoder(prepared["encoder_batch"])
    bn_out  = model.bottleneck(enc_out["route_embedding"], sample_latent=False)
    z       = bn_out["z"]

    dec_cfg    = model.decoder.cfg
    target_len = prepared["categorical_targets"]["type_target"].shape[1]  # L + 1
    B          = z.shape[0]

    # Running decoder input — raw feature values updated at each step.
    # Position 0 is the BOS slot (zeros, overwritten by bos_embedding inside decoder).
    seq = {
        "type_encoded_id": torch.zeros(B, target_len, dtype=torch.long, device=device),
        "role_encoded_id": torch.zeros(B, target_len, dtype=torch.long, device=device),
        "hole_encoded_id": torch.zeros(B, target_len, dtype=torch.long, device=device),
        "x":               torch.zeros(B, target_len,                   device=device),
        "y":               torch.zeros(B, target_len,                   device=device),
        "orientation_sin": torch.zeros(B, target_len,                   device=device),
        "orientation_cos": torch.ones( B, target_len,                   device=device),
        "size":            torch.full( (B, target_len), 3.5,            device=device),
        "padding_mask":    torch.zeros(B, target_len, dtype=torch.bool, device=device),
    }

    type_logits_list:  list[torch.Tensor] = []
    role_logits_list:  list[torch.Tensor] = []
    hole_logits_list:  list[torch.Tensor] = []
    x_pred_list:       list[torch.Tensor] = []
    y_pred_list:       list[torch.Tensor] = []
    ori_sin_pred_list: list[torch.Tensor] = []
    ori_cos_pred_list: list[torch.Tensor] = []
    size_pred_list:    list[torch.Tensor] = []

    for t in range(target_len):
        batch_t = {k: v[:, :t + 1] for k, v in seq.items()}
        dec_out = model.decoder(batch_t, z=z)

        type_logits_list .append(dec_out["type_logits"]         [:, t, :])
        role_logits_list .append(dec_out["role_logits"]         [:, t, :])
        hole_logits_list .append(dec_out["hole_logits"]         [:, t, :])
        x_pred_list      .append(dec_out["x_pred"]              [:, t])
        y_pred_list      .append(dec_out["y_pred"]              [:, t])
        ori_sin_pred_list.append(dec_out["orientation_sin_pred"][:, t])
        ori_cos_pred_list.append(dec_out["orientation_cos_pred"][:, t])
        size_pred_list   .append(dec_out["size_pred"]           [:, t])

        if t + 1 < target_len:
            seq["type_encoded_id"][:, t + 1] = dec_out["type_logits"][:, t, :-1].argmax(-1)
            seq["role_encoded_id"][:, t + 1] = dec_out["role_logits"][:, t, :-1].argmax(-1)
            seq["hole_encoded_id"][:, t + 1] = dec_out["hole_logits"][:, t, :-1].argmax(-1)
            seq["x"]              [:, t + 1] = dec_out["x_pred"]              [:, t] * (dec_cfg.x_max - dec_cfg.x_min) + dec_cfg.x_min
            seq["y"]              [:, t + 1] = dec_out["y_pred"]              [:, t] * (dec_cfg.y_max - dec_cfg.y_min) + dec_cfg.y_min
            seq["orientation_sin"][:, t + 1] = dec_out["orientation_sin_pred"][:, t] * 2.0 - 1.0
            seq["orientation_cos"][:, t + 1] = dec_out["orientation_cos_pred"][:, t] * 2.0 - 1.0
            seq["size"]           [:, t + 1] = dec_out["size_pred"]           [:, t] * 3.0 + 2.0

    return {
        "mu":                       bn_out["mu"],
        "logvar":                   bn_out["logvar"],
        "z":                        z,
        "encoder_route_embedding":  enc_out["route_embedding"],
        "encoder_token_embeddings": enc_out["token_embeddings"],
        "type_logits":              torch.stack(type_logits_list,  dim=1),
        "role_logits":              torch.stack(role_logits_list,  dim=1),
        "hole_logits":              torch.stack(hole_logits_list,  dim=1),
        "x_pred":                   torch.stack(x_pred_list,       dim=1),
        "y_pred":                   torch.stack(y_pred_list,       dim=1),
        "orientation_sin_pred":     torch.stack(ori_sin_pred_list, dim=1),
        "orientation_cos_pred":     torch.stack(ori_cos_pred_list, dim=1),
        "size_pred":                torch.stack(size_pred_list,    dim=1),
    }


def _compute_batch_losses(
    model: RouteConditionalVAE,
    batch_samples: list[Any],
    *,
    device: torch.device,
    eos_ids: DecoderEOSIds,
    kl_beta: float,
    numeric_weight: float,
    ignore_index: int = -100,
    sample_latent: bool = True,
    free_bits: float = 0.0,
    pairwise_weight: float = 0.0,
    move_vector_weight: float = 0.0,
    hole_loss_weight: float = 1.0,
    autoregressive: bool = False,
    ss_ratio: float = 0.0,
    train_mask_rate: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    prepared = prepare_cvae_training_batch(
        batch_samples, eos_ids=eos_ids, device=device, ignore_index=ignore_index
    )
    is_parallel = not getattr(model.decoder, "is_autoregressive", True)
    is_masked_decoder = (not is_parallel) and getattr(model.decoder.cfg, "mask_rate", 0.0) > 0.0

    if autoregressive and not is_parallel and not is_masked_decoder:
        out = _autoregressive_forward(model, prepared, device=device)
    elif ss_ratio > 0.0 and model.training and not is_parallel and not is_masked_decoder:
        # Two-pass scheduled sampling: first pass (eval, no_grad) gets clean predictions;
        # second pass (train) trains on the mixed ground-truth/own-prediction inputs.
        # Not applicable to the parallel or masked decoder.
        dec_cfg = model.decoder.cfg
        model.eval()
        with torch.no_grad():
            first_out = model(
                encoder_batch=prepared["encoder_batch"],
                decoder_batch=prepared["decoder_input_batch"],
                sample_latent=False,  # use posterior mean so predictions and gradient pass share the same z
            )
        model.train()
        mixed_batch = _mix_predictions_into_batch(
            prepared["decoder_input_batch"], first_out, ss_ratio, dec_cfg
        )
        out = model(
            encoder_batch=prepared["encoder_batch"],
            decoder_batch=mixed_batch,
            sample_latent=sample_latent,
        )
    elif is_masked_decoder:
        # Masked bidirectional: pass unshifted target_batch; masking happens inside the decoder.
        # train_mask_rate overrides cfg.mask_rate when the training loop samples dynamically.
        out = model(
            encoder_batch=prepared["encoder_batch"],
            decoder_batch=prepared["target_batch"],
            sample_latent=sample_latent,
            mask_rate=train_mask_rate,
        )
    else:
        out = model(
            encoder_batch=prepared["encoder_batch"],
            decoder_batch=prepared["decoder_input_batch"],
            sample_latent=sample_latent,
        )

    if is_masked_decoder:
        # Losses computed only at randomly masked positions; visible holds are inputs, not targets.
        # When mask_rate=0 (early warmup) no positions are masked → fall back to all non-padded
        # positions so the loss is never degenerate and warmup epochs still train the model.
        is_masked_out = out["is_masked"]          # [B, L]
        target_batch  = prepared["target_batch"]
        padding_mask  = target_batch["padding_mask"].bool()
        if is_masked_out.any():
            loss_pos = is_masked_out & ~padding_mask  # [B, L]: masked & non-padded
        else:
            loss_pos = ~padding_mask                  # fallback: all non-padded positions

        type_tgt = target_batch["type_encoded_id"].long().masked_fill(~loss_pos, ignore_index)
        role_tgt = target_batch["role_encoded_id"].long().masked_fill(~loss_pos, ignore_index)
        hole_tgt = target_batch["hole_encoded_id"].long().masked_fill(~loss_pos, ignore_index)

        categorical_loss = (
            F.cross_entropy(out["type_logits"].reshape(-1, out["type_logits"].shape[-1]),
                            type_tgt.reshape(-1), ignore_index=ignore_index)
            + F.cross_entropy(out["role_logits"].reshape(-1, out["role_logits"].shape[-1]),
                              role_tgt.reshape(-1), ignore_index=ignore_index)
            + hole_loss_weight * F.cross_entropy(
                out["hole_logits"].reshape(-1, out["hole_logits"].shape[-1]),
                hole_tgt.reshape(-1), ignore_index=ignore_index)
        )

        dec_cfg = model.decoder.cfg
        def _norm(v: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
            return ((v.float() - lo) / (hi - lo)).clamp(0.0, 1.0)

        x_tgt    = _norm(target_batch["x"],               dec_cfg.x_min, dec_cfg.x_max)
        y_tgt    = _norm(target_batch["y"],               dec_cfg.y_min, dec_cfg.y_max)
        ori_sin  = _norm(target_batch["orientation_sin"],  -1.0, 1.0)
        ori_cos  = _norm(target_batch["orientation_cos"],  -1.0, 1.0)
        size_tgt = _norm(target_batch["size"],             2.0, 5.0)

        numeric_loss = (
            masked_mse(out["x_pred"],               x_tgt,    loss_pos)
            + masked_mse(out["y_pred"],             y_tgt,    loss_pos)
            + masked_mse(out["orientation_sin_pred"], ori_sin, loss_pos)
            + masked_mse(out["orientation_cos_pred"], ori_cos, loss_pos)
            + masked_mse(out["size_pred"],          size_tgt, loss_pos)
        )
        # Variables for move-vector loss (all non-padded positions, not just masked).
        _mv_x_tgt  = x_tgt
        _mv_y_tgt  = y_tgt
        _mv_valid  = ~padding_mask
    else:
        cat_targets = prepared["categorical_targets"]
        categorical_loss = sum(
            F.cross_entropy(
                out[f"{feat}_logits"].reshape(-1, out[f"{feat}_logits"].shape[-1]),
                cat_targets[f"{feat}_target"].reshape(-1),
                ignore_index=ignore_index,
            )
            for feat in ("type", "role")
        ) + hole_loss_weight * F.cross_entropy(
            out["hole_logits"].reshape(-1, out["hole_logits"].shape[-1]),
            cat_targets["hole_target"].reshape(-1),
            ignore_index=ignore_index,
        )

        num_targets = prepared["numeric_targets"]
        mask = prepared["valid_numeric_mask"]
        numeric_loss = sum(
            masked_mse(out[f"{feat}_pred"], num_targets[f"{feat}_target"], mask)
            for feat in ("x", "y", "orientation_sin", "orientation_cos", "size")
        )
        # Variables for move-vector loss.
        _mv_x_tgt = num_targets["x_target"]
        _mv_y_tgt = num_targets["y_target"]
        _mv_valid  = mask

    # kl_unified is a single term: add to total with weight 1.0 — kl_beta and free-bits are baked in.
    # kl_raw is the unweighted KL, used only for logging (kl=X(+Y) diagnostic).
    kl_unified, kl_raw = kl_divergence_loss(
        out["mu"], out["logvar"], kl_beta=kl_beta, reduction="mean", free_bits=free_bits
    )
    total = categorical_loss + numeric_weight * numeric_loss + kl_unified

    # Pairwise distance loss: MSE on L2 distances between all valid hold pairs.
    # x/y targets are normalised to [0, 1] (board span), so pairwise distances
    # lie in [0, √2].  Dividing by √2 maps to [0, 1], keeping scale comparable
    # to per-token numeric_loss.  Only upper-triangle pairs are used to avoid
    # double-counting; padded / EOS tokens are excluded via valid_numeric_mask.
    pairwise_loss = total.new_zeros(())
    if pairwise_weight > 0.0:
        _SQRT2 = 2.0 ** 0.5
        if is_masked_decoder:
            # Pairwise over masked positions only (visible holds have trivially accurate x/y).
            x_pred_pw = out["x_pred"]   # [B, L]
            y_pred_pw = out["y_pred"]
            L = x_pred_pw.shape[1]
            triu = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x_pred_pw.device), diagonal=1)
            pair_mask = loss_pos.unsqueeze(2) & loss_pos.unsqueeze(1) & triu.unsqueeze(0)
            dx_pred = x_pred_pw.unsqueeze(2) - x_pred_pw.unsqueeze(1)
            dy_pred = y_pred_pw.unsqueeze(2) - y_pred_pw.unsqueeze(1)
            d_pred  = torch.sqrt(dx_pred ** 2 + dy_pred ** 2 + 1e-8)
            dx_true = x_tgt.unsqueeze(2) - x_tgt.unsqueeze(1)
            dy_true = y_tgt.unsqueeze(2) - y_tgt.unsqueeze(1)
            d_true  = torch.sqrt(dx_true ** 2 + dy_true ** 2 + 1e-8)
        else:
            x_pred_pw = out["x_pred"]                # [B, L+1]
            y_pred_pw = out["y_pred"]                # [B, L+1]
            x_true_pw = num_targets["x_target"]      # [B, L+1]
            y_true_pw = num_targets["y_target"]      # [B, L+1]
            dx_pred = x_pred_pw.unsqueeze(2) - x_pred_pw.unsqueeze(1)
            dy_pred = y_pred_pw.unsqueeze(2) - y_pred_pw.unsqueeze(1)
            d_pred  = torch.sqrt(dx_pred ** 2 + dy_pred ** 2 + 1e-8)
            dx_true = x_true_pw.unsqueeze(2) - x_true_pw.unsqueeze(1)
            dy_true = y_true_pw.unsqueeze(2) - y_true_pw.unsqueeze(1)
            d_true  = torch.sqrt(dx_true ** 2 + dy_true ** 2 + 1e-8)
            Lp1 = x_pred_pw.shape[1]
            triu = torch.triu(
                torch.ones(Lp1, Lp1, dtype=torch.bool, device=x_pred_pw.device), diagonal=1,
            )
            pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & triu.unsqueeze(0)
        pairwise_loss = masked_mse(d_pred / _SQRT2, d_true / _SQRT2, pair_mask)
        total = total + numeric_weight * pairwise_weight * pairwise_loss

    # Move-vector loss: MSE on directed Δx/Δy between consecutive holds.
    # Captures directional shape (step_x_var, move_size) that pairwise distance loss misses.
    # Scaled identically to pairwise: numeric_weight * move_vector_weight * loss.
    mv_loss = total.new_zeros(())
    if move_vector_weight > 0.0:
        mv_loss = _compute_move_vector_loss(
            out["x_pred"], out["y_pred"],
            _mv_x_tgt, _mv_y_tgt,
            _mv_valid,
        )
        total = total + numeric_weight * move_vector_weight * mv_loss

    stats = torch.stack([
        total.detach(), categorical_loss.detach(), numeric_loss.detach(),
        kl_raw.detach(), pairwise_loss.detach(), mv_loss.detach(),
    ])
    return total, stats


def _run_epoch(
    model: RouteConditionalVAE,
    samples: list[Any],
    *,
    optimizer: AdamW | None,
    device: torch.device,
    eos_ids: DecoderEOSIds,
    batch_size: int,
    kl_beta: float,
    numeric_weight: float,
    grad_clip_norm: float,
    sample_latent: bool,
    free_bits: float = 0.0,
    pairwise_weight: float = 0.0,
    move_vector_weight: float = 0.0,
    hole_loss_weight: float = 1.0,
    autoregressive: bool = False,
    ss_ratio: float = 0.0,
    mask_rate_max: float | None = None,
    mask_rate_min: float = 0.0,
) -> EpochMetrics:
    """Run one epoch.

    mask_rate_max: when not None, sample mask_rate ~ Uniform[mask_rate_min, mask_rate_max)
    for each training batch.  None means use the decoder's cfg.mask_rate unchanged
    (val/test, or fixed-rate training).

    mask_rate_min: lower bound for the sampled training mask rate.  Default 0.0 (original
    behaviour).  Raising this (e.g. to 0.5) removes easy low-masking batches where the
    decoder can ignore z entirely and reconstruct from dense visible-hold context.
    Val/test always use cfg.mask_rate regardless of this value.
    """
    is_train = optimizer is not None
    model.train(is_train)

    totals = torch.zeros(6, device=device)
    batches = 0

    for batch_samples in iter_minibatches(samples, batch_size, shuffle=is_train):
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        # Sample a fresh mask rate for this batch when dynamic masking is active.
        if mask_rate_max is not None:
            lo = min(mask_rate_min, mask_rate_max)  # guard against lo > hi edge case
            batch_mask_rate: float | None = random.uniform(lo, mask_rate_max)
        else:
            batch_mask_rate = None  # use decoder's cfg.mask_rate

        with torch.set_grad_enabled(is_train):
            loss, stats = _compute_batch_losses(
                model, batch_samples,
                device=device, eos_ids=eos_ids,
                kl_beta=kl_beta, numeric_weight=numeric_weight,
                sample_latent=sample_latent,
                free_bits=free_bits,
                pairwise_weight=pairwise_weight,
                move_vector_weight=move_vector_weight,
                hole_loss_weight=hole_loss_weight,
                autoregressive=autoregressive,
                ss_ratio=ss_ratio,
                train_mask_rate=batch_mask_rate,
            )
            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        totals += stats
        batches += 1

    if batches == 0:
        return EpochMetrics(0.0, 0.0, 0.0, 0.0, 0)
    total, categorical, numeric, kl_raw, pairwise, move_vector = (totals / batches).tolist()
    return EpochMetrics(
        total_loss=total,
        categorical_loss=categorical,
        numeric_loss=numeric,
        kl_raw=kl_raw,
        num_batches=batches,
        pairwise_loss=pairwise,
        move_vector_loss=move_vector,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a route CVAE from TOML settings.", allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/train_route_cvae.toml",
                        help="Path to the training TOML preset.")
    config_path = parser.parse_args().config
    try:
        args = load_training_config(config_path)
        device = select_device(args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.kl_warmup_epochs is None:
        args.kl_warmup_epochs = max(1, math.ceil(0.40 * args.epochs))
    if args.kl_warmup_epochs < 0:
        raise ValueError("kl_warmup_epochs must be >= 0")
    if args.ss_warmup_epochs is None:
        args.ss_warmup_epochs = args.kl_warmup_epochs
    if args.ss_warmup_epochs < 0:
        raise ValueError("ss_warmup_epochs must be >= 0")
    if args.early_stop_delta is not None and args.early_stop_delta < 0:
        raise ValueError("early_stop_delta must be >= 0")
    if args.early_stop_patience < 1:
        raise ValueError("early_stop_patience must be >= 1")
    if args.early_stop_on_plateau and args.early_stop_delta is None:
        raise ValueError("early_stop_on_plateau requires early_stop_delta")

    run_started = perf_counter()
    torch.manual_seed(args.seed)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device).upper()
    cuda_version = f", CUDA {torch.version.cuda}" if device.type == "cuda" else ""
    _log(f"Route VAE training\nConfig      {config_path}\nDevice      {hardware} (PyTorch {torch.__version__}{cuda_version})")

    samples, vocabs = _load_or_build_samples_and_vocabs(args)
    train_samples, val_samples, test_samples = split_route_samples(
        samples, train_ratio=0.8, val_ratio=0.1, seed=args.seed
    )

    shape_desc_dim = 9
    if args.encoder_use_cls_token or args.mlp_encoder:
        shape_desc_dim = int(samples[0].tokens["shape_desc"].shape[0])

    model, eos_ids = _build_model(
        vocabs, device,
        latent_dim=args.latent_dim,
        encoder_d_model=args.encoder_d_model,
        encoder_nhead=args.encoder_nhead,
        encoder_num_layers=args.encoder_num_layers,
        encoder_dim_feedforward=args.encoder_dim_feedforward,
        decoder_d_model=args.decoder_d_model,
        decoder_num_layers=args.decoder_num_layers,
        decoder_dim_feedforward=args.decoder_dim_feedforward,
        use_absolute_pos=args.use_absolute_pos,
        use_type_feature=args.use_type_feature,
        use_cls_token=args.encoder_use_cls_token,
        shape_desc_dim=shape_desc_dim,
        use_mlp_encoder=args.mlp_encoder,
        decoder_token_dropout=args.decoder_token_dropout,
        decoder_mask_rate=args.decoder_mask_rate,
        use_parallel_decoder=args.parallel_decoder,
    )

    max_seq_len = model.decoder.cfg.max_seq_len
    skipped = []
    for split_name, split_samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        filtered, n_skipped = filter_samples_by_decoder_max_len(split_samples, max_seq_len=max_seq_len)
        if split_name == "train":
            train_samples = filtered
        elif split_name == "val":
            val_samples = filtered
        else:
            test_samples = filtered
        skipped.append((split_name, n_skipped))

    total_skipped = sum(n for _, n in skipped)
    if total_skipped:
        detail = " ".join(f"{name}={n}" for name, n in skipped)
        _log(f"Dataset     Skipped {total_skipped:,} routes exceeding {max_seq_len - 1} holds ({detail})")
    _log(f"Split       {len(train_samples):,} train, {len(val_samples):,} validation, {len(test_samples):,} test")
    if not train_samples:
        raise ValueError("No training samples remain after max_seq_len filtering.")

    fused = device.type == "cuda"
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=fused)

    best_val = math.inf
    start_epoch = 1
    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume or args.transfer_encoder_only:
        resume_path = Path(args.resume_path) if args.resume_path else checkpoint_path
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        # strict=False when freeze_encoder or transfer_encoder_only: encoder/bottleneck
        # keys load normally; decoder keys absent from the checkpoint (new architecture)
        # are skipped and left at their random init.  Unexpected keys (old decoder
        # architecture, e.g. parallel → transformer) are also ignored.
        partial_load = args.freeze_encoder or args.transfer_encoder_only
        missing, unexpected = model.load_state_dict(resume_ckpt["model_state_dict"], strict=not partial_load)
        if partial_load and (missing or unexpected):
            _log(f"  Partial load: {len(missing)} missing decoder keys (random init), {len(unexpected)} unexpected (ignored)")
        # Optimizer state only carries over for a full resume — partial loads start a
        # fresh decoder (and possibly a different architecture), so prior Adam momentum
        # would be meaningless / shape-mismatched.
        if not partial_load and "optimizer_state_dict" in resume_ckpt:
            optimizer_state = resume_ckpt["optimizer_state_dict"]
            for group in optimizer_state["param_groups"]:
                group["fused"] = fused
                if fused:
                    group["foreach"] = False
            optimizer.load_state_dict(optimizer_state)
        # Partial loads (fresh decoder): epoch counter restarts from 1.
        # Regular resume: continue from where the checkpoint left off.
        start_epoch = 1 if partial_load else int(resume_ckpt.get("epoch", 0)) + 1
        best_val = float(resume_ckpt.get("best_val", math.inf))
        if args.reset_best_val or partial_load:
            best_val = math.inf
            _log(f"Resume      Loaded {resume_path} | next epoch {start_epoch} | reset best validation loss")
        else:
            _log(f"Resume      Loaded {resume_path} | next epoch {start_epoch} | best validation loss {best_val:.4f}")

    # Freeze encoder + bottleneck: only the decoder is trained.
    # Must come after resume so encoder weights are loaded before being frozen.
    # Rebuilds optimizer so frozen params never receive gradient updates or
    # accumulate Adam momentum — cleaner than keeping them in the optimizer.
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for p in model.bottleneck.parameters():
            p.requires_grad_(False)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=fused)
        n_frozen = sum(p.numel() for p in model.encoder.parameters()) + \
                   sum(p.numel() for p in model.bottleneck.parameters())
        n_trainable = sum(p.numel() for p in trainable_params)
        _log(f"Encoder + bottleneck frozen ({n_frozen:,} params). Decoder only: {n_trainable:,} trainable params.")

    # When kl_warmup_epochs > 0 the best-of-warmup model is essentially a kl_beta≈0
    # autoencoder whose total loss will always beat any post-warmup model.  Track
    # warmup completion so we reset best_val at the boundary and only save checkpoints
    # from the post-warmup regime.  If resuming past the boundary, treat as complete
    # immediately so best_val from the checkpoint carries over normally.
    warmup_completed: bool = (
        (args.kl_warmup_epochs <= 0 and args.kl_warmup_offset <= 0)
        or start_epoch > args.kl_warmup_offset + args.kl_warmup_epochs
    )

    # Self-attention freeze: disabled by default (freeze_self_attn_epochs=0).
    # When enabled, self-attention weights start frozen so the decoder cannot
    # aggregate visible-hold context, forcing early z utilisation.  After the
    # freeze period the weights unfreeze and the decoder learns to complement z.
    # The optimizer already holds all parameters; frozen ones are simply skipped
    # (grad=None) until unfrozen, after which Adam accumulates moments normally.
    # NOTE: must come after resume so start_epoch reflects any loaded checkpoint.
    freeze_sa_epochs = args.freeze_self_attn_epochs
    if freeze_sa_epochs > 0:
        if start_epoch <= freeze_sa_epochs:
            n = _set_decoder_self_attn_frozen(model, frozen=True)
            if n > 0:
                _log(f"Self-attention frozen ({n:,} params) for epochs 1–{freeze_sa_epochs}.")
            else:
                _log("Warning: --freeze-self-attn-epochs set but decoder has no self-attention to freeze.")
        else:
            # Explicitly unfreeze in case the checkpoint was saved while SA was still frozen
            # (e.g. freeze_sa_epochs was lowered between runs).
            n = _set_decoder_self_attn_frozen(model, frozen=False)
            _log(f"Resuming past freeze period (epoch {start_epoch} > {freeze_sa_epochs}); self-attention unfrozen ({n:,} params).")

    epoch_history: list[int] = []
    train_total_history: list[float] = []
    val_total_history: list[float] = []
    train_recon_history: list[float] = []
    val_recon_history: list[float] = []
    train_kl_history: list[float] = []
    val_kl_history: list[float] = []
    early_stop_stable_epochs = 0
    plateau_reference = best_val
    plateau_reference_epoch = start_epoch - 1

    optimizer_name = "fused AdamW" if optimizer.param_groups[0].get("fused") else "AdamW"
    _log(
        f"Training    Epochs {start_epoch}–{args.epochs} | {optimizer_name} | "
        f"learning rate {optimizer.param_groups[0]['lr']:g} | "
        f"batch size {args.batch_size} (train), {args.val_batch_size} (evaluation)"
    )
    _log(
        f"Objective   KL beta target {args.kl_beta:g}, free bits {args.free_bits:g} per dimension | "
        f"weights {args.numeric_weight:g} numeric, {args.hole_loss_weight:g} hole ID, "
        f"{args.pairwise_weight:g} pairwise, {args.move_vector_weight:g} move vector"
    )
    if args.early_stop_on_plateau:
        _log(
            f"Early stop  Validation loss must improve by {args.early_stop_delta:g} "
            f"within {args.early_stop_patience} epochs after KL warmup"
        )
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = perf_counter()
        if freeze_sa_epochs > 0 and epoch == freeze_sa_epochs + 1:
            n = _set_decoder_self_attn_frozen(model, frozen=False)
            if n > 0:
                _log(f"Epoch {epoch:03d}: self-attention unfrozen ({n:,} params).")

        kl_beta = _compute_kl_beta(
            epoch=epoch, target_kl_beta=args.kl_beta, kl_warmup_epochs=args.kl_warmup_epochs,
            kl_warmup_offset=args.kl_warmup_offset,
            kl_cycle_epochs=args.kl_cycle_epochs, kl_cycle_ratio=args.kl_cycle_ratio,
        )
        ss_ratio = _compute_ss_ratio(
            epoch=epoch,
            target_ss_ratio=args.scheduled_sampling_ratio,
            ss_warmup_epochs=args.ss_warmup_epochs,
        )
        # Dynamic masking: sample mask_rate ~ Uniform[0, mask_max) per training batch.
        # mask_max ramps from 0 → 1 over mask_warmup_epochs.  None = use cfg.mask_rate fixed.
        is_masked_decoder = args.decoder_mask_rate > 0.0
        train_mask_max = (
            _compute_mask_max(epoch=epoch, warmup_epochs=args.mask_warmup_epochs)
            if is_masked_decoder and args.mask_warmup_epochs > 0
            else None
        )
        train_m = _run_epoch(
            model, train_samples,
            optimizer=optimizer, device=device, eos_ids=eos_ids,
            batch_size=args.batch_size, kl_beta=kl_beta,
            numeric_weight=args.numeric_weight, grad_clip_norm=args.grad_clip_norm,
            sample_latent=True,
            free_bits=args.free_bits,
            pairwise_weight=args.pairwise_weight,
            move_vector_weight=args.move_vector_weight,
            hole_loss_weight=args.hole_loss_weight,
            ss_ratio=ss_ratio,
            mask_rate_max=train_mask_max,
            mask_rate_min=args.mask_rate_min,
        )
        with torch.no_grad():
            val_m = _run_epoch(
                model, val_samples,
                optimizer=None, device=device, eos_ids=eos_ids,
                batch_size=args.val_batch_size, kl_beta=kl_beta,
                numeric_weight=args.numeric_weight, grad_clip_norm=args.grad_clip_norm,
                sample_latent=False,
                free_bits=args.free_bits,
                pairwise_weight=args.pairwise_weight,
                move_vector_weight=args.move_vector_weight,
                hole_loss_weight=args.hole_loss_weight,
                autoregressive=False,  # teacher-forced: stable criterion for checkpoint selection
                # mask_rate_max=None: val always uses the fixed cfg.mask_rate for a consistent metric
            )

        train_losses = _loss_components(train_m, args)
        val_losses = _loss_components(val_m, args)
        schedule = f"KL beta {kl_beta:g}"
        if args.scheduled_sampling_ratio > 0:
            schedule += f" | scheduled sampling {ss_ratio:.1%}"
        if train_mask_max is not None:
            min_mask_rate = min(args.mask_rate_min, train_mask_max)
            schedule += f" | training mask rate {min_mask_rate:.0%}–{train_mask_max:.0%}"
        _log(
            f"\nEpoch {epoch}/{args.epochs} | {perf_counter() - epoch_started:.1f}s | {schedule}\n"
            f"  Train       {_format_losses(train_losses)}\n"
            f"  Validation  {_format_losses(val_losses)}"
        )

        epoch_history.append(epoch)
        train_total_history.append(train_m.total_loss)
        val_total_history.append(val_m.total_loss)
        train_recon_history.append(train_losses["reconstruction"])
        val_recon_history.append(val_losses["reconstruction"])
        train_kl_history.append(train_losses["weighted KL"])
        val_kl_history.append(val_losses["weighted KL"])

        # Only save checkpoints after KL warmup completes.  Reset best_val at the boundary
        # so post-warmup epochs compete on their own terms (not against the near-zero-KL
        # autoencoder loss from early warmup epochs).
        is_post_warmup = (
            (args.kl_warmup_epochs <= 0 and args.kl_warmup_offset <= 0)
            or epoch > args.kl_warmup_offset + args.kl_warmup_epochs
        )
        if is_post_warmup and not warmup_completed:
            warmup_completed = True
            best_val = math.inf
            plateau_reference = math.inf
            _log("  Checkpoint  KL warmup complete. Tracking best validation loss.")

        if is_post_warmup and val_m.total_loss < best_val:
            best_val = val_m.total_loss
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val": best_val,
                "args": vars(args),
                # Vocabs embedded so downstream scripts (routes_cluster.py) can
                # rebuild the exact training-time model architecture without needing
                # the preprocessed cache or local DB.  build_model_from_checkpoint
                # prefers these over runtime-supplied vocabs when present.
                "vocabs": vocabs,
            }
            torch.save(checkpoint, checkpoint_path)
            _log(f"  Checkpoint  Saved new best validation loss {best_val:.4f}")
            _save_loss_curve(
                epochs=epoch_history,
                train_total=train_total_history,
                val_total=val_total_history,
                train_recon=train_recon_history,
                val_recon=val_recon_history,
                train_kl=train_kl_history,
                val_kl=val_kl_history,
                output_path=Path(args.loss_plot_path),
            )

        if args.early_stop_on_plateau and args.early_stop_delta is not None and is_post_warmup:
            if math.isinf(plateau_reference) or (
                best_val < plateau_reference and plateau_reference - best_val >= args.early_stop_delta
            ):
                plateau_reference = best_val
                plateau_reference_epoch = epoch
            elif epoch - plateau_reference_epoch >= args.early_stop_patience:
                _log(
                    f"  Early stop  Best validation loss improved by "
                    f"{plateau_reference - best_val:.4f} over {args.early_stop_patience} epochs "
                    f"(required {args.early_stop_delta:g})."
                )
                break
        elif not args.early_stop_on_plateau and args.early_stop_delta is not None and len(val_total_history) >= 2:
            val_delta = abs(val_total_history[-1] - val_total_history[-2])
            if val_delta < args.early_stop_delta:
                early_stop_stable_epochs += 1
                _log(
                    f"  Early stop  Validation loss changed by {val_delta:.6g} "
                    f"(threshold {args.early_stop_delta:g}, "
                    f"patience {early_stop_stable_epochs}/{args.early_stop_patience})"
                )
                if early_stop_stable_epochs >= args.early_stop_patience:
                    _log(
                        f"  Early stop  Stopped after {args.early_stop_patience} consecutive stable epochs."
                    )
                    break
            else:
                early_stop_stable_epochs = 0

    _save_loss_curve(
        epochs=epoch_history,
        train_total=train_total_history,
        val_total=val_total_history,
        train_recon=train_recon_history,
        val_recon=val_recon_history,
        train_kl=train_kl_history,
        val_kl=val_kl_history,
        output_path=Path(args.loss_plot_path),
    )

    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    is_parallel = not getattr(model.decoder, "is_autoregressive", True)
    is_masked = not is_parallel and getattr(model.decoder.cfg, "mask_rate", 0.0) > 0.0
    evaluation_mode = "parallel reconstruction" if is_parallel else (
        "masked reconstruction" if is_masked else "teacher-forced reconstruction"
    )
    checkpoint_epoch = best_ckpt.get("epoch", "unknown")
    checkpoint_val = best_ckpt.get("best_val", best_val)
    _log(f"\nHeld-out test | best checkpoint from epoch {checkpoint_epoch} | validation loss {checkpoint_val:.4f}")
    with torch.no_grad():
        test_m = _run_epoch(
            model, test_samples,
            optimizer=None, device=device, eos_ids=eos_ids,
            batch_size=args.val_batch_size, kl_beta=args.kl_beta,
            numeric_weight=args.numeric_weight, grad_clip_norm=args.grad_clip_norm,
            sample_latent=False,
            free_bits=args.free_bits,
            pairwise_weight=args.pairwise_weight,
            move_vector_weight=args.move_vector_weight,
            hole_loss_weight=args.hole_loss_weight,
            autoregressive=False,
        )
    _log(f"  {evaluation_mode.capitalize()} | {_format_losses(_loss_components(test_m, args))}")

    if not is_parallel and not is_masked:
        with torch.no_grad():
            ar_test_m = _run_epoch(
                model, test_samples,
                optimizer=None, device=device, eos_ids=eos_ids,
                batch_size=args.val_batch_size, kl_beta=args.kl_beta,
                numeric_weight=args.numeric_weight, grad_clip_norm=args.grad_clip_norm,
                sample_latent=False,
                free_bits=args.free_bits,
                pairwise_weight=args.pairwise_weight,
                hole_loss_weight=args.hole_loss_weight,
                autoregressive=True,  # true AR generation
            )
        generation_losses = _loss_components(ar_test_m, args, include_auxiliary=False)
        _log(f"  Autoregressive generation | {_format_losses(generation_losses)}")

    _log(
        f"\nRun complete in {perf_counter() - run_started:.1f}s\n"
        f"Checkpoint  {checkpoint_path}\n"
        f"Loss curve  {args.loss_plot_path}"
    )


if __name__ == "__main__":
    main()
