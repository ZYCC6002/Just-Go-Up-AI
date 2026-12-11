from __future__ import annotations

from typing import Any

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Sinusoidal embedding for scalar coordinates
# ---------------------------------------------------------------------------

class ScalarSinusoidalEmbedding(nn.Module):
    """Sinusoidal embedding for scalar coordinates (e.g. x/y board coordinates)."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError("Sinusoidal embedding dimension must be even.")
        self.embed_dim = embed_dim

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            values: Tensor of shape [B, L] or [N] with scalar coordinates in [0, 1].

        Returns:
            Tensor of shape [B, L, embed_dim] (or [N, embed_dim] for 1D input).
        """
        device = values.device
        dtype = values.dtype
        if values.dim() not in (1, 2):
            raise ValueError("values must have shape [B, L] or [N].")

        values_f = values.to(torch.float32)
        half_dim = self.embed_dim // 2
        exponents = torch.arange(half_dim, device=device, dtype=torch.float32)
        denom = torch.pow(10000.0, 2 * exponents / self.embed_dim)

        angles = values_f.unsqueeze(-1) / denom
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        emb = torch.stack((sin, cos), dim=-1).reshape(*sin.shape[:-1], self.embed_dim)
        return emb.to(dtype=dtype)


# ---------------------------------------------------------------------------
# Normalization helpers (module-level, used by both encoder and decoder)
# ---------------------------------------------------------------------------

def normalize_minmax(values: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
    denom = max(vmax - vmin, 1e-6)
    return ((values.to(torch.float32) - vmin) / denom).clamp(0.0, 1.0)


def normalize_depth(depth: torch.Tensor) -> torch.Tensor:
    # depth range: [0, 3]
    return (depth.to(torch.float32) / 3.0).clamp(0.0, 1.0)


def normalize_size(size: torch.Tensor) -> torch.Tensor:
    # size range: [2, 5]
    return ((size.to(torch.float32) - 2.0) / 3.0).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Hold token embedder (shared between encoder and decoder)
# ---------------------------------------------------------------------------

class HoldTokenEmbedder(nn.Module):
    """Embeds all per-hold features into a d_model token.

    Both encoder and decoder use per-hold feature embeddings.
    Accepts any config object that provides the expected attribute names.

    Feature set (current config):
    - type_encoded_id (optional, use_type_feature)
    - role_encoded_id, hole_encoded_id
    - x, y sinusoidal (optional, use_absolute_pos)
    - depth (optional, use_depth — encoder only)
    - orientation_sin, orientation_cos, size
    """

    def __init__(self, cfg: Any, *, use_depth: bool = True) -> None:
        super().__init__()
        self.x_min: float = cfg.x_min
        self.x_max: float = cfg.x_max
        self.y_min: float = cfg.y_min
        self.y_max: float = cfg.y_max

        use_abs = getattr(cfg, "use_absolute_pos", True)
        use_type = getattr(cfg, "use_type_feature", True)

        # Categorical embeddings
        if use_type:
            self.type_embedding: nn.Embedding | None = nn.Embedding(cfg.type_vocab_size, cfg.type_embed_dim)
            self._type_dim = cfg.type_embed_dim
        else:
            self.type_embedding = None
            self._type_dim = 0

        self.role_embedding = nn.Embedding(cfg.role_vocab_size, cfg.role_embed_dim)
        self.hole_embedding = nn.Embedding(cfg.hole_id_vocab_size, cfg.hole_id_embed_dim)

        # Sinusoidal positional embeddings for x/y (absolute board coordinates)
        if use_abs:
            self.x_embedding: ScalarSinusoidalEmbedding | None = ScalarSinusoidalEmbedding(cfg.x_embed_dim)
            self.y_embedding: ScalarSinusoidalEmbedding | None = ScalarSinusoidalEmbedding(cfg.y_embed_dim)
            self._xy_dim = cfg.x_embed_dim + cfg.y_embed_dim
        else:
            self.x_embedding = None
            self.y_embedding = None
            self._xy_dim = 0

        # Depth (encoder only — not reconstructed by decoder)
        if use_depth:
            self.depth_projection: nn.Linear | None = nn.Linear(1, cfg.depth_embed_dim)
            self._depth_dim = cfg.depth_embed_dim
        else:
            self.depth_projection = None
            self._depth_dim = 0

        self.orientation_sin_projection = nn.Linear(1, cfg.orientation_sin_embed_dim)
        self.orientation_cos_projection = nn.Linear(1, cfg.orientation_cos_embed_dim)
        self.size_projection = nn.Linear(1, cfg.size_embed_dim)

        token_input_dim = (
            self._type_dim      # 0 if use_type_feature=False
            + cfg.role_embed_dim
            + cfg.hole_id_embed_dim
            + self._xy_dim      # 0 if use_absolute_pos=False
            + self._depth_dim   # 0 if use_depth=False
            + cfg.orientation_sin_embed_dim
            + cfg.orientation_cos_embed_dim
            + cfg.size_embed_dim
        )
        self.token_projection = nn.Sequential(
            nn.Linear(token_input_dim, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps),
            nn.Dropout(cfg.dropout),
        )

    def embed(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Embed a batch of hold tokens to [B, L, d_model]."""
        role_emb = self.role_embedding(batch["role_encoded_id"])
        hole_emb = self.hole_embedding(batch["hole_encoded_id"])

        orientation_sin_emb = self.orientation_sin_projection(
            batch["orientation_sin"].to(torch.float32).unsqueeze(-1)
        )
        orientation_cos_emb = self.orientation_cos_projection(
            batch["orientation_cos"].to(torch.float32).unsqueeze(-1)
        )
        size_emb = self.size_projection(normalize_size(batch["size"]).unsqueeze(-1))

        parts: list[torch.Tensor] = []

        if self.type_embedding is not None:
            parts.append(self.type_embedding(batch["type_encoded_id"]))

        parts.extend([role_emb, hole_emb])

        if self.x_embedding is not None:
            parts.append(self.x_embedding(normalize_minmax(batch["x"], self.x_min, self.x_max)))
            parts.append(self.y_embedding(normalize_minmax(batch["y"], self.y_min, self.y_max)))

        if self.depth_projection is not None:
            parts.append(self.depth_projection(normalize_depth(batch["depth"]).unsqueeze(-1)))

        parts.extend([orientation_sin_emb, orientation_cos_emb, size_emb])

        token_concat = torch.cat(parts, dim=-1)
        return self.token_projection(token_concat)


# ---------------------------------------------------------------------------
# Runtime utilities
# ---------------------------------------------------------------------------

def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(requested)
    except RuntimeError as exc:
        raise ValueError(f"Invalid device {requested!r}. Use auto, cpu, mps, cuda, or cuda:N.") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"CUDA was requested but PyTorch {torch.__version__} "
                f"(CUDA build: {torch.version.cuda}) cannot see an NVIDIA GPU. "
                "Check nvidia-smi in the environment running this script."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is out of range for the visible GPUs.")
        return device
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable.")
    if device.type in {"cpu", "mps"} and device.index is None:
        return device
    raise ValueError(f"Invalid device {requested!r}. Use auto, cpu, mps, cuda, or cuda:N.")


def iter_minibatches(items: list[Any], batch_size: int, *, shuffle: bool = False):
    import random
    indices = list(range(len(items)))
    if shuffle:
        random.shuffle(indices)
    for i in range(0, len(indices), batch_size):
        yield [items[j] for j in indices[i:i + batch_size]]


def filter_samples_by_decoder_max_len(
    samples: list[Any], *, max_seq_len: int
) -> tuple[list[Any], int]:
    """Drop samples whose token length exceeds the decoder's max target length.

    Decoder input length = target length + 1 (BOS), so valid target len <= max_seq_len - 1.
    """
    max_target_len = max_seq_len - 1
    kept: list[Any] = []
    skipped = 0
    for sample in samples:
        token_len = int(sample.tokens["type_encoded_id"].shape[0])
        if token_len <= max_target_len:
            kept.append(sample)
        else:
            skipped += 1
    return kept, skipped


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model_from_checkpoint(
    checkpoint_path: Any,
    vocabs: Any,
    device: torch.device,
    *,
    latent_dim_override: int | None = None,
) -> tuple[Any, Any]:  # (RouteConditionalVAE, DecoderEOSIds)
    """Build and load a RouteConditionalVAE from a saved checkpoint.

    Reads encoder/decoder hyperparameters from the checkpoint's saved args,
    reconstructs the model architecture, loads weights, and returns eval mode model.

    Vocab priority (highest to lowest):
      1. Checkpoint-embedded vocabs (``ckpt["vocabs"]``) — present in checkpoints
         saved after the vocabs-in-checkpoint change.  These are the exact vocabs
         used during training, so the model architecture always matches the weights.
      2. Runtime ``vocabs`` argument — used for old checkpoints that predate the
         embedded-vocabs change, and during training itself (before the first save).
    """
    from .route_vae_bottleneck import (
        RouteConditionalVAE,
        RouteVAEBottleneck,
        RouteVAEBottleneckConfig,
    )
    from .route_vae_decoder import RouteTransformerDecoder, RouteVAEDecoderConfig
    from .route_vae_encoder import RouteTransformerEncoder
    from .route_vae_mlp_encoder import RouteMlpEncoder, RouteMlpEncoderConfig
    from .route_vae_parallel_decoder import (
        RouteParallelDecoder,
        RouteVAEParallelDecoderConfig,
    )
    from .training_utils import DecoderEOSIds

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_args: dict[str, Any] = dict(ckpt.get("args", {}))

    # Prefer vocabs embedded in the checkpoint so the model architecture always
    # matches the saved weights, regardless of what the local DB produces.
    ckpt_vocabs = ckpt.get("vocabs")
    effective_vocabs = ckpt_vocabs if ckpt_vocabs is not None else vocabs
    if ckpt_vocabs is not None and ckpt_vocabs is not vocabs:
        print("build_model_from_checkpoint: using checkpoint-embedded vocabs.")

    use_mlp_encoder = bool(ckpt_args.get("mlp_encoder", False))
    encoder_d_model = int(ckpt_args.get("encoder_d_model", 256))

    if use_mlp_encoder:
        shape_desc_dim = int(ckpt_args.get("shape_desc_dim", 9))
        mlp_enc_cfg = RouteMlpEncoderConfig(
            shape_desc_dim=shape_desc_dim,
            d_model=encoder_d_model,
            num_layers=int(ckpt_args.get("encoder_num_layers", 3)),
        )
        encoder: RouteTransformerEncoder | RouteMlpEncoder = RouteMlpEncoder(mlp_enc_cfg)
        enc_d_model = encoder_d_model
        # Still need vocab sizes for the decoder; use a throw-away config.
        _vcfg = effective_vocabs.to_transformer_config(
            d_model=encoder_d_model, nhead=8, num_layers=1, dim_feedforward=256
        )
        type_vocab_size    = _vcfg.type_vocab_size
        role_vocab_size    = _vcfg.role_vocab_size
        hole_id_vocab_size = _vcfg.hole_id_vocab_size
        x_min, x_max = _vcfg.x_min, _vcfg.x_max
        y_min, y_max = _vcfg.y_min, _vcfg.y_max
        use_absolute_pos = bool(ckpt_args.get("use_absolute_pos", True))
        use_type_feature = bool(ckpt_args.get("use_type_feature", True))
    else:
        enc_cfg = effective_vocabs.to_transformer_config(
            d_model=encoder_d_model,
            nhead=int(ckpt_args.get("encoder_nhead", 8)),
            num_layers=int(ckpt_args.get("encoder_num_layers", 6)),
            dim_feedforward=int(ckpt_args.get("encoder_dim_feedforward", 1024)),
        )
        enc_cfg.use_absolute_pos = bool(ckpt_args.get("use_absolute_pos", True))
        enc_cfg.use_type_feature = bool(ckpt_args.get("use_type_feature", True))
        enc_cfg.use_cls_token = bool(ckpt_args.get("encoder_use_cls_token", False))
        if enc_cfg.use_cls_token:
            enc_cfg.shape_desc_dim = int(ckpt_args.get("shape_desc_dim", 9))
        encoder = RouteTransformerEncoder(enc_cfg)
        enc_d_model        = enc_cfg.d_model
        type_vocab_size    = enc_cfg.type_vocab_size
        role_vocab_size    = enc_cfg.role_vocab_size
        hole_id_vocab_size = enc_cfg.hole_id_vocab_size
        x_min, x_max = enc_cfg.x_min, enc_cfg.x_max
        y_min, y_max = enc_cfg.y_min, enc_cfg.y_max
        use_absolute_pos = enc_cfg.use_absolute_pos
        use_type_feature = enc_cfg.use_type_feature

    latent_dim = int(
        latent_dim_override if latent_dim_override is not None
        else ckpt_args.get("latent_dim", 32)
    )
    bottleneck_cfg = RouteVAEBottleneckConfig(
        encoder_embedding_dim=enc_d_model,
        latent_dim=latent_dim,
        hidden_dim=int(ckpt_args.get("encoder_d_model", enc_cfg.d_model)),
    )

    use_parallel = bool(ckpt_args.get("parallel_decoder", False))
    # Back-compat: old checkpoints may not have saved parallel_decoder in args.
    # Detect from state_dict keys — parallel decoder always has decoder.mlp.0.weight.
    if not use_parallel and "decoder.mlp.0.weight" in ckpt["model_state_dict"]:
        use_parallel = True
    if use_parallel:
        dec_cfg: RouteVAEParallelDecoderConfig | RouteVAEDecoderConfig = RouteVAEParallelDecoderConfig(
            type_vocab_size=type_vocab_size,
            role_vocab_size=role_vocab_size,
            hole_id_vocab_size=hole_id_vocab_size,
            latent_dim=latent_dim,
            d_model=int(ckpt_args.get("decoder_d_model", 128)),
            mlp_depth=int(ckpt_args.get("decoder_num_layers", 2)),
        )
        decoder: RouteParallelDecoder | RouteTransformerDecoder = RouteParallelDecoder(dec_cfg)
    else:
        dec_cfg = RouteVAEDecoderConfig(
            type_vocab_size=type_vocab_size,
            role_vocab_size=role_vocab_size,
            hole_id_vocab_size=hole_id_vocab_size,
            latent_dim=latent_dim,
            d_model=int(ckpt_args.get("decoder_d_model", 128)),
            num_layers=int(ckpt_args.get("decoder_num_layers", 4)),
            dim_feedforward=int(ckpt_args.get("decoder_dim_feedforward", 512)),
            type_embed_dim=int(ckpt_args.get("type_embed_dim", 32)),
            use_absolute_pos=use_absolute_pos,
            use_type_feature=use_type_feature,
            token_dropout=float(ckpt_args.get("decoder_token_dropout", 0.0)),
            mask_rate=float(ckpt_args.get("decoder_mask_rate", 0.0)),
            x_min=x_min, x_max=x_max,
            y_min=y_min, y_max=y_max,
        )
        decoder = RouteTransformerDecoder(dec_cfg)

    model = RouteConditionalVAE(
        encoder=encoder,
        bottleneck=RouteVAEBottleneck(bottleneck_cfg),
        decoder=decoder,
    ).to(device)
    state_dict = dict(ckpt["model_state_dict"])
    # Back-compat: old checkpoints predate mask_token; initialise to zeros so
    # the architecture matches without requiring a strict-load failure.
    if not use_parallel and "decoder.mask_token" not in state_dict:
        state_dict["decoder.mask_token"] = torch.zeros(dec_cfg.d_model, device=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    eos_ids = DecoderEOSIds(
        type_eos_id=model.decoder.type_eos_id,
        role_eos_id=model.decoder.role_eos_id,
        hole_eos_id=model.decoder.hole_eos_id,
    )
    return model, eos_ids


__all__ = [
    "HoldTokenEmbedder",
    "ScalarSinusoidalEmbedding",
    "build_model_from_checkpoint",
    "filter_samples_by_decoder_max_len",
    "iter_minibatches",
    "normalize_depth",
    "normalize_minmax",
    "normalize_size",
    "select_device",
]
