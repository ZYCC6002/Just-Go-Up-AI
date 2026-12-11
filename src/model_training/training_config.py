"""Validated TOML settings shared by training and the notebook."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH_OPTIONS = {"db_path", "cache_path", "checkpoint_path", "loss_plot_path", "resume_path"}


@dataclass
class TrainingConfig:
    device: str = "auto"
    db_path: str = 'raw/kilter_database.sqlite'
    metadata_source: str = 'kilter_board_csv'
    metadata_product_id: int = 1
    require_full_metadata: bool = False
    max_routes: int = 1000000
    min_holds: int = 1
    min_quality_average: float = 2.5
    min_ascensionist_count: int = 15
    cache_path: str = 'preprocessed_routes_cache.pt'
    rebuild_cache: bool = False
    epochs: int = 10
    batch_size: int = 16
    val_batch_size: int = 256
    lr: float = 0.0002
    weight_decay: float = 0.0001
    latent_dim: int = 32
    numeric_weight: float = 0.25
    kl_beta: float = 0.1
    use_absolute_pos: bool = True
    use_type_feature: bool = True
    mlp_encoder: bool = False
    encoder_use_cls_token: bool = False
    encoder_d_model: int = 256
    encoder_nhead: int = 8
    encoder_num_layers: int = 6
    encoder_dim_feedforward: int = 1024
    decoder_d_model: int = 128
    decoder_num_layers: int = 4
    decoder_dim_feedforward: int = 512
    parallel_decoder: bool = False
    decoder_token_dropout: float = 0.0
    freeze_self_attn_epochs: int = 0
    decoder_mask_rate: float = 0.0
    mask_warmup_epochs: int = 0
    mask_rate_min: float = 0.0
    scheduled_sampling_ratio: float = 0.0
    ss_warmup_epochs: int | None = None
    kl_warmup_epochs: int | None = None
    kl_warmup_offset: int = 0
    kl_cycle_epochs: int = 0
    kl_cycle_ratio: float = 0.5
    grad_clip_norm: float = 1.0
    seed: int = 42
    checkpoint_path: str = 'route_cvae.pt'
    loss_plot_path: str = 'route_cvae_loss_curve.png'
    resume: bool = False
    resume_path: str | None = None
    freeze_encoder: bool = False
    transfer_encoder_only: bool = False
    reset_best_val: bool = False
    early_stop_delta: float | None = None
    early_stop_patience: int = 1
    early_stop_on_plateau: bool = False
    free_bits: float = 0.0
    pairwise_weight: float = 0.0
    move_vector_weight: float = 0.0
    hole_loss_weight: float = 1.0


def load_training_config(path: Path, *, data_root: Path | None = None) -> TrainingConfig:
    with path.expanduser().open("rb") as config_file:
        settings = tomllib.load(config_file)

    for key, value in settings.items():
        annotation = TrainingConfig.__annotations__.get(key)
        if annotation is None:
            raise ValueError(f"{path}: unknown training setting '{key}'")
        expected = get_args(annotation)[0] if get_args(annotation) else annotation
        if expected is float and type(value) is int:
            settings[key] = float(value)
        elif type(value) is not expected:
            raise ValueError(f"{path}: '{key}' must be {expected.__name__}")

    config = TrainingConfig(**settings)
    if data_root is None:
        data_root = Path(os.environ.get("DATA_ROOT", PROJECT_ROOT / "data"))
    data_root = data_root.expanduser().resolve()
    for key in DATA_PATH_OPTIONS:
        value = getattr(config, key)
        if value is not None:
            setattr(config, key, str(data_root / Path(value).expanduser()))
    return config
