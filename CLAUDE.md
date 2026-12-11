# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Run workflows directly with `uv run scripts/<file>.py`. The README maps each script to its TOML settings. Configure training in `configs/train_route_cvae.toml` and configure analysis, plotting, and generation in `configs/workflows.toml`. Shared Python modules live under `src/`.

There is no test suite. Smoke-test changes through the affected workflow or with an import check.

**Grade filtering note**. Kilter grades are stored as floats (e.g., `22.013` for V6). Set `min_grade = 22` and `max_grade = 22` in the clustering settings to include all V6 routes. The filtering code applies `np.floor()`.

## Architecture

The pipeline has five layers:

```
SQLite DB (kilter_database.sqlite)
    └─ database_interfaces/board_lib_interface.py   ← thin DB wrapper
        └─ data_preprocessing/route_preprocessing.py  ← builds RouteSample list + vocabs
            └─ scripts/train_route_cvae.py      ← trains CVAE, saves checkpoint
                └─ scripts/routes_cluster.py   ← extracts latents, KMeans or HDBSCAN
                    └─ scripts/routes_visualize.py             ← PCA / UMAP / t-SNE visualisation
scripts/route_visualizer.py  ← standalone board image renderer (also called on click from PCA/t-SNE)
```

### Data flow and caches

`build_training_samples_from_db()` queries the DB, filters by quality/ascensionist count, and returns `(list[RouteSample], RouteVocabBundle)`. This is expensive; results are cached to `data/preprocessed_routes_cache.pt`. Set `rebuild_cache = true` to regenerate.

**UUID deduplication**: The DB join (`climbs × climb_stats`) produces one row per (UUID, angle). Since the encoder does not see angle, all angle variants of the same route produce identical z vectors. `_load_raw_routes` deduplicates to one entry per UUID, keeping the (UUID, angle) pair with the highest `quality_average × ascensionist_count`. Any existing `preprocessed_routes_cache.pt` built before this change contains duplicates and **must be rebuilt** (`rebuild_cache = true`) before the next training run.

The cluster cache (`.pt` file produced by `routes_cluster.py`) contains standardised latent vectors + cluster labels and is the sole input to `routes_visualize.py`. Visualization does **not** load the model — it only reads the pre-computed cache. This keeps clustering consistent across views. HDBSCAN caches include a `method` key and may have noise points (label `−1`). The cluster script also deduplicates by UUID at extraction time, so old caches can still be visualised correctly even if rebuilt with the old preprocessing.

### CVAE model (`src/model_training/`)

```
RouteConditionalVAE
  ├── RouteTransformerEncoder   — bidirectional transformer, outputs route_embedding [B, d_model]
  ├── RouteVAEBottleneck        — MLP → (mu, logvar) → reparameterised z [B, latent_dim]
  └── RouteTransformerDecoder   — autoregressive transformer, cross-attends z via memory tokens
```

Key design decisions:
- **`HoldTokenEmbedder`** (in `model_utils.py`) is instantiated inside both encoder and decoder configs but is logically identical — each hold becomes one token by concatenating independent embeddings for type/role/hole_id (learned tables) and x/y (sinusoidal) then projecting to `d_model`. The `function` feature was removed (it was 100% derivable from `type`: `foot` type → function `foot`, everything else → `both`).
- **Fully unconditional VAE**: grade/angle are **not** injected into the encoder or decoder (`encoder_use_cond_adaln=False`, `decoder_use_cond_adaln=False`). The AdaLN machinery exists in the code but is disabled. z is the sole conditioning signal for the decoder, delivered via cross-attention on the projected latent vector. This means z must capture all route-level structure; grade/angle are encoded implicitly if the route tokens carry enough signal.
- **Free bits** (`free_bits = 1.0`): each latent dimension's KL is clamped from below at 1.0 nats. With `latent_dim=16` this forces KL ≥ 16.0 nats total, making full posterior collapse impossible.
- **Token dropout** (`decoder_token_dropout = 0.5`): during training, each decoder input token at positions 1+ is replaced with a learned `mask_token` embedding with probability 0.5. Forces the decoder to rely on z for hold structure rather than exploiting teacher-forced categorical/spatial context. Disabled at inference (`self.training=False`). BOS token at position 0 is never masked.
- **Route embedding pooling**: the encoder produces `route_embedding` by concatenating the mean and max of all hold token outputs → `Linear(2×d_model, d_model)`. The shape/CLS token at position 0 is excluded from pooling.

### `RouteSample` fields

`uuid`, `name`, `angle`, `grade` (float | None), `layout_id`, `num_holds`, `metadata_coverage` (0–1), `tokens` (dict of per-hold tensors), `angle_grades` (dict[float, float] — maps listed angle → grade for all angle variants with quality-filtered data; populated by `_load_raw_routes`). Grades are `difficulty_average` floats; integer bands are recovered with `int(grade)` or `np.floor(grade)`.

### `BoardLibInterface` (`src/database_interfaces/board_lib_interface.py`)

Context-manager DB wrapper. Key methods: `get_climb_by_name`, `get_hold_positions_for_climb`, `get_climb_stats` (returns quality, ascents, setter, difficulty). Hold metadata (type/function/depth/orientation/size) lives in `external_hold_metadata` and is joined automatically when `include_metadata=True`.

### Checkpoint format

Saved by `train_route_cvae.py` as:
```python
{"epoch": int, "model_state_dict": ..., "optimizer_state_dict": ..., "best_val": float, "args": dict}
```
`build_model_from_checkpoint()` in `model_utils.py` reconstructs the full model from `args` + vocabs — no need to manually reconstruct configs.

## Training (Colab)

Edit `configs/train_route_cvae.toml` for runs launched by `notebooks/train_route_cvae.ipynb`. The notebook runs `scripts/train_route_cvae.py` and resolves relative artifact and database paths against `DATA_ROOT`. For fresh runs, set `resume = false` and `reset_best_val = false`. For available options, see `src/model_training/training_config.py`.

**Before training**: rebuild the preprocessed cache on Colab with `rebuild_cache = true` to get UUID deduplication, `angle_grades`, and fully normalised features. All board-coordinate-dependent features in `_encode_route_tokens` are now normalised per-route using the board size from `select_product_size`:
- `x_std`, `y_std` in `shape_desc` → divided by `board_x_span` / `board_y_span`
- `delta_x_prev`, `delta_y_prev` → hand-hold deltas only (foot holds always get 0); divided by `board_x_span` / `board_y_span` → range ≈ [−1, 1]
- `knn_features` (encoder-only) → k=3 nearest-neighbour distances normalised by board diagonal + bearing (sin/cos); shape `[L, 9]`
- `mean_move_norm` in `shape_desc` → divided by half the board diagonal → range [0, 1]
- `x`, `y` raw coordinates are stored as-is; normalised at model time by `RouteVAEEncoderConfig.x_min/x_max/y_min/y_max` (corrected to [−20, 164] and [4, 176] from the actual `holes` table range).

**Per-hold token projection dims** (current config: `use_type_feature=True`, `use_absolute_pos=True`):
- Encoder: type(32) + role(8) + hole(16) + depth(8) + ori_sin(8) + ori_cos(8) + size(8) + x_sin(16) + y_sin(16) = **120 → projected to d_model**
- Decoder: same minus depth = type(32) + role(8) + hole(16) + ori_sin(8) + ori_cos(8) + size(8) + x_sin(16) + y_sin(16) = **112 → projected to d_model**
- `x`/`y` sinusoidal embeddings included (`use_absolute_pos=True`); no delta (Δx/Δy) or knn features.
- shape_desc = [x_std, y_std, foot_frac, hand_density, move_size, jug_frac, sloper_frac, crimp_frac, pinch_frac] → **9D**
  - Indices 0–4 are identical to the old 5D layout; old checkpoints truncate `[:5]` safely.

After training, verify:
- **KL** per epoch should remain ≥ `free_bits × latent_dim` (≥ 16.0 with free_bits=1.0, latent_dim=16). If KL collapses, increase free_bits.
- **Grade/angle not injected**: neither encoder nor decoder receives grade/angle; z encodes whatever route-level structure is present in the hold tokens. Grade/angle R² in a Ridge probe of z reflects implicit encoding via hold features (harder routes tend to have different hold distributions), not explicit conditioning.
- **Style feature R²** in micro-cluster analysis: foot_frac, move_size, crowding should be >0.1 (★) or >0.3 (★★) indicating z captures style.
