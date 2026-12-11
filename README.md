# JustGoUpAI

JustGoUpAI is a machine learning project built for climbers to augment their Kilter board training!

Route style is continuous — most climbs blend multiple movement qualities rather than belonging cleanly to one category. The latent space reflects this: routes lie along a smooth manifold where neighbours share genuine stylistic similarity and cluster boundaries are soft.

**Analysis** — a VAE encoder maps every route to a 16D style vector `z`, enabling:
- Style clustering: group routes by movement feel (dynamic, crimpy, footwork-heavy)
- Route similarity search: find climbs with genuinely similar style in latent space
- Style profiling: characterise what makes each cluster distinctive across grip type, foot density, move size

**Generation** (in progress) — a NAT decoder conditioned on `z` produces new routes, enabling:
- Style-conditioned generation: sample from a cluster and decode to a novel climb
- Route interpolation: blend two routes' style vectors to produce a hybrid
- Style variation: perturb a route's `z` to generate similar alternatives
- Partial route completion: aid route setters by completing partial climbs given some holds already placed

**Personalisation** (future) — connecting send history to the analysis encoder:
- Anti-style detection: identify style clusters a climber rarely visits
- Weakness-targeted generation: produce routes that deliberately target gaps in a training diet

---

## Data sources

Primary data source:

https://github.com/lemeryfertitta/BoardLib
Unofficial wrapper to interact with Board APIs

Auxiliary metadata source:

https://github.com/Rundstedtzz/climbology/tree/main?tab=readme-ov-file
Contains labelled data for the standard 12x12 Kilter board holds

---

## Architecture overview

```
SQLite DB (kilter_database.sqlite)
    └─ database_interfaces/board_lib_interface.py   ← thin DB wrapper
        └─ data_preprocessing/route_preprocessing.py  ← builds RouteSample list + vocabs
            └─ scripts/train_route_cvae.py      ← trains VAE, saves checkpoint
                └─ scripts/routes_cluster.py   ← extracts latents, KMeans or HDBSCAN
                    ├─ scripts/routes_visualize.py         ← PCA / UMAP / t-SNE scatter
                    ├─ scripts/style_analysis.py           ← cluster style profiling
                    └─ scripts/route_neighbor_analysis.py  ← z-space neighbor validation
scripts/route_visualizer.py  ← standalone board image renderer (clickable from scatter plots)
```

The **VAE model** (`RouteConditionalVAE`) pairs one encoder with one decoder:

```
RouteConditionalVAE
  ├── Encoder (choose one):
  │     RouteTransformerEncoder  — bidirectional transformer over per-hold tokens
  │     RouteMlpEncoder          — shallow MLP over the 9D shape_desc (baseline)
  ├── RouteVAEBottleneck         — MLP → (mu, logvar) → reparameterised z [B, latent_dim]
  └── Decoder (choose one):
        RouteTransformerDecoder  — transformer cross-attending z; two modes:
          · AR mode   (mask_rate=0)   — autoregressive with causal self-attention
          · NAT mode  (mask_rate>0)   — masked bidirectional; no causal mask, mask_token injection
        RouteParallelDecoder     — non-autoregressive MLP, predicts all positions independently from z
```

The transformer encoder + parallel decoder is the primary model for latent space analysis. Using a MLP decoder prevents posterior collapse and forces z to learn style. The generator model uses the frozen analysis encoder and NAT decoder. The MLP encoder and parallel decoder also act as fast baselines for ablation.

---

## Feature engineering

### Quality filtering

Only publicly available routes are used. Routes are filtered by `quality_average` and `ascensionist_count` — training is intentionally biased toward established routes with strong community consensus.

### Per-hold token construction

Each hold is embedded as a single token by independently embedding all features, concatenating them, and projecting to `d_model` via a linear layer (`HoldTokenEmbedder`).

**Encoder token** (120 dims → projected to d_model):

| Feature | Dims | Encoding |
|---------|------|----------|
| type | 32 | learned embedding (jug / sloper / crimp / pinch / foot / …) |
| role | 8 | learned embedding (hand / foot / start / finish) |
| hole_id | 16 | learned embedding (593-way vocab) |
| depth | 8 | learned embedding |
| orientation sin/cos | 8+8 | sinusoidal |
| size | 8 | learned embedding |
| x sin/cos | 16 | sinusoidal positional on normalised coordinate |
| y sin/cos | 16 | sinusoidal positional on normalised coordinate |

Note: The embedding dimensions have additional capacity which could be optimized, but has low practical cost as is.

### Route-level shape descriptor

A 9-dimensional summary of the full hold set (CLS token) is prepended to the sequence as a learned shape token, giving every per-hold representation access to global route context through transformer self-attention, providing an initial signal to speed up training:

| Dim | Feature |
|-----|---------|
| 0 | x-spread (std / board_x_span) |
| 1 | y-spread (std / board_y_span) |
| 2 | foot fraction |
| 3 | hand density (hand holds / 20) |
| 4 | mean move norm |
| 5 | jug fraction |
| 6 | sloper fraction |
| 7 | crimp fraction |
| 8 | pinch fraction |

---

## Model design decisions

### Preventing posterior collapse

Without explicit safeguards the decoder can reconstruct routes from the teacher-forced token sequence alone, ignoring `z` entirely. Two mechanisms prevent this:

**Free bits** (`free_bits`, recommended 1.0): each latent dimension's KL is clamped from below at 1.0 nats before summing. With `latent_dim=16` this forces KL ≥ 16.0 nats total, making full collapse infeasible.

**Decoder token dropout** (`decoder_token_dropout`, recommended 0.5): during training, each decoder input token at positions 1+ is replaced with a learned `mask_token` embedding with probability 0.5. This forces the decoder to rely on `z` for hold structure rather than exploiting teacher-forced context. Dropout is disabled at inference.

### Route embedding pooling

`route_embedding` — the vector passed into the VAE bottleneck — is produced by concatenating the **mean and max** of all hold token outputs (shape token at position 0 excluded), then projecting through `Linear(2 × d_model, d_model)`. This `mean_max` pooling preserves both the average character of the route and its extremes (most unusual hold), giving the bottleneck a richer summary than either mean-only or CLS-only pooling.

### KL scheduling

KL pressure is ramped up gradually during training (`kl_warmup_epochs`) so the model first learns reconstruction, then is pushed toward a smooth, informative latent space. `kl_beta` (typically 0.03–0.1) keeps beta below 1.0 to preserve style capacity in `z` relative to a standard VAE.

---

## Clustering and analysis

### Cluster cache

`routes_cluster.py` loads a trained checkpoint, encodes all routes, standardises the latent vectors, and saves a `.pt` cluster cache. Every downstream tool reads from this cache — the model is never reloaded after this step.

Supported clustering methods:
- **KMeans** — fast, simple, works well for spherical cluster geometry
- **HDBSCAN with UMAP pre-reduction** — originally motivated by arc-shaped manifold geometry that appeared when grade/angle leaked into z; UMAP unfolds curved structure before HDBSCAN finds density-based clusters without requiring a fixed cluster count; less critical with the current unconditional VAE but still available

### Style analysis (`style_analysis.py`)

Profiles each cluster's movement character along interpretable style axes:
- Ridge regression probe: how well do aggregate features predict grade, hold count, and spatial spread from `z`? Reports R² and flags genuinely informative principal components
- Per-cluster feature heatmap: z-score normalised means across foot fraction, move size, hold density, grip composition, etc.
- Grade distribution per cluster
- PCA scatter coloured by cluster

---

## Setup

Requirements:

- Python >= 3.13
- Dependencies listed in [pyproject.toml](pyproject.toml)

Run `uv sync --locked` to install the dependencies, then run `uv run --locked pre-commit install` once per clone to enable Ruff checks on staged Python files.

---

## Usage

Run each workflow directly from the repo root with `uv run scripts/<file>.py`. For example, start training with `uv run scripts/train_route_cvae.py`.

| Script | What it does | Settings |
|---|---|---|
| [train_route_cvae.py](scripts/train_route_cvae.py) | Train a route CVAE and save a checkpoint | [Training preset](configs/train_route_cvae.toml) |
| [routes_cluster.py](scripts/routes_cluster.py) | Build a K-means or HDBSCAN latent cluster cache | `[cluster]` |
| [routes_visualize.py](scripts/routes_visualize.py) | Plot a cluster cache with PCA, UMAP, or t-SNE | `[plot-latents]` |
| [style_analysis.py](scripts/style_analysis.py) | Plot route style diagnostics and print cluster summaries | `[style]` |
| [route_neighbor_analysis.py](scripts/route_neighbor_analysis.py) | Compare latent neighbors with hold-layout distances | `[neighbors]` |
| [style_retrieval.py](scripts/style_retrieval.py) | Rank same-grade, same-angle routes by interpretable style features | `[style-retrieval]` |
| [route_visualizer.py](scripts/route_visualizer.py) | Render a named climb on the board | `[plot-route]` |
| [generate_route.py](scripts/generate_route.py) | Generate and render a route from a checkpoint | `[generate]` |

Edit the corresponding table in [configs/workflows.toml](configs/workflows.toml) for analysis and rendering tasks. Workflow paths are relative to the repo root. Cluster first, then use its output path as the cache path for plotting, style, or neighbor analysis. Set `n_dims = 3` for an interactive 3D latent plot.

Run `uv run scripts/style_retrieval.py` to search the SQLite database directly. The default cohort is V6 at 40°. Set `climb_name` to query specific routes and `output_path` to save a ranked CSV. The script reports contributions from grip mix, hand spacing, foot fraction, and hold count. Set `hold_count_weight = 0` to omit the direct hold-count contribution.

Training settings live in TOML. The [training notebook](notebooks/train_route_cvae.ipynb) launches `scripts/train_route_cvae.py` with the same preset. The preset resumes a run. Set `resume = false` and `reset_best_val = false` to start fresh. Relative training paths resolve against `DATA_ROOT`, which defaults to `data/` locally and is set by the notebook in Colab. The [training schema](src/model_training/training_config.py) lists all keys and defaults.

Any task accepts `--config <path>` to select a different TOML file. Analysis configs use underscore-separated keys, `true` to enable switches, and arrays for repeatable values such as climb names. Omitted settings use the underlying workflow defaults.

For NVIDIA training, set `device = "cuda"` in the training preset to require a GPU. The default `"auto"` prefers CUDA when available. The trainer logs the GPU name and PyTorch CUDA version before loading data. In WSL, verify that `nvidia-smi` sees the card from the same terminal. WSL uses the Windows NVIDIA driver. [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/)

---

## Latent space analysis

Analysis figures are generated with `style_analysis.py` from cluster caches built using `analysis_model.pt` (transformer encoder + parallel MLP decoder, latent_dim=16, epoch 368). All figures use K-means with 6 clusters.

### Global — all routes (n=5,000)

![Global style analysis](data/analysis/style_global.png)

Key diagnostics:
- **Grade R² from z**: 0.38 — grade is moderately recoverable from latent, not dominant
- **Genuine style PCs**: 7/16 — latent space carries more than just difficulty signal
- **Strongly encoded features** (R² ≥ 0.3): `num_holds` (0.72), `jug_frac` (0.69), `step_height` (0.68), `foot_frac` (0.65), `crowding` (0.63), `crimp_frac` (0.44), `knn_move_dist` (0.35)

---

### Micro — V6 @ 40° (n=903, all available)

![V6 @ 40° style analysis](data/analysis/style_v6_40deg.png)

With grade and angle held constant, the latent space organises purely around movement style

Key diagnostics:
- **Genuine style PCs**: 8/16 — more style PCs than in the global case (no difficulty gradient consuming capacity)
- **Strongly encoded features** (R² ≥ 0.3): `num_holds` (0.88), `foot_frac` (0.68), `jug_frac` (0.66), `step_height` (0.66), `crowding` (0.64), `crimp_frac` (0.50), `knn_move_dist` (0.20)

To regenerate either figure, set `[cluster].checkpoint_path` to `data/models/analysis_model.pt`, use K-means with six clusters and `max_routes = 5000`, then run `scripts/routes_cluster.py` and `scripts/style_analysis.py` with these settings.

| Setting | Global | V6 at 40° |
|---|---|---|
| `cluster_cache_path` in both tables | `data/analysis/global_kmeans.pt` | `data/analysis/v6_40deg_kmeans.pt` |
| `min_grade` and `max_grade` in `[cluster]` | Omit | `22` |
| `min_angle` and `max_angle` in `[cluster]` | Omit | `40` |
| `output_path` in `[style]` | `data/analysis/style_global.png` | `data/analysis/style_v6_40deg.png` |
| `no_grade_panel` in `[style]` | `false` | `true` |

---

## Current status

**Analysis pipeline** — complete end-to-end:
- VAE encoder produces a 16D style latent `z` per route, independent of grade and angle
- KMeans and HDBSCAN+UMAP clustering with reusable `.pt` cluster caches
- Style profiling via Ridge regression probes and feature heatmaps (`style_analysis.py`)
- z-space neighbor validation against Earth Mover's Distance ground truth (`route_neighbor_analysis.py`)
- PCA / UMAP / t-SNE scatter visualization with optional 3D projection and click-to-render

**Generation pipeline** — functional baseline:
- NAT decoder conditioned on frozen analysis encoder's `z` can reconstruct and generate routes
- Style-conditioned generation by sampling near cluster centroids

## Future goals

**Personalisation**
- Connect send history to the analysis encoder to build per-climber style profiles
- Anti-style detection: surface style clusters the climber rarely visits
- Weakness-targeted route generation: sample from underrepresented style regions

**Generation quality**
- Make decoded routes feel more climbable and intentional (hold sequencing, reachability)
- Grade transfer: encode a route's style at one grade, shift difficulty, decode
- Route completion: given partial holds already placed, condition `z` to suggest the remainder
- Evaluation metrics for novelty, feasibility, and difficulty calibration

**Productisation**
- Expose route search, similarity, and generation through a web app
- Tighten experiment tracking for model/data/version comparisons

---

## Notes

This is an active project. Data assumptions, filters, and model interfaces may evolve as experiments continue.
