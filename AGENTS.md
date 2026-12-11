# Repository Guidelines

## Project Structure

- `scripts/` contains runnable workflows for training, clustering, analysis, and route rendering. Keep reusable code in `src/`.
- `src/model_training/` contains PyTorch models and training utilities. `src/data_preprocessing/` builds route samples, `src/database_interfaces/` handles SQLite and hold metadata, and `src/data_analysis/` contains shared analysis code.
- `configs/` holds editable TOML presets. `notebooks/` contains exploratory analysis and a training notebook that calls the standalone trainer. The SQLite database and board images live under `data/raw/`.

## Development Commands

Run these commands from the repository root with Python 3.13 and uv.

- `uv sync --locked` installs the locked runtime and development dependencies.
- `uv run --locked pre-commit install` enables Ruff checks on staged Python files.
- `uv run scripts/train_route_cvae.py --config configs/train_route_cvae.toml` starts training. Review the preset’s resume and output paths before running it. Set `device = "cuda"` to require an NVIDIA GPU.
- `uv run scripts/routes_cluster.py` builds the latent cluster cache used by `uv run scripts/routes_visualize.py`. Edit `configs/workflows.toml` to select checkpoints, caches, and plots.

## Coding Style

Use `snake_case` for Python modules, functions, and TOML keys, and `PascalCase` for classes. Use four spaces in new Python files and preserve existing indentation in edited files. Keep training settings in TOML and CLI entry points in `scripts/`. Run `uv run ruff check <changed-files>` before committing.

## Verification

The repository has no automated test suite or coverage target. Smoke-test the affected script with a small dataset and temporary output paths. For training changes, verify that a run writes a checkpoint and that resume works when relevant. For analysis changes, verify the cache or figure produced by the affected workflow.

## Commits and Pull Requests

Recent commits use short, descriptive subjects without a required prefix, such as `separate script for mlp encoder`. Keep commits focused. In pull requests, summarize the behavior change and list the verification commands and results. Link related issues when available and include a sample plot or screenshot for visual changes. Keep local datasets, images, checkpoints, and credentials out of commits.
