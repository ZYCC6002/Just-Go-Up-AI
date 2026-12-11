"""Project paths and TOML loading for standalone workflow scripts."""

import argparse
import os
import sys
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def workflow_options(config_path: Path, task: str) -> list[str]:
    with config_path.open("rb") as config_file:
        workflows = tomllib.load(config_file)
    settings = workflows.get(task)
    if not isinstance(settings, dict):
        raise TypeError(f"{config_path}: expected a [{task}] table")

    options = []
    for key, value in settings.items():
        if not key or not key.replace("_", "").isalnum():
            raise ValueError(f"{config_path}: invalid option name '{key}' in [{task}]")
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                options.append(option)
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if type(item) not in (str, int, float):
                raise ValueError(f"{config_path}: unsupported value for [{task}].{key}")
            options.append(f"{option}={item}")
    return options


def parse_workflow_args(parser: argparse.ArgumentParser, task: str) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=parser.description, allow_abbrev=False)
    cli.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/workflows.toml",
                     help=f"TOML file containing the [{task}] settings.")
    config_path = cli.parse_args().config.expanduser().resolve()
    try:
        options = workflow_options(config_path, task)
    except (OSError, ValueError, TypeError) as exc:
        cli.error(str(exc))
    os.chdir(PROJECT_ROOT)
    return parser.parse_args(options)
