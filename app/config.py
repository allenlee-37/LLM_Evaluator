from __future__ import annotations

import yaml
from pathlib import Path
from typing import List

from app.schemas import RunConfig

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_run_config(path: str) -> RunConfig:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = CONFIG_DIR / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return RunConfig(**data)


def list_config_files() -> List[str]:
    if not CONFIG_DIR.exists():
        return []
    return [
        str(path.relative_to(CONFIG_DIR))
        for path in CONFIG_DIR.glob("*.yaml")
        if path.is_file()
    ]


def read_config_text(path: str) -> str:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = CONFIG_DIR / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return config_path.read_text(encoding="utf-8")
