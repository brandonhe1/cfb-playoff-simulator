"""Project paths and settings."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_model_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "model.yaml").read_text())


def load_season_config(season: int) -> dict:
    return yaml.safe_load((ROOT / "config" / "seasons" / f"{season}.yaml").read_text())
