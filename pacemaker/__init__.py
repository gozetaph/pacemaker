from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

__all__ = ["PROJECT_ROOT", "MODELS_DIR", "DATA_DIR"]
