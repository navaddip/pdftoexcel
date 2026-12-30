"""Application configuration and workspace paths for voter-extractor."""

import json
import os
from pathlib import Path
from typing import Any, Dict

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PACKAGE_ROOT / "configs"
DATA_DIR = PACKAGE_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
CROPS_DIR = DATA_DIR / "crops"
OUTPUT_DIR = DATA_DIR / "output"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
LOGS_DIR = PACKAGE_ROOT / "logs"

PREPROCESSING_CONFIG_PATH = CONFIGS_DIR / "preprocessing" / "profiles.json"
CLASSIFICATION_RULES_PATH = CONFIGS_DIR / "layouts" / "page_classification_rules.json"


def ensure_runtime_dirs() -> None:
    """Create local working directories without touching source files."""
    for d in (INPUT_DIR, INTERMEDIATE_DIR, CROPS_DIR, OUTPUT_DIR, GROUND_TRUTH_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_json_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_optional_libraries() -> Dict[str, bool]:
    """Check runtime availability of optional dependencies cleanly."""
    status: Dict[str, bool] = {}
    for mod in ("pikepdf", "pytest", "paddleocr", "doctr", "surya"):
        try:
            __import__(mod)
            status[mod] = True
        except Exception:
            status[mod] = False
    return status


def check_compute_environment() -> Dict[str, Any]:
    """Report CPU/GPU capabilities without failing if CUDA torch is absent."""
    env: Dict[str, Any] = {"cpu_count": os.cpu_count() or 1, "cuda_available": False, "gpu_name": ""}
    try:
        import torch

        env["torch_version"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        if env["cuda_available"]:
            env["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        env["torch_version"] = "not installed"
    return env
