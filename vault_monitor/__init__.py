"""AI-Based Vault Room Access Monitoring & Security Surveillance System."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ULTRALYTICS_CFG_DIR = _PROJECT_ROOT / "data" / "ultralytics_cfg"
(_ULTRALYTICS_CFG_DIR / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ULTRALYTICS_CFG_DIR))
os.environ.setdefault("ULTRALYTICS_OFFLINE", "false")

__version__ = "1.0.0"
