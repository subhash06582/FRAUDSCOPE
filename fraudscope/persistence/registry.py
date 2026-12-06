"""Model & Artifact Registry for calibrated classifiers, encoders, and metadata."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from fraudscope.config import MODELS_DIR


class ModelRegistry:
    """Persistent local registry for trained models, calibrators, and metadata."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def save_bundle(
        self,
        name: str,
        artifact: Any,
        metadata: dict[str, Any],
    ) -> tuple[Path, Path]:
        """Save a model bundle (.joblib) and companion metadata (.json)."""
        model_path = self.models_dir / f"{name}.joblib"
        meta_path = self.models_dir / f"{name}_meta.json"
        joblib.dump(artifact, model_path, compress=3)
        enriched_meta = {
            "name": name,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_file": model_path.name,
            **metadata,
        }
        meta_path.write_text(json.dumps(enriched_meta, indent=2), encoding="utf-8")
        return model_path, meta_path

    def load_bundle(self, name: str) -> tuple[Any, dict[str, Any]]:
        """Load a model bundle and its metadata."""
        model_path = self.models_dir / f"{name}.joblib"
        meta_path = self.models_dir / f"{name}_meta.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        artifact = joblib.load(model_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return artifact, metadata

    def list_models(self) -> list[str]:
        """Return registered model names."""
        return sorted(p.stem for p in self.models_dir.glob("*.joblib"))
