"""Central configuration: YAML files in configs/ + environment variables."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(os.environ.get("NLPNLG_ROOT", Path(__file__).resolve().parent.parent))


def _load_yaml(name: str) -> dict:
    p = ROOT / "configs" / name
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


class Settings:
    def __init__(self) -> None:
        env = os.environ.get
        self.thresholds = _load_yaml("thresholds.yaml")
        self.models = _load_yaml("models.yaml")
        self.languages = _load_yaml("languages.yaml")
        self.training = _load_yaml("training.yaml")
        self.datasets = _load_yaml("datasets.yaml")
        self.api_key = env("SERVICE_API_KEY", "")
        self.auth_disabled = env("AUTH_DISABLED", "false").lower() == "true"
        self.redis_url = env("REDIS_URL", "")
        self.artifact_dir = Path(env("ARTIFACT_DIR", str(ROOT / "artifacts")))
        self.data_dir = Path(env("DATA_DIR", str(ROOT / "data")))
        self.db_path = Path(env("FEEDBACK_DB", str(self.data_dir / "feedback" / "feedback.db")))
        self.cors_origins = [o.strip() for o in env("CORS_ORIGINS", "").split(",") if o.strip()]
        self.log_level = env("LOG_LEVEL", "INFO")
        self.log_chunk_text = env("LOG_CHUNK_TEXT", "false").lower() == "true"
        self.request_timeout = float(env("REQUEST_TIMEOUT_SECONDS", "30"))
        self.max_concurrency = int(env("MAX_CONCURRENCY", "4"))
        self.tf_threads = int(env("TF_NUM_THREADS", "2"))
        self.retention_days = int(env("FEEDBACK_RETENTION_DAYS", "180"))

    def t(self, section: str, key: str, default: Any = None) -> Any:
        return self.thresholds.get(section, {}).get(key, default)

    @property
    def supported_languages(self) -> list[str]:
        return list(self.languages.get("supported", {"en": {}}).keys())

    @property
    def default_language(self) -> str:
        return self.t("language", "default", self.languages.get("default", "en"))

    # ---- model registry (artifacts/manifests/active.json) -----------------
    def _manifest_path(self) -> Path:
        return self.artifact_dir / "manifests" / "active.json"

    def read_manifest(self) -> dict:
        p = self._manifest_path()
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def write_manifest(self, manifest: dict) -> None:
        p = self._manifest_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def active_dir(self, component: str) -> Optional[Path]:
        version = self.read_manifest().get("active", {}).get(component)
        if not version:
            return None
        d = self.artifact_dir / component / version
        return d if d.exists() else None

    def next_version(self, component: str) -> str:
        base = self.artifact_dir / component
        nums = [int(p.name[1:]) for p in base.glob("v*") if p.name[1:].isdigit()] if base.exists() else []
        return f"v{(max(nums) + 1) if nums else 1}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    get_settings.cache_clear()
