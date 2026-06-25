from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils import load_json_file, save_json_file


DEFAULT_MODELS = [
    {
        "model_id": "flan-t5-small",
        "label": "FLAN-T5 Small (HF)",
        "modality": "text",
        "provider": "huggingface",
        "base_model_ref": "google/flan-t5-small",
        "supports_training": True,
        "supports_vision": False,
        "trainer_type": "text_instruction",
    },
    {
        "model_id": "flan-t5-base",
        "label": "FLAN-T5 Base (HF)",
        "modality": "text",
        "provider": "huggingface",
        "base_model_ref": "google/flan-t5-base",
        "supports_training": True,
        "supports_vision": False,
        "trainer_type": "text_instruction",
    },
    {
        "model_id": "qwen2.5-7b-instruct",
        "label": "Qwen2.5 7B Instruct",
        "modality": "text",
        "provider": "ollama",
        "base_model_ref": "qwen2.5:7b",
        "supports_training": True,
        "supports_vision": False,
        "trainer_type": "text_instruction",
    },
    {
        "model_id": "qwen2.5-3b-instruct",
        "label": "Qwen2.5 3B Instruct",
        "modality": "text",
        "provider": "ollama",
        "base_model_ref": "qwen2.5:3b",
        "supports_training": True,
        "supports_vision": False,
        "trainer_type": "text_instruction",
    },
    {
        "model_id": "qwen2.5-vl-3b-instruct",
        "label": "Qwen2.5 VL 3B Instruct (HF / local path)",
        "modality": "vision",
        "provider": "huggingface",
        "base_model_ref": "Qwen/Qwen2.5-VL-3B-Instruct",
        "supports_training": True,
        "supports_vision": True,
        "trainer_type": "vision_language",
    },
]


class ModelRegistry:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.registry_path = self.base_dir / "data" / "models" / "registry.json"
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        return load_json_file(
            self.registry_path,
            default={
                "base_models": DEFAULT_MODELS,
                "trained_models": [],
                "active_model_id": None,
            },
        )

    def save(self, payload: dict[str, Any]) -> None:
        save_json_file(self.registry_path, payload)

    def list_base_models(self) -> list[dict[str, Any]]:
        return self.load().get("base_models", [])

    def get_base_model(self, base_model_ref: str) -> dict[str, Any] | None:
        for item in self.list_base_models():
            if item.get("base_model_ref") == base_model_ref:
                return item
        return None

    def register_trained_model(self, metadata: dict[str, Any], activate: bool = True) -> dict[str, Any]:
        payload = self.load()
        trained = payload.setdefault("trained_models", [])
        trained = [item for item in trained if item.get("model_id") != metadata.get("model_id")]
        trained.append(metadata)
        payload["trained_models"] = trained
        if activate:
            payload["active_model_id"] = metadata.get("model_id")
        self.save(payload)
        return metadata

    def get_active_model(self) -> dict[str, Any] | None:
        payload = self.load()
        active_id = payload.get("active_model_id")
        for item in payload.get("trained_models", []):
            if item.get("model_id") == active_id:
                return item
        return None

    def list_trained_models(self) -> list[dict[str, Any]]:
        return self.load().get("trained_models", [])
