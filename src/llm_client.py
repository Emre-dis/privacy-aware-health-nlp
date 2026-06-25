from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

from src.utils import DISCLAIMER, has_visual_content, short_text


class LLMClient:
    def __init__(self, provider: str, model_name: str) -> None:
        load_dotenv()
        self.provider = provider
        self.model_name = model_name

    def analyze(self, prompt: str) -> str:
        if self.provider == "ollama":
            return self._call_ollama(prompt)
        if self.provider == "openrouter":
            return self._call_openrouter(prompt)
        return self._mock_response(prompt)

    def _call_ollama(self, prompt: str) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={"model": self.model_name, "prompt": prompt, "stream": False},
                timeout=30,
            )
            response.raise_for_status()
            return f"{response.json().get('response', '').strip()}\n\n{DISCLAIMER}"
        except Exception:
            return self._mock_response(prompt)

    def _call_openrouter(self, prompt: str) -> str:
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            return self._mock_response(prompt)
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": self.model_name, "messages": [{"role": "user", "content": prompt}]},
                timeout=30,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return f"{content}\n\n{DISCLAIMER}"
        except Exception:
            return self._mock_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        return f"Mock analiz ozeti: {short_text(prompt, limit=280)}\n\n{DISCLAIMER}"


class ModelResolver:
    def __init__(self) -> None:
        load_dotenv()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.openrouter_base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")

    def get_ollama_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            response.raise_for_status()
            return [model.get("name", "") for model in response.json().get("models", []) if model.get("name")]
        except Exception:
            return []

    def get_openrouter_models(self) -> list[str]:
        if not self.openrouter_api_key:
            return []
        try:
            response = requests.get(
                f"{self.openrouter_base_url}/models",
                headers={"Authorization": f"Bearer {self.openrouter_api_key}"},
                timeout=8,
            )
            response.raise_for_status()
            return [item.get("id", "") for item in response.json().get("data", []) if item.get("id")]
        except Exception:
            return []

    def resolve(self, provider_mode: str, records: list[dict[str, Any]], working_mode: str = "quick") -> dict[str, Any]:
        local_models = self.get_ollama_models()
        api_models = self.get_openrouter_models()
        visual = has_visual_content(records)
        structured_only = all(record.get("modality") in {"text", "structured"} for record in records) if records else True

        role_routes = self._default_routes()
        provider = "mock"
        reason = "Harici model bulunamadi, guvenli mock fallback kullanildi."

        if provider_mode == "local_only" and local_models:
            provider = "ollama"
            role_models = self._select_role_models(local_models, visual=visual, structured_only=structured_only, working_mode=working_mode)
            role_routes = self._build_role_routes("ollama", role_models, "Yerel Ollama kullanildi.")
            reason = "Local only modunda ajanlar Ollama ile calistirildi."
        elif provider_mode == "api_only" and api_models:
            provider = "openrouter"
            role_models = self._select_role_models(api_models, visual=visual, structured_only=structured_only, working_mode=working_mode)
            role_routes = self._build_role_routes("openrouter", role_models, "API modeli kullanildi.")
            reason = "API only modunda ajanlar API tabanli model ile calistirildi."
        elif provider_mode == "auto":
            provider = "ollama" if local_models else ("openrouter" if api_models else "mock")
            role_routes = self._build_auto_role_routes(local_models, api_models, visual=visual, structured_only=structured_only, working_mode=working_mode)
            reason = "Auto modunda ajanlar gorev bazli yonlendirildi."
        elif provider_mode == "local_only":
            reason = "Local only secildi ancak erisilebilir Ollama modeli bulunamadi; mock fallback kullanildi."
        elif provider_mode == "api_only":
            reason = "API only secildi ancak erisilebilir OpenRouter modeli bulunamadi; mock fallback kullanildi."

        role_models = {role: route["model"] for role, route in role_routes.items()}
        primary_model = role_models.get("fusion_agent" if working_mode == "quick" else "baseline", "demo-model")
        if visual:
            reason += " Girdi icinde gorsel belge bulundugu icin vision modeli gerekirse aktif olacak."
        elif structured_only:
            reason += " Extraction katmani ham veriyi modele gondermedigi icin compact evidence ile hizli calisir."

        return {
            "provider_mode": provider_mode,
            "working_mode": working_mode,
            "selected_provider": provider,
            "selected_model": primary_model,
            "selection_reason": reason,
            "role_models": role_models,
            "role_routes": role_routes,
            "available_local_models": local_models,
            "available_api_models": api_models,
        }

    def _default_routes(self) -> dict[str, dict[str, str]]:
        return {
            role: {"provider": "mock", "model": "demo-model", "reason": "Fallback"}
            for role in ["baseline", "text_agent", "numeric_agent", "vision_agent", "fusion_agent", "judge_agent"]
        }

    def _select_role_models(self, models: list[str], visual: bool, structured_only: bool, working_mode: str) -> dict[str, str]:
        baseline_model = self._pick_model(models, wants_vision=visual, prefers_fast=True, prefers_small=(working_mode == "compare"))
        text_model = self._pick_model(models, wants_vision=False, prefers_fast=False, prefers_seven_b=True)
        numeric_model = self._pick_model(models, wants_vision=False, prefers_fast=True, prefers_seven_b=True)
        fusion_model = self._pick_model(models, wants_vision=False, prefers_fast=False, prefers_seven_b=True)
        judge_preferred = self._pick_model(
            models,
            wants_vision=False,
            prefers_fast=False,
            prefers_seven_b=(working_mode == "compare"),
            prefers_small=(working_mode == "quick"),
        )
        judge_model = self._pick_alternative_model(models, [fusion_model, text_model, numeric_model, baseline_model], judge_preferred)
        return {
            "baseline": baseline_model,
            "text_agent": text_model,
            "numeric_agent": numeric_model,
            "vision_agent": self._pick_model(models, wants_vision=True, prefers_fast=False),
            "fusion_agent": fusion_model,
            "judge_agent": judge_model,
        }

    def _build_role_routes(self, provider: str, role_models: dict[str, str], reason: str) -> dict[str, dict[str, str]]:
        return {role: {"provider": provider, "model": model, "reason": reason} for role, model in role_models.items()}

    def _build_auto_role_routes(
        self,
        local_models: list[str],
        api_models: list[str],
        visual: bool,
        structured_only: bool,
        working_mode: str,
    ) -> dict[str, dict[str, str]]:
        local_selected = self._select_role_models(local_models, visual=visual, structured_only=structured_only, working_mode=working_mode) if local_models else {}
        api_selected = self._select_role_models(api_models, visual=visual, structured_only=structured_only, working_mode=working_mode) if api_models else {}

        return {
            "baseline": {
                "provider": "ollama" if local_models else ("openrouter" if api_models else "mock"),
                "model": local_selected.get("baseline") or api_selected.get("baseline", "demo-model"),
                "reason": "Baseline yalnizca compare modda calistigi icin genel degerlendirme modeli secildi.",
            },
            "text_agent": {
                "provider": "ollama" if local_models else ("openrouter" if api_models else "mock"),
                "model": local_selected.get("text_agent") or api_selected.get("text_agent", "demo-model"),
                "reason": "Text agent icin compact text evidence yorumlayabilecek 7B tercih edildi.",
            },
            "numeric_agent": {
                "provider": "ollama" if local_models else ("openrouter" if api_models else "mock"),
                "model": local_selected.get("numeric_agent") or api_selected.get("numeric_agent", "demo-model"),
                "reason": "Numeric agent icin compact numeric evidence yorumlayabilecek yerel reasoning modeli secildi.",
            },
            "vision_agent": {
                "provider": "openrouter" if api_models else ("mock" if not local_models else "ollama"),
                "model": api_selected.get("vision_agent") or local_selected.get("vision_agent", "demo-model"),
                "reason": "Vision agent sadece gorsel varsa calisacak; API varsa vision modeli tercih edildi.",
            },
            "fusion_agent": {
                "provider": "ollama" if local_models else ("openrouter" if api_models else "mock"),
                "model": local_selected.get("fusion_agent") or api_selected.get("fusion_agent", "demo-model"),
                "reason": "Fusion icin 7B duzeyinde daha guclu model secildi.",
            },
            "judge_agent": {
                "provider": ("openrouter" if api_models else ("ollama" if local_models else "mock")),
                "model": (api_selected.get("judge_agent") if api_models else local_selected.get("judge_agent")) or "demo-model",
                "reason": "Judge yalnizca compare modda devreye girecek ve mumkunse farkli model bakisi kullanacak.",
            },
        }

    def _pick_alternative_model(self, models: list[str], avoid: list[str], preferred: str) -> str:
        if preferred and preferred not in avoid:
            return preferred
        for model in models:
            if model and model not in avoid:
                return model
        return preferred or (models[0] if models else "demo-model")

    def _pick_model(
        self,
        models: list[str],
        wants_vision: bool,
        prefers_fast: bool,
        prefers_small: bool = False,
        prefers_seven_b: bool = False,
    ) -> str:
        lowered = [(model, model.lower()) for model in models]
        if wants_vision:
            for model, value in lowered:
                if any(token in value for token in ["vision", "vl", "llava", "qwen2.5-vl", "gemma3"]):
                    return model
        if prefers_seven_b:
            for model, value in lowered:
                if any(token in value for token in ["7b", ":7b", "8b", ":8b"]):
                    return model
        if prefers_small:
            for model, value in lowered:
                if any(token in value for token in ["3b", "mini", "small", "haiku"]):
                    return model
        if prefers_fast:
            for model, value in lowered:
                if any(token in value for token in ["mini", "small", "3b", "8b", "instruct", "haiku"]):
                    return model
        for model, value in lowered:
            if any(token in value for token in ["qwen", "llama", "mistral", "gpt", "claude", "gemma"]):
                return model
        return models[0] if models else "demo-model"
