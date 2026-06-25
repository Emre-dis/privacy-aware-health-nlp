from __future__ import annotations

from pathlib import Path
from typing import Any

from src.evidence import build_numeric_interpretation, build_text_interpretation, build_vision_interpretation
from src.llm_client import LLMClient
from src.utils import DISCLAIMER, short_text


class BaseAgent:
    def __init__(self, llm_client: LLMClient, role_name: str, route: dict[str, Any] | None = None) -> None:
        self.llm_client = llm_client
        self.role_name = role_name
        self.route = route or {
            "provider": llm_client.provider,
            "model": llm_client.model_name,
            "reason": "Default routing was used.",
        }

    def route_info(self) -> dict[str, Any]:
        return {
            "provider": self.route.get("provider", self.llm_client.provider),
            "model": self.route.get("model", self.llm_client.model_name),
            "reason": self.route.get("reason", ""),
            "role": self.role_name,
        }

    def _model_note(self, prompt: str) -> str:
        return short_text(self.llm_client.analyze(prompt), 260)


class NumericAgent(BaseAgent):
    def run(self, numeric_evidence: dict[str, Any]) -> dict[str, Any]:
        high_reliability = numeric_evidence.get("high_reliability_items", [])
        low_value_items = numeric_evidence.get("low_value_items", [])
        items = numeric_evidence.get("compact_items") or high_reliability or numeric_evidence.get("items", [])
        summaries = numeric_evidence.get("summaries", {})
        signals = numeric_evidence.get("signals", {}).get("items", [])
        summary = build_numeric_interpretation(numeric_evidence)

        findings = (
            [signal.get("concise_rule_based_note", "") for signal in signals[:4]]
            + summaries.get("top_abnormal_labs", [])[:4]
            + summaries.get("renal_signals", [])[:2]
            + summaries.get("electrolyte_signals", [])[:2]
        ) or ["Belirgin numeric anormallik saptanmadi."]

        limitations = [] if high_reliability else ["Bu hasta icin yuksek guvenilir numeric kanit sinirli."]
        if low_value_items:
            limitations.append(f"{len(low_value_items)} low-value item ana klinik ozete alinmadi.")

        prompt = (
            "Asagidaki yuksek guvenilir numeric evidence ve clinical signal ozetlerini guvenli klinik dille yorumla:\n"
            + "\n".join(findings[:8])
        )
        return {
            "agent_name": "NumericAgent",
            "route": self.route_info(),
            "summary": summary,
            "findings": findings,
            "evidence": items,
            "limitations": limitations,
            "stats": {
                "high_reliability_count": len(high_reliability),
                "low_value_filtered_count": len(low_value_items),
                "signal_count": len(signals),
            },
            "model_note": self._model_note(prompt),
        }


class TextAgent(BaseAgent):
    def run(self, text_evidence: dict[str, Any]) -> dict[str, Any]:
        items = text_evidence.get("compact_items") or text_evidence.get("items", [])
        summaries = text_evidence.get("summaries", {})
        summary = build_text_interpretation(text_evidence)
        findings = (
            summaries.get("diagnosis_context", [])[:2]
            + summaries.get("admission_context", [])[:2]
            + summaries.get("microbiology_context", [])[:2]
            + [item.get("excerpt", "-") for item in items[:3]]
        ) or ["Belirgin metin kaniti saptanmadi."]
        limitations = [] if items else ["Bu hasta icin metin ve baglamsal kayitlar sinirli."]
        prompt = (
            "Asagidaki klinik baglam kanitlarini hastanin yatis, tani ve prosedur baglamina donustur:\n"
            + "\n".join(findings[:6])
        )
        return {
            "agent_name": "TextAgent",
            "route": self.route_info(),
            "summary": summary,
            "findings": findings,
            "evidence": items,
            "limitations": limitations,
            "stats": {
                "text_evidence_count": len(items),
                "theme_count": len(text_evidence.get("themes", {})),
            },
            "model_note": self._model_note(prompt),
        }


class VisionAgent(BaseAgent):
    def run(self, vision_evidence: dict[str, Any]) -> dict[str, Any]:
        items = vision_evidence.get("compact_items") or vision_evidence.get("items", [])
        summary = build_vision_interpretation(vision_evidence)
        findings = [item.get("visual_summary", "-") for item in items[:4]] or ["Bu hasta icin gorsel modality yok."]
        limitations = [] if items else ["Bu hasta icin gorsel belge bulunmuyor veya vision saglayicisi yok."]
        prompt = (
            "Asagidaki gorsel saglik belge ozetlerini kisa ve guvenli sekilde yorumla:\n"
            + "\n".join(findings[:4])
        )
        return {
            "agent_name": "VisionAgent",
            "route": self.route_info(),
            "summary": summary,
            "findings": findings,
            "evidence": items,
            "limitations": limitations,
            "stats": {
                "vision_evidence_count": len(items),
            },
            "model_note": self._model_note(prompt if items else "This patient has no visual modality."),
        }


class FusionAgent(BaseAgent):
    def run(
        self,
        patient_bundle: dict[str, Any],
        numeric_result: dict[str, Any],
        text_result: dict[str, Any],
        vision_result: dict[str, Any],
    ) -> dict[str, Any]:
        summaries = [
            numeric_result.get("summary", ""),
            text_result.get("summary", ""),
            vision_result.get("summary", ""),
        ]
        findings = [
            f"Numeric: {numeric_result.get('summary', '-')}",
            f"Text: {text_result.get('summary', '-')}",
            f"Vision: {vision_result.get('summary', '-')}",
        ]
        numeric_stats = numeric_result.get("stats", {})
        if numeric_result.get("summary") and any(
            token in text_result.get("summary", "").lower()
            for token in ["infection", "admission", "diagnosis", "procedure", "context"]
        ):
            findings.append("Text context and numeric evidence can be linked clinically.")
        if not patient_bundle.get("extracted_evidence", {}).get("vision", {}).get("items"):
            findings.append("Visual modality is absent, so fusion is text and numeric weighted.")
        if numeric_stats.get("low_value_filtered_count"):
            findings.append(
                f"Numeric path filtered {numeric_stats['low_value_filtered_count']} low-value items before fusion."
            )
        summary = f"{patient_bundle.get('patient_label', 'Hasta')} icin birlesik yorum: " + " ".join(
            item for item in summaries if item
        )
        prompt = "Asagidaki modality ciktilarini birlestir ve celiski olup olmadigini degerlendir:\n" + "\n".join(findings)
        return {
            "agent_name": "FusionAgent",
            "route": self.route_info(),
            "summary": summary.strip(),
            "findings": findings,
            "evidence": patient_bundle.get("extracted_evidence", {}),
            "limitations": numeric_result.get("limitations", []) + text_result.get("limitations", []) + vision_result.get("limitations", []),
            "stats": {
                "numeric_used": numeric_stats.get("high_reliability_count", 0),
                "text_used": text_result.get("stats", {}).get("text_evidence_count", 0),
                "vision_used": vision_result.get("stats", {}).get("vision_evidence_count", 0),
                "signal_count": numeric_stats.get("signal_count", 0),
            },
            "model_note": self._model_note(prompt),
        }


class JudgeAgent(BaseAgent):
    def run(self, baseline_result: dict[str, Any], specialist_result: dict[str, Any], evidence_summary: dict[str, Any]) -> dict[str, Any]:
        coverage_hint = []
        if evidence_summary.get("numeric", {}).get("high_reliability_items"):
            coverage_hint.append("numeric")
        if evidence_summary.get("text", {}).get("items"):
            coverage_hint.append("text")
        if evidence_summary.get("vision", {}).get("items"):
            coverage_hint.append("vision")

        specialist_meta = specialist_result.get("details", {}).get("pipeline_meta", {})
        baseline_meta = baseline_result.get("details", {}).get("pipeline_meta", {})
        findings = [
            "Specialist pipeline modality bazli evidence kullandigi icin baseline'a gore daha izlenebilir gorunuyor."
            if len(coverage_hint) >= 2
            else "Kapsam tek modality agirlikli oldugu icin specialist avantaji sinirli.",
            "Privacy filtresi ciktilarda korunmali; maskelenmis alanlar yeniden aciga cikmamali.",
            "Hallucination riski, evidence ile desteklenmeyen ek klinik yorumlarda artabilir.",
        ]
        if specialist_meta.get("filtered_low_value_count", 0) > baseline_meta.get("filtered_low_value_count", 0):
            findings.append("Specialist akisi dusuk degerli numeric itemlari filtreledigi icin klinik odak artti.")
        if specialist_meta.get("signal_count", 0):
            findings.append(f"Rule-based signal engine specialist akista {specialist_meta['signal_count']} sinyal urettigi icin yorum daha yapilandirilmis.")

        summary = " ".join(findings) + f" {DISCLAIMER}"
        prompt = (
            "Baseline ve specialist ciktilari arasinda tutarlilik, privacy ve klinik fayda acisindan karar ver:\n"
            f"Baseline: {baseline_result.get('output_text', '')[:500]}\n"
            f"Specialist: {specialist_result.get('output_text', '')[:500]}"
        )
        return {
            "agent_name": "JudgeAgent",
            "route": self.route_info(),
            "summary": summary,
            "findings": findings,
            "evidence": evidence_summary,
            "limitations": ["Judge degerlendirmesi mevcut evidence ve model ciktilariyla sinirlidir."],
            "stats": {
                "baseline_filtered_low_value_count": baseline_meta.get("filtered_low_value_count", 0),
                "specialist_filtered_low_value_count": specialist_meta.get("filtered_low_value_count", 0),
                "specialist_signal_count": specialist_meta.get("signal_count", 0),
            },
            "model_note": self._model_note(prompt),
        }


def build_agents(base_dir: Path, settings: dict[str, Any]) -> dict[str, BaseAgent]:
    _ = base_dir
    resolved = settings.get("resolved_models", {})
    role_routes = resolved.get("role_routes", {})

    def make_client(role: str) -> tuple[LLMClient, dict[str, Any]]:
        route = role_routes.get(
            role,
            {
                "provider": resolved.get("selected_provider", settings.get("llm_provider", "mock")),
                "model": resolved.get("selected_model", settings.get("llm_model", "demo-model")),
                "reason": "single-model fallback",
            },
        )
        return LLMClient(provider=route["provider"], model_name=route["model"]), route

    baseline_client, baseline_route = make_client("baseline")
    numeric_client, numeric_route = make_client("numeric_agent")
    text_client, text_route = make_client("text_agent")
    vision_client, vision_route = make_client("vision_agent")
    fusion_client, fusion_route = make_client("fusion_agent")
    judge_client, judge_route = make_client("judge_agent")

    return {
        "numeric_agent": NumericAgent(numeric_client, "numeric_agent", numeric_route),
        "text_agent": TextAgent(text_client, "text_agent", text_route),
        "vision_agent": VisionAgent(vision_client, "vision_agent", vision_route),
        "fusion_agent": FusionAgent(fusion_client, "fusion_agent", fusion_route),
        "judge_agent": JudgeAgent(judge_client, "judge_agent", judge_route),
        "baseline_client": baseline_client,
        "baseline_route": baseline_route,
    }
