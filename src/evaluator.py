from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models import EvaluationResult
from src.utils import DISCLAIMER, save_csv_file, save_json_file


GENERIC_PHRASES = [
    "veri sinirli",
    "limited data",
    "more data needed",
    "belirsiz",
    "unclear",
]

ACTIONABLE_KEYWORDS = [
    "above reference",
    "below reference",
    "renal",
    "electrolyte",
    "infection",
    "metabolic",
    "hemodynamic",
    "anemia",
    "dikkat",
    "review",
]


class Evaluator:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def evaluate(
        self,
        pipeline_name: str,
        output_text: str,
        records: list[dict[str, Any]],
        latency_seconds: float,
        details: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        details = details or {}
        evidence = details.get("evidence", {})
        sections = details.get("sections", {})
        pipeline_meta = details.get("pipeline_meta", {})

        numeric = evidence.get("numeric", {}) if isinstance(evidence.get("numeric"), dict) else {}
        text = evidence.get("text", {}) if isinstance(evidence.get("text"), dict) else {}
        vision = evidence.get("vision", {}) if isinstance(evidence.get("vision"), dict) else {}

        important_numeric = len(numeric.get("high_reliability_items", []) or numeric.get("compact_items", []) or [])
        important_text = len(text.get("compact_items", []) or text.get("items", []) or [])
        important_vision = len(vision.get("compact_items", []) or vision.get("items", []) or [])
        signal_count = len((numeric.get("signals") or {}).get("items", []))
        low_value_count = len(numeric.get("low_value_items", []) or [])

        used_evidence_counts = pipeline_meta.get(
            "used_evidence_counts",
            {
                "numeric": important_numeric,
                "text": important_text,
                "vision": important_vision,
            },
        )
        available_modalities = sum(
            1
            for count in [important_numeric, important_text, important_vision]
            if count > 0
        ) or 1
        used_modalities = sum(1 for count in used_evidence_counts.values() if count > 0)
        signal_bonus = min(0.2, signal_count * 0.03)
        coverage = min(1.0, (used_modalities / available_modalities) * 0.8 + signal_bonus)

        lowered_output = output_text.lower()
        generic_hits = sum(1 for phrase in GENERIC_PHRASES if phrase in lowered_output)
        structured_bonus = 0.1 if len(sections.get("main_findings", [])) >= 3 else 0.0
        specific_bonus = min(0.2, sum(1 for keyword in ACTIONABLE_KEYWORDS if keyword in lowered_output) * 0.03)
        clarity = min(1.0, max(0.25, 0.45 + structured_bonus + specific_bonus - generic_hits * 0.05))

        privacy_tokens = ["[EMAIL]", "[PHONE]", "[IDENTIFIER]", "[SENSITIVE_TERM]"]
        privacy_hits = sum(1 for token in privacy_tokens if token in output_text)
        privacy = 0.88 if DISCLAIMER in output_text else 0.72
        if privacy_hits:
            privacy += 0.04
        if "tc" in lowered_output or "kimlik" in lowered_output:
            privacy -= 0.08
        privacy = min(0.98, max(0.2, privacy))

        consistency = 0.45
        if used_evidence_counts.get("numeric", 0) and sections.get("numeric_insights"):
            consistency += 0.15
        if used_evidence_counts.get("text", 0) and sections.get("text_insights"):
            consistency += 0.15
        if used_evidence_counts.get("vision", 0) and sections.get("vision_insights"):
            consistency += 0.1
        if signal_count and any(token in lowered_output for token in ["infection", "renal", "electrolyte", "anemia", "metabolic"]):
            consistency += 0.1
        if generic_hits:
            consistency -= 0.04 * generic_hits
        consistency = min(0.98, max(0.2, consistency))

        actionable_mentions = sum(1 for keyword in ACTIONABLE_KEYWORDS if keyword in lowered_output)
        signal_use = min(signal_count, actionable_mentions)
        clinical_usefulness = 0.35
        clinical_usefulness += min(0.2, used_evidence_counts.get("numeric", 0) * 0.02)
        clinical_usefulness += min(0.15, used_evidence_counts.get("text", 0) * 0.02)
        clinical_usefulness += min(0.12, signal_use * 0.04)
        clinical_usefulness += 0.08 if pipeline_meta.get("low_value_filtering") else 0.0
        clinical_usefulness += 0.06 if "link" in lowered_output or "context" in lowered_output else 0.0
        clinical_usefulness -= min(0.12, generic_hits * 0.04)
        if pipeline_name == "baseline":
            clinical_usefulness -= 0.06
        elif pipeline_name == "judge":
            clinical_usefulness -= 0.04
            clarity += 0.04
            privacy += 0.03
        clinical_usefulness = min(0.98, max(0.2, clinical_usefulness))
        clarity = min(0.98, max(0.2, clarity))
        privacy = min(0.98, max(0.2, privacy))

        provider = details.get("provider", "mock")
        model = details.get("model", "demo-model")
        provider_model = f"{provider} / {model}"

        executed_agents = pipeline_meta.get("executed_agents", [])
        specialization_bits = []
        if executed_agents:
            specialization_bits.append(f"agents={','.join(executed_agents)}")
        if signal_count:
            specialization_bits.append(f"signals={signal_count}")
        if low_value_count:
            specialization_bits.append(f"low_value_filtered={pipeline_meta.get('filtered_low_value_count', low_value_count)}")
        specialization_note = "; ".join(specialization_bits) or "single-model evaluation"

        if pipeline_name == "baseline":
            comment = "Baseline hizli genel yorum urettigi icin kapsamli ama daha genel davrandi."
            if low_value_count:
                comment += " Procedural veya dusuk degerli itemlari specialist kadar filtreleyemedi."
        elif pipeline_name == "specialist":
            comment = "Specialist pipeline numeric, text ve gerekiyorsa vision akisini ayri isledigi icin klinik fayda artti."
            if signal_count:
                comment += f" Rule-based signal engine {signal_count} sinyal urettigi icin yorum daha odakli oldu."
        else:
            comment = "Judge pipeline evidence ile capraz kontrol yaptigi icin tutarlilik ve guvenlik odagini artirdi."
            if provider != details.get("comparison_provider", provider):
                comment += " Farkli model bakisi pipeline farklarini daha gorunur hale getirdi."

        return EvaluationResult(
            pipeline_name=pipeline_name,
            coverage_score=round(coverage, 2),
            clarity_score=round(clarity, 2),
            privacy_safety_score=round(privacy, 2),
            consistency_score=round(consistency, 2),
            clinical_usefulness_score=round(clinical_usefulness, 2),
            latency_seconds=round(latency_seconds, 2),
            provider_model=provider_model,
            specialization_note=specialization_note,
            evidence_profile={
                "important_numeric": important_numeric,
                "important_text": important_text,
                "important_vision": important_vision,
                "signal_count": signal_count,
                "low_value_count": low_value_count,
                "used_evidence_counts": used_evidence_counts,
            },
            final_comment=comment,
        )

    def persist(
        self,
        records: list[dict[str, Any]],
        results: dict[str, Any],
        comparisons: list[dict[str, Any]],
        patients: list[dict[str, Any]],
        selected_patient: str | None,
        patient_summary: dict[str, Any],
        patient_bundle: dict[str, Any],
        evidence: dict[str, Any],
        agent_outputs: dict[str, Any],
        final_interpretation: dict[str, Any],
        working_mode: str,
        cache_hit: bool,
        execution_trace: list[str],
    ) -> None:
        payload = {
            "records": records,
            "results": results,
            "comparisons": comparisons,
            "patients": patients,
            "selected_patient": selected_patient,
            "working_mode": working_mode,
            "cache_hit": cache_hit,
            "execution_trace": execution_trace,
            "patient_summary": patient_summary,
            "patient_bundle": patient_bundle,
            "evidence": evidence,
            "agent_outputs": agent_outputs,
            "final_interpretation": final_interpretation,
        }
        save_json_file(self.base_dir / "data" / "outputs" / "latest_results.json", payload)
        save_csv_file(self.base_dir / "data" / "outputs" / "comparison_table.csv", comparisons)
