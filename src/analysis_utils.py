from __future__ import annotations

from typing import Any

from src.evidence import (
    build_final_interpretation_from_evidence,
    build_numeric_interpretation,
    build_patient_bundle,
    build_text_interpretation,
    build_vision_interpretation,
)
from src.utils import DISCLAIMER, build_report_sections, summarize_modalities


def build_patient_summary(patient: dict[str, Any] | None, records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "patient_label": patient.get("patient_label", "Hasta") if patient else "Hasta",
            "source_overview": "Kayıt bulunamadı.",
            "record_count": 0,
            "modality_summary": {},
            "medical_summary": "Bu hasta için analiz edilebilir kayıt bulunamadı.",
            "clinical_highlights": [],
            "missing_modalities": ["text", "numeric", "vision"],
            "safe_note": DISCLAIMER,
        }

    bundle = build_patient_bundle(records, patient)
    numeric = build_numeric_interpretation(bundle["extracted_evidence"]["numeric"])
    text = build_text_interpretation(bundle["extracted_evidence"]["text"])
    vision = build_vision_interpretation(bundle["extracted_evidence"]["vision"])
    missing_modalities = []
    if not bundle["extracted_evidence"]["text"]["items"]:
        missing_modalities.append("text")
    if not bundle["extracted_evidence"]["numeric"]["items"]:
        missing_modalities.append("numeric")
    if not bundle["extracted_evidence"]["vision"]["items"]:
        missing_modalities.append("vision")

    return {
        "patient_label": bundle["patient_label"],
        "source_overview": ", ".join(sorted({record.get("source_name", "-") for record in records})),
        "record_count": len(records),
        "modality_summary": summarize_modalities(records),
        "document_types": sorted({record.get("document_type", "-") for record in records}),
        "medical_summary": " ".join([numeric, text, vision]),
        "clinical_highlights": [numeric, text, vision],
        "missing_modalities": missing_modalities,
        "safe_note": DISCLAIMER,
    }


def build_evidence_payload(records: list[dict[str, Any]], patient: dict[str, Any] | None = None) -> dict[str, Any]:
    bundle = build_patient_bundle(records, patient)
    return {
        "text": bundle["extracted_evidence"]["text"],
        "numeric": bundle["extracted_evidence"]["numeric"],
        "vision": bundle["extracted_evidence"]["vision"],
        "compact": bundle["compact_evidence"],
    }


def build_structured_sections(
    records: list[dict[str, Any]],
    generated_text: str,
    pipeline_name: str,
    text_summary: str,
    numeric_summary: str,
    vision_summary: str,
    findings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    sections = build_report_sections(records, generated_text, pipeline_name)
    sections["text_insights"] = [text_summary] if text_summary else sections["text_insights"]
    sections["numeric_insights"] = [numeric_summary] if numeric_summary else sections["numeric_insights"]
    sections["vision_insights"] = [vision_summary] if vision_summary else sections["vision_insights"]
    sections["main_findings"] = findings or sections["main_findings"]
    sections["limitations"] = limitations or sections["limitations"]
    return sections


def compose_final_interpretation(
    patient_summary: dict[str, Any],
    text_result: dict[str, Any] | None,
    numeric_result: dict[str, Any] | None,
    vision_result: dict[str, Any] | None,
    fusion_result: dict[str, Any] | None,
    judge_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = build_final_interpretation_from_evidence(
        {
            "patient_label": patient_summary.get("patient_label", "Hasta"),
            "extracted_evidence": {
                "numeric": {"items": [], "summaries": {}},
                "text": {"items": [], "themes": {}},
                "vision": {"items": [], "available": False},
            },
        }
    )
    base["general_summary"] = patient_summary.get("medical_summary", base["general_summary"])
    base["main_points"] = list(patient_summary.get("clinical_highlights", []))[:3] or base["main_points"]
    base["text_insight"] = (text_result or {}).get("summary", base["text_insight"])
    base["numeric_insight"] = (numeric_result or {}).get("summary", base["numeric_insight"])
    base["vision_insight"] = (vision_result or {}).get("summary", base["vision_insight"])
    base["fusion_summary"] = (fusion_result or {}).get("summary", base["fusion_summary"])
    base["judge_summary"] = (judge_result or {}).get("summary", "")
    if patient_summary.get("missing_modalities"):
        base["limitations"] = [f"{item} modality sınırlı." for item in patient_summary["missing_modalities"]]
    return base
