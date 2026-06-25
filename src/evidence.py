from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from src.utils import DISCLAIMER, short_text


LAB_CATEGORY_MAP = {
    "hemoglobin": "CBC / hematology",
    "hematocrit": "CBC / hematology",
    "platelet": "CBC / hematology",
    "wbc": "CBC / hematology",
    "white blood": "CBC / hematology",
    "rbc": "CBC / hematology",
    "sodium": "electrolytes",
    "potassium": "electrolytes",
    "chloride": "electrolytes",
    "bicarbonate": "electrolytes",
    "co2": "electrolytes",
    "creatinine": "renal function",
    "urea": "renal function",
    "bun": "renal function",
    "egfr": "renal function",
    "alt": "liver function",
    "ast": "liver function",
    "bilirubin": "liver function",
    "alkaline phosphatase": "liver function",
    "glucose": "metabolic",
    "a1c": "metabolic",
    "lactate": "metabolic",
    "pt": "coagulation",
    "inr": "coagulation",
    "ptt": "coagulation",
    "crp": "infection / inflammation",
    "procalcitonin": "infection / inflammation",
    "temperature": "vital signs",
    "heart rate": "vital signs",
    "respiratory rate": "vital signs",
    "blood pressure": "vital signs",
    "spo2": "respiratory",
    "oxygen saturation": "respiratory",
    "weight": "bmi / nutrition",
    "height": "bmi / nutrition",
    "bmi": "bmi / nutrition",
}

LOW_VALUE_TOKENS = [
    "alarm",
    "waveform",
    "calibration",
    "line tip",
    "art line",
    "pad",
    "sensor",
    "tracing",
    "quality",
    "position",
    "device",
    "program",
    "resistance",
    "impedance",
]

HIGH_RELEVANCE_GROUPS = {
    "CBC / hematology",
    "electrolytes",
    "renal function",
    "liver function",
    "metabolic",
    "coagulation",
    "infection / inflammation",
    "vital signs",
    "respiratory",
    "bmi / nutrition",
}


def _table(record: dict[str, Any]) -> str:
    return str(record.get("source_table") or record.get("filename", "")).lower().replace(".csv", "").replace(".gz", "")


def _rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    parsed = record.get("parsed_values", {})
    if isinstance(parsed, dict) and isinstance(parsed.get("rows"), list):
        return [row for row in parsed["rows"] if isinstance(row, dict)]
    return []


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


def _to_float(value: Any) -> float | None:
    text = _clean_text(value).replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def _parse_time(value: Any) -> datetime | None:
    text = _clean_text(value)
    if not text:
        return None
    candidates = [text, text.replace(" ", "T")]
    for candidate in candidates:
        try:
            return datetime.fromisoformat(candidate)
        except Exception:
            continue
    return None


def _safe_reference_bounds(low: Any, high: Any) -> tuple[float | None, float | None, str]:
    low_val = _to_float(low)
    high_val = _to_float(high)
    if low_val is None and high_val is None:
        return None, None, "reference unavailable"
    if low_val is not None and high_val is not None and low_val <= high_val:
        return low_val, high_val, "reference parsed"
    if low_val is not None and high_val is None:
        return low_val, None, "lower bound only"
    if low_val is None and high_val is not None:
        return None, high_val, "upper bound only"
    return None, None, "reference parse failed"


def _patient_selector(patient_id: str) -> tuple[str | None, str | None]:
    if ":" not in str(patient_id):
        return None, str(patient_id)
    key, value = str(patient_id).split(":", 1)
    return key, value


def _row_matches_patient(row: dict[str, Any], patient_id: str) -> bool:
    selector_key, selector_value = _patient_selector(patient_id)
    if not selector_key:
        return True
    row_value = row.get(selector_key)
    if row_value is None or str(row_value).lower() == "nan":
        return False
    return str(row_value) == selector_value


def build_reference_maps(records: list[dict[str, Any]]) -> dict[str, Any]:
    d_labitems: dict[str, dict[str, Any]] = {}
    d_items: dict[str, dict[str, Any]] = {}
    d_icd_diagnoses: dict[str, str] = {}
    d_icd_procedures: dict[str, str] = {}

    for record in records:
        table = _table(record)
        for row in _rows(record):
            if table == "d_labitems":
                d_labitems[str(row.get("itemid"))] = row
            elif table == "d_items":
                d_items[str(row.get("itemid"))] = row
            elif table == "d_icd_diagnoses":
                d_icd_diagnoses[f"{row.get('icd_code')}|{row.get('icd_version')}"] = _clean_text(row.get("long_title"))
            elif table == "d_icd_procedures":
                d_icd_procedures[f"{row.get('icd_code')}|{row.get('icd_version')}"] = _clean_text(row.get("long_title"))

    return {
        "d_labitems": d_labitems,
        "d_items": d_items,
        "d_icd_diagnoses": d_icd_diagnoses,
        "d_icd_procedures": d_icd_procedures,
    }


def _guess_group(test_name: str, fallback_category: str = "") -> str:
    haystack = f"{test_name} {fallback_category}".lower()
    for token, group in LAB_CATEGORY_MAP.items():
        if token in haystack:
            return group
    return "other clinical measures"


def _clinical_relevance(test_name: str, group: str, source_table: str) -> tuple[str, str]:
    name_lower = test_name.lower()
    if any(token in name_lower for token in LOW_VALUE_TOKENS):
        return "low", "technical or procedural item"
    if group in HIGH_RELEVANCE_GROUPS:
        return "high", "clinically interpretable measurement"
    if source_table == "chartevents":
        return "low", "chart item lacks strong clinical specificity"
    return "medium", "usable but limited clinical context"


def _reliability_score(
    *,
    test_name: str,
    value: float | None,
    unit: str,
    ref_status: str,
    timestamp: str,
    clinical_relevance: str,
) -> tuple[float, str]:
    score = 0.2
    reasons: list[str] = []
    if len(test_name.strip()) >= 3 and "item " not in test_name.lower():
        score += 0.2
        reasons.append("named test")
    else:
        reasons.append("generic item label")
    if value is not None:
        score += 0.2
        reasons.append("numeric value present")
    if unit:
        score += 0.1
        reasons.append("unit present")
    if ref_status in {"reference parsed", "lower bound only", "upper bound only"}:
        score += 0.15
        reasons.append(ref_status)
    if timestamp:
        score += 0.1
        reasons.append("timestamp present")
    if clinical_relevance == "high":
        score += 0.15
    elif clinical_relevance == "medium":
        score += 0.05
    else:
        score -= 0.1
    return max(0.0, min(1.0, round(score, 2))), ", ".join(reasons)


def _trend_note(previous_value: float | None, current_value: float | None) -> str:
    if previous_value is None or current_value is None:
        return "trend unavailable"
    if current_value > previous_value:
        return "rising vs prior measurement"
    if current_value < previous_value:
        return "falling vs prior measurement"
    return "stable vs prior measurement"


def _abnormal_flag(value: float | None, ref_low: float | None, ref_high: float | None, raw_flag: str, relevance: str) -> str:
    if value is None:
        return "value unavailable"
    if ref_low is not None and value < ref_low:
        return "below reference"
    if ref_high is not None and value > ref_high:
        return "above reference"
    cleaned_flag = raw_flag.strip().lower()
    if cleaned_flag in {"abnormal", "high", "low"} and relevance != "low":
        return cleaned_flag
    return "within expected range"


def _reference_text(item: dict[str, Any]) -> str:
    ref_low = item.get("ref_low")
    ref_high = item.get("ref_high")
    status = item.get("reference_status", "reference unavailable")
    if ref_low is None and ref_high is None:
        return "Reference unavailable"
    if ref_low is not None and ref_high is not None:
        return f"{ref_low} - {ref_high}"
    if ref_low is not None:
        return f">= {ref_low}"
    if ref_high is not None:
        return f"<= {ref_high}"
    return status


def _evidence_priority(item: dict[str, Any]) -> tuple[float, float]:
    abnormal_bonus = 1.0 if item.get("abnormal_flag") not in {"within expected range", "value unavailable"} else 0.0
    reliability = float(item.get("reliability_score", 0.0))
    value = abs(float(item.get("value", 0) or 0))
    return abnormal_bonus + reliability, value


def _compress_numeric_items(items: list[dict[str, Any]], per_category: int = 5) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item.get("clinical_group", "other clinical measures")].append(item)

    compact: list[dict[str, Any]] = []
    for category, category_items in grouped.items():
        ranked = sorted(category_items, key=_evidence_priority, reverse=True)
        compact.extend(ranked[:per_category])
    return compact


def _compress_text_items(items: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(items, key=lambda item: (item.get("importance") == "high", len(str(item.get("excerpt", "")))), reverse=True)
    return ranked[:limit]


def _compress_vision_items(items: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    return items[:limit]


def _build_signal(
    signal_name: str,
    severity: str,
    evidence_items: list[dict[str, Any]],
    text_context: list[str],
    note: str,
    confidence: float,
) -> dict[str, Any]:
    return {
        "signal_name": signal_name,
        "severity": severity,
        "evidence_count": len(evidence_items),
        "supporting_tests": [item.get("test_name") for item in evidence_items[:5]],
        "supporting_values": [
            f"{item.get('test_name')}: {item.get('value')} {item.get('unit')}".strip()
            for item in evidence_items[:5]
        ],
        "supporting_text_context": text_context[:3],
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "concise_rule_based_note": note,
        "provenance": [
            {
                "source_table": item.get("source_table"),
                "test_name": item.get("test_name"),
                "timestamp": item.get("timestamp"),
            }
            for item in evidence_items[:5]
        ],
    }


def extract_numeric_evidence(records: list[dict[str, Any]], patient_id: str) -> dict[str, Any]:
    lookups = build_reference_maps(records)
    evidence: list[dict[str, Any]] = []

    for record in records:
        table = _table(record)
        if table not in {"labevents", "chartevents", "omr"}:
            continue

        for row in _rows(record):
            if not _row_matches_patient(row, patient_id):
                continue

            row_patient = str(row.get("subject_id") or row.get("patient_id") or patient_id)
            timestamp = _clean_text(row.get("charttime") or row.get("storetime") or row.get("chartdate"))

            if table == "labevents":
                item = lookups["d_labitems"].get(str(row.get("itemid")), {})
                test_name = _clean_text(item.get("label")) or _clean_text(row.get("comments")) or f"Lab item {row.get('itemid')}"
                value = _to_float(row.get("valuenum"))
                if value is None:
                    continue
                ref_low, ref_high, ref_status = _safe_reference_bounds(row.get("ref_range_lower"), row.get("ref_range_upper"))
                unit = _clean_text(row.get("valueuom"))
                group = _guess_group(test_name, _clean_text(item.get("category")))
                relevance, relevance_reason = _clinical_relevance(test_name, group, table)
                abnormal = _abnormal_flag(value, ref_low, ref_high, _clean_text(row.get("flag")), relevance)
                reliability, reliability_reason = _reliability_score(
                    test_name=test_name,
                    value=value,
                    unit=unit,
                    ref_status=ref_status,
                    timestamp=timestamp,
                    clinical_relevance=relevance,
                )
                evidence.append(
                    {
                        "patient_id": row_patient,
                        "test_name": test_name,
                        "category": group,
                        "clinical_group": group,
                        "value": value,
                        "unit": unit,
                        "ref_low": ref_low,
                        "ref_high": ref_high,
                        "reference_status": ref_status,
                        "reference_text": "",
                        "abnormal_flag": abnormal,
                        "trend": "trend unavailable",
                        "evidence_note": abnormal,
                        "timestamp": timestamp,
                        "source_table": table,
                        "reliability_score": reliability,
                        "clinical_relevance": relevance,
                        "item_quality_reason": f"{relevance_reason}; {reliability_reason}",
                    }
                )
            elif table == "chartevents":
                item = lookups["d_items"].get(str(row.get("itemid")), {})
                test_name = _clean_text(item.get("label")) or f"Chart item {row.get('itemid')}"
                value = _to_float(row.get("valuenum"))
                if value is None:
                    continue
                ref_low, ref_high, ref_status = _safe_reference_bounds(item.get("lownormalvalue"), item.get("highnormalvalue"))
                unit = _clean_text(row.get("valueuom")) or _clean_text(item.get("unitname"))
                group = _guess_group(test_name, _clean_text(item.get("category")))
                relevance, relevance_reason = _clinical_relevance(test_name, group, table)
                abnormal = _abnormal_flag(value, ref_low, ref_high, "", relevance)
                reliability, reliability_reason = _reliability_score(
                    test_name=test_name,
                    value=value,
                    unit=unit,
                    ref_status=ref_status,
                    timestamp=timestamp,
                    clinical_relevance=relevance,
                )
                evidence.append(
                    {
                        "patient_id": row_patient,
                        "test_name": test_name,
                        "category": group,
                        "clinical_group": group,
                        "value": value,
                        "unit": unit,
                        "ref_low": ref_low,
                        "ref_high": ref_high,
                        "reference_status": ref_status,
                        "reference_text": "",
                        "abnormal_flag": abnormal,
                        "trend": "trend unavailable",
                        "evidence_note": abnormal,
                        "timestamp": timestamp,
                        "source_table": table,
                        "reliability_score": reliability,
                        "clinical_relevance": relevance,
                        "item_quality_reason": f"{relevance_reason}; {reliability_reason}",
                    }
                )
            elif table == "omr":
                test_name = _clean_text(row.get("result_name")) or "OMR"
                value = _to_float(row.get("result_value"))
                if value is None:
                    continue
                group = _guess_group(test_name)
                relevance, relevance_reason = _clinical_relevance(test_name, group, table)
                reliability, reliability_reason = _reliability_score(
                    test_name=test_name,
                    value=value,
                    unit="",
                    ref_status="reference unavailable",
                    timestamp=timestamp,
                    clinical_relevance=relevance,
                )
                evidence.append(
                    {
                        "patient_id": row_patient,
                        "test_name": test_name,
                        "category": group,
                        "clinical_group": group,
                        "value": value,
                        "unit": "",
                        "ref_low": None,
                        "ref_high": None,
                        "reference_status": "reference unavailable",
                        "reference_text": "",
                        "abnormal_flag": "trend-only measurement",
                        "trend": "trend unavailable",
                        "evidence_note": "longitudinal body measurement",
                        "timestamp": timestamp,
                        "source_table": table,
                        "reliability_score": reliability,
                        "clinical_relevance": relevance,
                        "item_quality_reason": f"{relevance_reason}; {reliability_reason}",
                    }
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        grouped[f"{item['test_name']}::{item.get('unit', '')}"].append(item)

    for items in grouped.values():
        items.sort(key=lambda item: _parse_time(item.get("timestamp")) or datetime.min)
        previous = None
        abnormal_count = 0
        for item in items:
            current = _to_float(item.get("value"))
            item["trend"] = _trend_note(previous, current)
            if item["abnormal_flag"] not in {"within expected range", "value unavailable", "trend-only measurement"}:
                abnormal_count += 1
            if abnormal_count >= 2 and item["abnormal_flag"] not in {"within expected range", "value unavailable"}:
                item["evidence_note"] = f"{item['evidence_note']}; repeated abnormality"
            item["reference_text"] = _reference_text(item)
            previous = current

    high_reliability_items = [
        item for item in evidence
        if item["clinical_relevance"] != "low" and item["reliability_score"] >= 0.55
    ]
    low_value_items = [
        item for item in evidence
        if item["clinical_relevance"] == "low" or item["reliability_score"] < 0.55
    ]
    abnormal_items = [
        item for item in high_reliability_items
        if item["abnormal_flag"] not in {"within expected range", "value unavailable", "trend-only measurement"}
    ]
    recent_vitals = sorted(
        [item for item in high_reliability_items if item["clinical_group"] == "vital signs"],
        key=lambda item: _parse_time(item.get("timestamp")) or datetime.min,
        reverse=True,
    )
    repeated_abnormalities = [item for item in abnormal_items if "repeated abnormality" in str(item.get("evidence_note", ""))]

    grouped_counts: dict[str, int] = defaultdict(int)
    for item in abnormal_items:
        grouped_counts[item["clinical_group"]] += 1

    compact_items = _compress_numeric_items(high_reliability_items, per_category=5)
    summaries = {
        "top_abnormal_labs": [f"{item['test_name']} {item['abnormal_flag']} ({item['value']} {item['unit']})".strip() for item in abnormal_items[:6]],
        "renal_signals": [f"{item['test_name']} {item['abnormal_flag']} ({item['value']} {item['unit']})".strip() for item in abnormal_items if item["clinical_group"] == "renal function"][:5],
        "electrolyte_signals": [f"{item['test_name']} {item['abnormal_flag']} ({item['value']} {item['unit']})".strip() for item in abnormal_items if item["clinical_group"] == "electrolytes"][:5],
        "infection_signals": [f"{item['test_name']} {item['abnormal_flag']} ({item['value']} {item['unit']})".strip() for item in abnormal_items if item["clinical_group"] in {"CBC / hematology", "infection / inflammation", "vital signs"}][:5],
        "metabolic_signals": [f"{item['test_name']} {item['abnormal_flag']} ({item['value']} {item['unit']})".strip() for item in abnormal_items if item["clinical_group"] == "metabolic"][:5],
        "hemodynamic_signals": [f"{item['test_name']} {item['value']} {item['unit']} ({item['trend']})".strip() for item in recent_vitals[:5]],
        "top_recent_vitals": [f"{item['test_name']} {item['value']} {item['unit']}".strip() for item in recent_vitals[:5]],
        "repeated_abnormalities": [f"{item['test_name']} {item['abnormal_flag']}" for item in repeated_abnormalities[:5]],
        "abnormal_lab_counts_by_category": dict(grouped_counts),
    }
    return {
        "items": evidence,
        "high_reliability_items": high_reliability_items,
        "low_value_items": low_value_items,
        "compact_items": compact_items,
        "summaries": summaries,
    }


def extract_text_evidence(records: list[dict[str, Any]], patient_id: str) -> dict[str, Any]:
    lookups = build_reference_maps(records)
    evidence: list[dict[str, Any]] = []

    for record in records:
        table = _table(record)
        rows = _rows(record)
        if table == "admissions":
            for row in rows[:25]:
                if not _row_matches_patient(row, patient_id):
                    continue
                excerpt = " | ".join(
                    _clean_text(row.get(key))
                    for key in ["admission_type", "admission_location", "discharge_location", "race", "insurance"]
                    if _clean_text(row.get(key))
                )
                if excerpt:
                    evidence.append(
                        {
                            "patient_id": str(row.get("subject_id") or patient_id),
                            "source_document": record.get("filename"),
                            "source_table": table,
                            "theme": "admission_context",
                            "excerpt": excerpt,
                            "importance": "high",
                            "evidence_note": "admission context extracted from structured data",
                        }
                    )
        elif table == "diagnoses_icd":
            for row in rows[:40]:
                if not _row_matches_patient(row, patient_id):
                    continue
                key = f"{row.get('icd_code')}|{row.get('icd_version')}"
                title = lookups["d_icd_diagnoses"].get(key, f"ICD {row.get('icd_code')}")
                evidence.append(
                    {
                        "patient_id": str(row.get("subject_id") or patient_id),
                        "source_document": record.get("filename"),
                        "source_table": table,
                        "theme": "diagnosis_context",
                        "excerpt": short_text(title, 160),
                        "importance": "high" if str(row.get("seq_num", "")) in {"1", "1.0"} else "medium",
                        "evidence_note": "diagnosis code mapped to clinical description",
                    }
                )
        elif table == "procedures_icd":
            for row in rows[:25]:
                if not _row_matches_patient(row, patient_id):
                    continue
                key = f"{row.get('icd_code')}|{row.get('icd_version')}"
                title = lookups["d_icd_procedures"].get(key, f"Procedure {row.get('icd_code')}")
                evidence.append(
                    {
                        "patient_id": str(row.get("subject_id") or patient_id),
                        "source_document": record.get("filename"),
                        "source_table": table,
                        "theme": "procedure_context",
                        "excerpt": short_text(title, 160),
                        "importance": "medium",
                        "evidence_note": "procedure context added to patient summary",
                    }
                )
        elif table == "drgcodes":
            for row in rows[:20]:
                if not _row_matches_patient(row, patient_id):
                    continue
                excerpt = _clean_text(row.get("description"))
                if excerpt:
                    evidence.append(
                        {
                            "patient_id": str(row.get("subject_id") or patient_id),
                            "source_document": record.get("filename"),
                            "source_table": table,
                            "theme": "text_themes",
                            "excerpt": short_text(excerpt, 160),
                            "importance": "medium",
                            "evidence_note": "drg description supports clinical grouping",
                        }
                    )
        elif table == "microbiologyevents":
            for row in rows[:25]:
                if not _row_matches_patient(row, patient_id):
                    continue
                parts = [row.get("test_name"), row.get("org_name"), row.get("interpretation"), row.get("comments")]
                excerpt = " | ".join(_clean_text(item) for item in parts if _clean_text(item))
                if excerpt:
                    evidence.append(
                        {
                            "patient_id": str(row.get("subject_id") or patient_id),
                            "source_document": record.get("filename"),
                            "source_table": table,
                            "theme": "microbiology_context",
                            "excerpt": short_text(excerpt, 180),
                            "importance": "high",
                            "evidence_note": "microbiology evidence may support infection context",
                        }
                    )
        elif record.get("modality") in {"text", "structured"} and table not in {
            "labevents", "chartevents", "datetimeevents", "omr", "inputevents", "outputevents", "d_items", "d_labitems",
        }:
            preview = record.get("extracted_summary") or short_text(record.get("raw_text", ""), 180)
            if preview:
                evidence.append(
                    {
                        "patient_id": str(record.get("patient_key") or patient_id),
                        "source_document": record.get("filename"),
                        "source_table": table,
                        "theme": "text_themes",
                        "excerpt": preview,
                        "importance": "medium",
                        "evidence_note": "clinical theme extracted from text document",
                    }
                )

    themes = defaultdict(int)
    for item in evidence:
        themes[item["theme"]] += 1

    compact_items = _compress_text_items(evidence, limit=5)
    summaries = {
        "diagnosis_context": [item["excerpt"] for item in compact_items if item["theme"] == "diagnosis_context"][:5],
        "admission_context": [item["excerpt"] for item in compact_items if item["theme"] == "admission_context"][:5],
        "procedure_context": [item["excerpt"] for item in compact_items if item["theme"] == "procedure_context"][:5],
        "microbiology_context": [item["excerpt"] for item in compact_items if item["theme"] == "microbiology_context"][:5],
        "text_themes": dict(themes),
    }
    return {"items": evidence, "compact_items": compact_items, "themes": dict(themes), "summaries": summaries}


def extract_vision_evidence(records: list[dict[str, Any]], patient_id: str) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for record in records:
        if record.get("modality") != "image":
            continue
        items.append(
            {
                "patient_id": patient_id,
                "source_document": record.get("filename"),
                "modality": record.get("modality"),
                "visual_summary": short_text(record.get("extracted_summary") or record.get("raw_text", ""), 180),
                "extracted_text_if_any": short_text(record.get("raw_text", ""), 140),
                "evidence_note": "visual health document or scanned report detected",
                "file_path": record.get("file_path"),
            }
        )
    compact_items = _compress_vision_items(items, limit=3)
    return {
        "items": items,
        "compact_items": compact_items,
        "available": bool(items),
        "summary": "vision modality unavailable" if not items else "visual evidence available",
    }


def build_clinical_signals(numeric_evidence: dict[str, Any], text_evidence: dict[str, Any]) -> dict[str, Any]:
    items = numeric_evidence.get("high_reliability_items", [])
    text_summaries = text_evidence.get("summaries", {})
    text_context = {
        "infection": text_summaries.get("microbiology_context", []) + text_summaries.get("diagnosis_context", []),
        "admission": text_summaries.get("admission_context", []),
        "procedure": text_summaries.get("procedure_context", []),
    }

    def by_name(*tokens: str) -> list[dict[str, Any]]:
        return [
            item for item in items
            if any(token in item.get("test_name", "").lower() for token in tokens)
            and item.get("abnormal_flag") not in {"within expected range", "value unavailable", "trend-only measurement"}
        ]

    def by_group(group: str) -> list[dict[str, Any]]:
        return [
            item for item in items
            if item.get("clinical_group") == group
            and item.get("abnormal_flag") not in {"within expected range", "value unavailable", "trend-only measurement"}
        ]

    signals: dict[str, Any] = {}

    anemia_items = by_name("hemoglobin", "hematocrit")
    if anemia_items:
        severity = "high" if any(item.get("abnormal_flag") == "below reference" for item in anemia_items) else "medium"
        signals["anemia_signal"] = _build_signal(
            "anemia_signal",
            severity,
            anemia_items,
            text_context["admission"],
            "Low hemoglobin or hematocrit may deserve review for anemia-related context.",
            0.65 + (0.1 if len(anemia_items) > 1 else 0.0),
        )

    infection_items = by_name("wbc", "white blood", "temperature", "crp", "lactate", "procalcitonin")
    if infection_items:
        confidence = 0.55 + min(0.25, len(infection_items) * 0.07) + (0.1 if text_context["infection"] else 0.0)
        severity = "high" if len(infection_items) >= 3 else "medium"
        signals["infection_signal"] = _build_signal(
            "infection_signal",
            severity,
            infection_items,
            text_context["infection"],
            "Combined inflammatory labs, WBC, temperature or microbiology context may support an infection or inflammation pattern.",
            confidence,
        )

    renal_items = by_name("creatinine", "urea", "bun", "egfr")
    if renal_items:
        signals["renal_signal"] = _build_signal(
            "renal_signal",
            "high" if len(renal_items) >= 2 else "medium",
            renal_items,
            text_context["admission"],
            "Creatinine, urea or related renal markers suggest attention to kidney function context.",
            0.62 + min(0.18, len(renal_items) * 0.08),
        )

    electrolyte_items = by_name("sodium", "potassium", "chloride", "bicarbonate", "co2")
    if electrolyte_items:
        signals["electrolyte_signal"] = _build_signal(
            "electrolyte_signal",
            "high" if len(electrolyte_items) >= 2 else "medium",
            electrolyte_items,
            text_context["admission"],
            "Electrolyte deviations may be clinically relevant for fluid or metabolic balance.",
            0.6 + min(0.18, len(electrolyte_items) * 0.08),
        )

    metabolic_items = by_name("glucose", "a1c", "lactate")
    if metabolic_items:
        signals["metabolic_signal"] = _build_signal(
            "metabolic_signal",
            "medium",
            metabolic_items,
            text_context["admission"],
            "Glucose or related metabolic markers may indicate metabolic control issues or physiologic stress.",
            0.58 + min(0.16, len(metabolic_items) * 0.08),
        )

    hemodynamic_items = by_name("heart rate", "blood pressure", "temperature")
    if hemodynamic_items:
        signals["hemodynamic_signal"] = _build_signal(
            "hemodynamic_signal",
            "medium",
            hemodynamic_items,
            text_context["admission"],
            "Vital sign changes may be relevant for hemodynamic monitoring.",
            0.55 + min(0.16, len(hemodynamic_items) * 0.08),
        )

    respiratory_items = by_name("respiratory rate", "spo2", "oxygen saturation")
    if respiratory_items:
        signals["respiratory_signal"] = _build_signal(
            "respiratory_signal",
            "medium",
            respiratory_items,
            text_context["admission"],
            "Respiratory measurements may indicate oxygenation or ventilation concerns.",
            0.57 + min(0.15, len(respiratory_items) * 0.08),
        )

    inflammation_items = by_group("infection / inflammation") + by_name("crp", "procalcitonin", "lactate")
    if inflammation_items:
        unique = {(item["test_name"], item.get("timestamp")): item for item in inflammation_items}
        signals["inflammation_signal"] = _build_signal(
            "inflammation_signal",
            "medium",
            list(unique.values()),
            text_context["infection"],
            "Inflammatory markers may support a systemic inflammation pattern.",
            0.6 + (0.1 if text_context["infection"] else 0.0),
        )

    bmi_items = by_name("bmi", "weight", "height")
    if bmi_items:
        signals["bmi_nutrition_signal"] = _build_signal(
            "bmi_nutrition_signal",
            "low",
            bmi_items,
            text_context["admission"],
            "Body measurements are available for nutrition or BMI-related context.",
            0.5 + min(0.15, len(bmi_items) * 0.08),
        )

    return {
        "items": list(signals.values()),
        "by_name": signals,
        "count": len(signals),
        "top_notes": [signal["concise_rule_based_note"] for signal in signals.values()][:6],
    }


def build_patient_bundle(records: list[dict[str, Any]], patient: dict[str, Any] | None) -> dict[str, Any]:
    patient_id = patient.get("patient_key", "patient_1") if patient else "patient_1"
    hadm_ids: set[str] = set()
    stay_ids: set[str] = set()

    for record in records:
        for row in _rows(record):
            if not _row_matches_patient(row, patient_id):
                continue
            if row.get("hadm_id") and str(row.get("hadm_id")).lower() != "nan":
                hadm_ids.add(str(row.get("hadm_id")))
            if row.get("stay_id") and str(row.get("stay_id")).lower() != "nan":
                stay_ids.add(str(row.get("stay_id")))

    numeric = extract_numeric_evidence(records, patient_id)
    text = extract_text_evidence(records, patient_id)
    vision = extract_vision_evidence(records, patient_id)
    signals = build_clinical_signals(numeric, text)
    numeric["signals"] = signals

    return {
        "patient_id": patient_id,
        "patient_label": patient.get("patient_label", "Hasta 1") if patient else "Hasta 1",
        "hadm_ids": sorted(hadm_ids),
        "stay_ids": sorted(stay_ids),
        "text_records": [record for record in records if record.get("modality") in {"text", "structured"}],
        "numeric_records": [record for record in records if record.get("parsed_values")],
        "vision_records": [record for record in records if record.get("modality") == "image"],
        "source_documents": [
            {
                "filename": record.get("filename"),
                "source_name": record.get("source_name"),
                "source_table": record.get("source_table"),
                "document_type": record.get("document_type"),
                "modality": record.get("modality"),
                "record_date": record.get("record_date"),
            }
            for record in records
            if record.get("patient_key") != "shared_context"
        ],
        "extracted_evidence": {
            "numeric": numeric,
            "text": text,
            "vision": vision,
        },
        "compact_evidence": {
            "numeric": numeric["compact_items"],
            "text": text["compact_items"],
            "vision": vision["compact_items"],
            "numeric_summary": numeric["summaries"],
            "text_summary": text["summaries"],
            "vision_summary": vision["summary"],
            "clinical_signals": signals["items"],
            "missing_modalities": [
                modality
                for modality, available in {
                    "numeric": bool(numeric["items"]),
                    "text": bool(text["items"]),
                    "vision": bool(vision["items"]),
                }.items()
                if not available
            ],
        },
        "privacy_status": {
            "filter_applied": all(record.get("privacy_applied") for record in records) if records else False,
            "masked_documents": sum(
                1
                for record in records
                if "[SENSITIVE_TERM]" in str(record.get("raw_text", "")) or "[IDENTIFIER]" in str(record.get("raw_text", ""))
            ),
            "note": "Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.",
        },
    }


def build_numeric_interpretation(numeric_evidence: dict[str, Any]) -> str:
    summaries = numeric_evidence.get("summaries", {})
    signals = numeric_evidence.get("signals", {}).get("items", [])
    sentences: list[str] = []
    if signals:
        ordered = sorted(signals, key=lambda item: (item.get("severity") == "high", item.get("confidence", 0)), reverse=True)
        sentences.append("Rule-based clinical signals: " + " | ".join(signal["concise_rule_based_note"] for signal in ordered[:3]))
    if summaries.get("top_abnormal_labs"):
        sentences.append("Top abnormal measurements: " + " | ".join(summaries["top_abnormal_labs"][:4]))
    if summaries.get("renal_signals"):
        sentences.append("Renal markers stand out in the available numeric evidence.")
    if summaries.get("electrolyte_signals"):
        sentences.append("Electrolyte deviations are present and may need contextual review.")
    if summaries.get("metabolic_signals"):
        sentences.append("Metabolic measurements show at least one notable deviation.")
    if summaries.get("hemodynamic_signals"):
        sentences.append("Recent vital signs provide hemodynamic context.")
    if not sentences:
        return "High reliability numeric evidence does not show a clear abnormal pattern for this patient."
    return " ".join(sentences)


def build_text_interpretation(text_evidence: dict[str, Any]) -> str:
    items = text_evidence.get("items", [])
    if not items:
        return "Strong text evidence is not available for this patient."
    themes = defaultdict(int)
    for item in items:
        themes[item.get("theme", "other")] += 1
    ordered = ", ".join(f"{theme} ({count})" for theme, count in sorted(themes.items(), key=lambda x: x[1], reverse=True)[:4])
    return f"Structured text context highlights these themes: {ordered}."


def build_vision_interpretation(vision_evidence: dict[str, Any]) -> str:
    items = vision_evidence.get("items", [])
    if not items:
        return "Visual modality is not available for this patient."
    return "Visual documents suggest: " + " | ".join(item.get("visual_summary", "-") for item in items[:3])


def build_final_interpretation_from_evidence(bundle: dict[str, Any]) -> dict[str, Any]:
    numeric = build_numeric_interpretation(bundle["extracted_evidence"]["numeric"])
    text = build_text_interpretation(bundle["extracted_evidence"]["text"])
    vision = build_vision_interpretation(bundle["extracted_evidence"]["vision"])
    signal_notes = bundle["extracted_evidence"]["numeric"].get("signals", {}).get("top_notes", [])
    main_points = [numeric, text, vision] + signal_notes[:2]
    return {
        "headline": f"Evidence-based interpretation for {bundle.get('patient_label', 'Hasta')}",
        "general_summary": " ".join(point for point in main_points if point),
        "main_points": [point for point in main_points if point],
        "text_insight": text,
        "numeric_insight": numeric,
        "vision_insight": vision,
        "fusion_summary": " ".join(point for point in main_points if point),
        "judge_summary": "",
        "limitations": [],
        "safe_note": DISCLAIMER,
    }
