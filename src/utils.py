from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".csv", ".csv.gz", ".json"}
ENABIZ_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
DATASET_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".csv", ".csv.gz", ".json"}
DISCLAIMER = "Bu cikti bilgilendirme amaclidir, tibbi tani degildir."


def ensure_project_structure(base_dir: Path) -> None:
    for relative_path in [
        "data/sources/enabiz_downloads",
        "data/sources/datasets/mimic_demo",
        "data/sources/datasets/chexpert",
        "data/sources/datasets/custom_real_dataset",
        "data/sources/vision_pairs",
        "data/sources/notes",
        "data/processed",
        "data/outputs",
        "data/models",
        "config",
        "src",
        "templates",
        "static",
    ]:
        (base_dir / relative_path).mkdir(parents=True, exist_ok=True)
    privacy_terms_path = base_dir / "config" / "privacy_terms.json"
    if not privacy_terms_path.exists():
        save_json_file(privacy_terms_path, {"sensitive_terms": []})


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def save_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_csv_file(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def now_iso() -> str:
    return datetime.utcnow().isoformat()


def make_record_id() -> str:
    return str(uuid.uuid4())


def stable_hash(payload: Any) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def guess_document_type(name_or_text: str) -> str:
    value = name_or_text.lower()
    mapping = {
        "tahlil": "lab_report",
        "hemogram": "lab_report",
        "biyokimya": "lab_report",
        "rapor": "medical_report",
        "epikriz": "epicrisis",
        "patoloji": "pathology",
        "radyoloji": "radiology",
        "mr": "radiology",
        "bt": "radiology",
        "recete": "prescription",
        "reçete": "prescription",
        "ilac": "prescription",
        "ilaç": "prescription",
        "mimic": "clinical_dataset",
        "chexpert": "imaging_dataset",
    }
    for key, document_type in mapping.items():
        if key in value:
            return document_type
    return "general_health_document"


def infer_modality(extension: str, raw_text: str) -> str:
    extension = extension.lower()
    if extension in {".png", ".jpg", ".jpeg"}:
        return "image"
    if extension == ".pdf":
        return "text" if raw_text.strip() else "image"
    if extension in {".csv", ".json"}:
        return "structured"
    return "text"


def extract_numeric_values(raw_text: str) -> dict[str, Any]:
    pairs = re.findall(r"([A-Za-zÇĞİÖŞÜçğıöşü ]{2,20})[:\-]?\s*([<>]?\d+[.,]?\d*)", raw_text)
    parsed: dict[str, Any] = {}
    for label, value in pairs[:20]:
        cleaned_label = " ".join(label.split()).strip()
        if cleaned_label:
            parsed[cleaned_label] = value.replace(",", ".")
    return parsed


def short_text(text: str, limit: int = 350) -> str:
    normalized = " ".join(text.split())
    return normalized[:limit] + ("..." if len(normalized) > limit else "")


def detect_supported_extension(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".csv.gz"):
        return ".csv.gz"
    return path.suffix.lower()


def is_supported_file(path: Path, supported_extensions: set[str]) -> bool:
    return path.is_file() and detect_supported_extension(path) in supported_extensions


def summarize_modalities(records: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for record in records:
        modality = str(record.get("modality", "unknown"))
        summary[modality] = summary.get(modality, 0) + 1
    return summary


def has_visual_content(records: list[dict[str, Any]]) -> bool:
    for record in records:
        modality = str(record.get("modality", ""))
        if modality == "image":
            return True
        if record.get("filename", "").lower().endswith(".pdf") and modality == "image":
            return True
    return False


PATIENT_KEYS = ("subject_id", "hadm_id", "stay_id", "patient_id", "encounter_id", "record_id")


def source_table_name(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".csv.gz"):
        return filename[:-7]
    suffix = Path(filename).suffix
    return filename[: -len(suffix)] if suffix else filename


def is_shared_reference_record(record: dict[str, Any]) -> bool:
    source_mode = str(record.get("source_mode", ""))
    if source_mode != "REAL_DATASET_SOURCE":
        return False
    source_table = str(record.get("source_table") or source_table_name(str(record.get("filename", "")))).lower()
    filename = str(record.get("filename", "")).lower()
    if source_table.startswith("d_"):
        return True
    if filename in {"readme.txt", "license.txt"}:
        return True
    return source_table in {"demo_subject_id"}


def extract_patient_key(record: dict[str, Any]) -> str | None:
    existing_key = record.get("patient_key")
    if existing_key:
        return str(existing_key)
    parsed = record.get("parsed_values", {})

    if isinstance(parsed, dict):
        for key in PATIENT_KEYS:
            value = parsed.get(key)
            if value:
                return f"{key}:{value}"
        rows = parsed.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    for key in PATIENT_KEYS:
                        value = row.get(key)
                        if value:
                            return f"{key}:{value}"

    raw_text = str(record.get("raw_text", ""))
    for key in PATIENT_KEYS:
        match = re.search(rf"{key}\s*[:=]\s*([A-Za-z0-9_-]+)", raw_text, flags=re.IGNORECASE)
        if match:
            return f"{key}:{match.group(1)}"
    return None


def extract_patient_keys(record: dict[str, Any]) -> list[str]:
    parsed = record.get("parsed_values", {})
    keys: list[str] = []
    if isinstance(parsed, dict):
        rows = parsed.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    for key_name in PATIENT_KEYS:
                        value = row.get(key_name)
                        if value and str(value).lower() != "nan":
                            normalized = f"{key_name}:{value}"
                            if normalized not in keys:
                                keys.append(normalized)
                            break
    fallback = extract_patient_key(record)
    if fallback and fallback not in keys:
        keys.append(fallback)
    return keys


def extract_record_date(record: dict[str, Any]) -> str | None:
    parsed = record.get("parsed_values", {})
    if isinstance(parsed, dict):
        for key in ("charttime", "admittime", "dischtime", "date", "study_date"):
            value = parsed.get(key)
            if value:
                return str(value)
        rows = parsed.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    for key in ("charttime", "admittime", "dischtime", "date", "study_date"):
                        value = row.get(key)
                        if value:
                            return str(value)
    return None


def assign_patient_groups(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered_keys: list[str] = []
    updated_records: list[dict[str, Any]] = []

    for record in records:
        if is_shared_reference_record(record):
            patient_key = "shared_context"
            patient_label = "Shared Context"
            patient_keys_in_record = ["shared_context"]
        else:
            patient_keys_in_record = extract_patient_keys(record) or ["patient_1"]
            for key in patient_keys_in_record:
                if key not in ordered_keys:
                    ordered_keys.append(key)
            patient_key = patient_keys_in_record[0]
            patient_label = f"Hasta {ordered_keys.index(patient_key) + 1}"
        updated = dict(record)
        updated["patient_key"] = patient_key
        updated["patient_label"] = patient_label
        updated["patient_keys_in_record"] = patient_keys_in_record
        updated["record_date"] = extract_record_date(record)
        updated_records.append(updated)

    patients: list[dict[str, Any]] = []
    for index, key in enumerate(ordered_keys, start=1):
        patient_records = [
            record for record in updated_records
            if key in record.get("patient_keys_in_record", []) or record.get("patient_key") == key
        ]
        if not patient_records:
            continue
        modality_counts = summarize_modalities(patient_records)
        doc_types = sorted({record.get("document_type", "unknown") for record in patient_records})
        patients.append(
            {
                "patient_key": key,
                "patient_label": f"Hasta {index}",
                "record_count": len(patient_records),
                "modalities": modality_counts,
                "document_types": doc_types,
            }
        )
    return updated_records, patients


def filter_records_by_patient(records: list[dict[str, Any]], selected_patient: str | None) -> list[dict[str, Any]]:
    if not selected_patient:
        return records
    return [
        record
        for record in records
        if (
            record.get("patient_key") in {selected_patient, "shared_context"}
            or selected_patient in record.get("patient_keys_in_record", [])
        )
    ]


def build_patient_summary(patient: dict[str, Any] | None, records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "patient_label": patient.get("patient_label", "Hasta") if patient else "Hasta",
            "source_overview": "Kayıt bulunamadı.",
            "record_count": 0,
            "modality_summary": {},
            "medical_summary": "Bu hasta için analiz edilebilir kayıt bulunamadı.",
            "safe_note": DISCLAIMER,
        }

    patient_label = patient.get("patient_label", "Hasta") if patient else "Hasta"
    source_names = sorted({record.get("source_name", "-") for record in records})
    modality_summary = summarize_modalities(records)
    numeric_count = sum(1 for record in records if record.get("parsed_values"))
    text_count = sum(1 for record in records if record.get("modality") in {"text", "structured"})
    image_count = sum(1 for record in records if record.get("modality") == "image")
    document_types = sorted({record.get("document_type", "-") for record in records})

    themes = []
    if text_count:
        themes.append("Metin tabanlı raporlar öne çıkıyor.")
    if numeric_count:
        themes.append("Sayısal verilerden izlenebilecek ölçümler mevcut.")
    if image_count:
        themes.append("Görsel veya taranmış belge içeriği bulunuyor.")
    if not image_count:
        themes.append("Görsel veri sınırlı veya yok.")

    return {
        "patient_label": patient_label,
        "source_overview": ", ".join(source_names),
        "record_count": len(records),
        "modality_summary": modality_summary,
        "document_types": document_types,
        "medical_summary": " ".join(themes) + " Verilerde öne çıkan noktalar bilgilendirme amaçlı sunulur, kesin tanı yerine geçmez.",
        "safe_note": DISCLAIMER,
    }


def build_report_sections(records: list[dict[str, Any]], generated_text: str, pipeline_name: str) -> dict[str, Any]:
    text_records = [record for record in records if record.get("modality") in {"text", "structured"}]
    image_records = [record for record in records if record.get("modality") == "image"]
    numeric_records = [record for record in records if record.get("parsed_values")]

    def top_summaries(items: list[dict[str, Any]], limit: int = 2) -> list[str]:
        values = []
        for item in items[:limit]:
            summary = item.get("extracted_summary") or short_text(item.get("raw_text", ""), 120)
            values.append(summary)
        return values or ["İlgili veri sınırlı."]

    limitations = []
    if not image_records:
        limitations.append("Görsel veri sınırlı.")
    if not numeric_records:
        limitations.append("Sayısal veri sınırlı.")
    if not text_records:
        limitations.append("Metin raporu sınırlı.")

    return {
        "general_summary": short_text(generated_text, 260),
        "main_findings": top_summaries(records, 3),
        "numeric_insights": top_summaries(numeric_records, 2),
        "text_insights": top_summaries(text_records, 2),
        "vision_insights": top_summaries(image_records, 2),
        "limitations": limitations or ["Belirgin ek limitasyon saptanmadı."],
        "safe_note": DISCLAIMER,
        "pipeline_name": pipeline_name,
    }


def bundle_patient_records(records: list[dict[str, Any]], patient: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "patient_id": patient.get("patient_key", "patient_1") if patient else "patient_1",
        "patient_label": patient.get("patient_label", "Hasta 1") if patient else "Hasta 1",
        "text_records": [record for record in records if record.get("modality") in {"text", "structured"}],
        "numeric_records": [record for record in records if record.get("parsed_values")],
        "vision_records": [record for record in records if record.get("modality") == "image"],
        "source_documents": [
            {
                "filename": record.get("filename"),
                "source_name": record.get("source_name"),
                "document_type": record.get("document_type"),
                "modality": record.get("modality"),
                "record_date": record.get("record_date"),
            }
            for record in records
        ],
        "metadata": {
            "record_count": len(records),
            "modalities": summarize_modalities(records),
            "document_types": sorted({record.get("document_type", "unknown") for record in records}),
        },
    }


def extract_text_evidence(records: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for record in records:
        if record.get("modality") not in {"text", "structured"}:
            continue
        preview = record.get("extracted_summary") or short_text(record.get("raw_text", ""), 220)
        evidence.append(
            {
                "filename": record.get("filename"),
                "document_type": record.get("document_type"),
                "preview": preview,
                "source_name": record.get("source_name"),
            }
        )
    return evidence[:limit]


def extract_numeric_evidence(records: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for record in records:
        parsed = record.get("parsed_values", {})
        if not parsed:
            continue
        if isinstance(parsed, dict) and "rows" in parsed and isinstance(parsed["rows"], list):
            for row in parsed["rows"][:5]:
                if isinstance(row, dict):
                    evidence.append(
                        {
                            "filename": record.get("filename"),
                            "source_name": record.get("source_name"),
                            "values": {key: row.get(key) for key in list(row.keys())[:6]},
                        }
                    )
        elif isinstance(parsed, dict):
            evidence.append(
                {
                    "filename": record.get("filename"),
                    "source_name": record.get("source_name"),
                    "values": parsed,
                }
            )
    return evidence[:limit]


def extract_vision_evidence(records: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for record in records:
        if record.get("modality") != "image":
            continue
        evidence.append(
            {
                "filename": record.get("filename"),
                "document_type": record.get("document_type"),
                "preview": record.get("extracted_summary") or short_text(record.get("raw_text", ""), 160),
                "file_path": record.get("file_path"),
            }
        )
    return evidence[:limit]


def build_numeric_commentary(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "Bu hasta için sayısal veri saptanmadı."
    comments: list[str] = []
    for item in evidence[:4]:
        values = item.get("values", {})
        if isinstance(values, dict):
            interesting = []
            for key, value in list(values.items())[:4]:
                interesting.append(f"{key}: {value}")
            comments.append(f"{item.get('filename')}: " + ", ".join(interesting))
    return "Öne çıkan sayısal kayıtlar: " + " | ".join(comments)


def build_text_commentary(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "Bu hasta için anlamlı metin kanıtı saptanmadı."
    return "Metin raporlarda öne çıkan temalar: " + " | ".join(item.get("preview", "-") for item in evidence[:3])


def build_vision_commentary(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "Bu hasta için görsel modality yok."
    return "Görsel kayıtlarda öne çıkan içerik: " + " | ".join(item.get("preview", "-") for item in evidence[:3])
