from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber
import pymupdf
from PIL import Image

from src.utils import detect_supported_extension, extract_numeric_values, guess_document_type, infer_modality, source_table_name


def load_pdf(path: Path) -> dict[str, Any]:
    text_parts: list[str] = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text_parts.append(page.extract_text() or "")
    except Exception:
        pass

    raw_text = "\n".join(part for part in text_parts if part).strip()
    if not raw_text:
        try:
            doc = pymupdf.open(path)
            raw_text = "\n".join(page.get_text() for page in doc).strip()
        except Exception:
            raw_text = ""

    return build_common_payload(path=path, raw_text=raw_text)


def load_image(path: Path) -> dict[str, Any]:
    width, height = 0, 0
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception:
        pass

    raw_text = f"Image document detected. Resolution: {width}x{height}."
    payload = build_common_payload(path=path, raw_text=raw_text)
    payload["parsed_values"] = {"width": width, "height": height}
    return payload


def load_text(path: Path) -> dict[str, Any]:
    if detect_supported_extension(path) == ".csv.gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
            raw_text = handle.read()
    else:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
    return build_common_payload(path=path, raw_text=raw_text)


def load_csv_or_json(path: Path) -> dict[str, Any]:
    extension = detect_supported_extension(path)
    if extension in {".csv", ".csv.gz"}:
        frame = pd.read_csv(path, compression="infer", low_memory=False)
        table_name = source_table_name(path.name)
        reference_tables = {"d_items", "d_labitems", "d_icd_diagnoses", "d_icd_procedures"}
        row_limit = len(frame) if table_name in reference_tables else min(len(frame), 5000)
        raw_text = frame.head(20).to_string(index=False)
        parsed_values = frame.head(row_limit).to_dict(orient="records")
        metadata = {"columns": frame.columns.tolist(), "row_count": int(len(frame))}
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_text = json.dumps(data, ensure_ascii=False, indent=2)
        parsed_values = data if isinstance(data, dict) else {"items": data}
        metadata = {"columns": list(data.keys()) if isinstance(data, dict) else [], "row_count": len(data) if isinstance(data, list) else 1}

    payload = build_common_payload(path=path, raw_text=raw_text)
    payload["parsed_values"] = parsed_values if isinstance(parsed_values, dict) else {"rows": parsed_values}
    if isinstance(payload["parsed_values"], dict) and "rows" in payload["parsed_values"]:
        payload["parsed_values"]["table_name"] = source_table_name(path.name)
    payload["metadata"] = metadata
    return payload


def build_common_payload(path: Path, raw_text: str) -> dict[str, Any]:
    parsed_values = extract_numeric_values(raw_text)
    source_table = source_table_name(path.name)
    table_document_types = {
        "labevents": "lab_report",
        "chartevents": "vital_report",
        "omr": "body_measurements",
        "microbiologyevents": "microbiology_report",
        "admissions": "admission_context",
        "diagnoses_icd": "diagnosis_codes",
        "procedures_icd": "procedure_codes",
        "drgcodes": "drg_context",
    }
    document_type = table_document_types.get(source_table, guess_document_type(f"{path.name}\n{raw_text[:500]}"))
    modality = infer_modality(detect_supported_extension(path), raw_text)
    return {
        "source_table": source_table,
        "document_type": document_type,
        "filename": path.name,
        "modality": modality,
        "raw_text": raw_text,
        "parsed_values": parsed_values,
        "file_path": str(path),
        "metadata": {},
    }


def load_file(path: Path) -> dict[str, Any]:
    suffix = detect_supported_extension(path)
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".png", ".jpg", ".jpeg"}:
        return load_image(path)
    if suffix == ".txt":
        return load_text(path)
    if suffix in {".csv", ".csv.gz", ".json"}:
        return load_csv_or_json(path)
    raise ValueError(f"Unsupported file type: {suffix}")
