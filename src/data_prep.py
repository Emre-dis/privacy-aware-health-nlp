from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.evidence import build_patient_bundle
from src.utils import DISCLAIMER, short_text, stable_hash


VISION_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SAMPLE_FILE_EXTENSIONS = {".jsonl", ".json"}
DISALLOWED_CONTEXT_MARKERS = {"subject_id", "hadm_id", "stay_id", "icd", "icd_code", "admission_id", "drg"}


def _join_target_segments(segments: list[str], limit: int = 420) -> str:
    cleaned = [short_text(segment, 180) for segment in segments if segment and str(segment).strip()]
    joined = " ".join(cleaned[:4]).strip()
    return short_text(joined, limit) if joined else ""


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").replace("\n", " ").replace("\r", " ").split()).strip()


def _looks_code_heavy(text: str) -> bool:
    normalized = _normalize_whitespace(text).lower()
    if not normalized:
        return True
    marker_hits = sum(1 for marker in DISALLOWED_CONTEXT_MARKERS if marker in normalized)
    digit_ratio = sum(char.isdigit() for char in normalized) / max(len(normalized), 1)
    upper_ratio = sum(char.isupper() for char in text if char.isalpha()) / max(sum(char.isalpha() for char in text), 1)
    return marker_hits >= 2 or digit_ratio > 0.18 or upper_ratio > 0.55


def _clean_context_text(text: str, limit: int = 280) -> str:
    normalized = _normalize_whitespace(text)
    if not normalized:
        return ""
    lowered = normalized.lower()
    if any(marker in lowered for marker in DISALLOWED_CONTEXT_MARKERS):
        return ""
    return short_text(normalized, limit)


def _build_training_target(bundle: dict[str, Any], limit: int = 700) -> str:
    numeric = bundle["extracted_evidence"]["numeric"]
    text = bundle["extracted_evidence"]["text"]
    signals = numeric.get("signals", {}).get("items", [])
    top_signal_notes = [signal.get("concise_rule_based_note", "") for signal in signals[:3] if signal.get("concise_rule_based_note")]
    abnormal_items = numeric.get("compact_items", [])[:4]
    text_items = text.get("compact_items", [])[:2]

    general_summary = (
        top_signal_notes[0]
        if top_signal_notes
        else "Laboratuvar ve klinik baglam birlikte degerlendirildiginde dikkat gerektirebilecek bulgular bulunuyor olabilir."
    )
    important_findings = []
    for item in abnormal_items:
        test_name = item.get("test_name", "Olcum")
        value = item.get("value", "-")
        unit = item.get("unit") or ""
        note = item.get("evidence_note") or item.get("abnormal_flag") or "degisiklik var"
        important_findings.append(f"{test_name}: {value} {unit} - {note}".strip())

    text_contexts = [item.get("excerpt", "") for item in text_items if item.get("excerpt")]
    clinical_meaning = " ".join(top_signal_notes[:2]).strip()
    if not clinical_meaning and text_contexts:
        clinical_meaning = short_text(" ".join(text_contexts), 220)
    if not clinical_meaning:
        clinical_meaning = "Klinik baglam sinirli olsa da bulgularin hekim tarafindan birlikte degerlendirilmesi gerekebilir."

    limitations = []
    if not text_contexts:
        limitations.append("Metinsel klinik baglam sinirli.")
    if not abnormal_items:
        limitations.append("Belirgin anormal laboratuvar ozeti sinirli.")
    if not limitations:
        limitations.append("Yorum mevcut ozet verilerle sinirlidir.")

    sections = [
        f"Kisa genel ozet: {general_summary}",
        "Onemli bulgular: " + ("; ".join(important_findings) if important_findings else "Belirgin laboratuvar ozeti sinirli."),
        f"Klinik yorum: {clinical_meaning}",
        "Eksik veri / sinirliliklar: " + " ".join(limitations),
        f"Guvenli kullanim notu: {DISCLAIMER}",
    ]
    return short_text("\n".join(sections), limit)


def _sample_quality(sample: dict[str, Any]) -> tuple[float, list[str]]:
    reasons: list[str] = []
    sample_type = str(sample.get("sample_type", ""))
    target_text = _normalize_whitespace(sample.get("target_text", ""))
    context_text = _normalize_whitespace(sample.get("context_text") or sample.get("text_context") or "")
    lab_summary = _normalize_whitespace(sample.get("lab_summary", ""))
    score = 1.0

    if len(target_text) < 80:
        score -= 0.35
        reasons.append("target_text kisa")
    if _looks_code_heavy(target_text):
        score -= 0.45
        reasons.append("target_text kod agirlikli")
    if sample_type == "text_context_to_comment":
        if _looks_code_heavy(context_text):
            score -= 0.4
            reasons.append("context_text kod agirlikli")
        if not context_text:
            score -= 0.25
            reasons.append("context_text bos")
    if sample_type == "lab_summary_to_comment":
        if not lab_summary:
            score -= 0.4
            reasons.append("lab_summary bos")
        if not any(keyword in target_text.lower() for keyword in ["kisa genel ozet", "onemli bulgular", "klinik yorum"]):
            score -= 0.2
            reasons.append("hedef format yapisiz")

    return max(0.0, round(score, 2)), reasons


def _numeric_structured_input(bundle: dict[str, Any]) -> dict[str, Any]:
    structured: dict[str, Any] = {}
    for item in bundle["extracted_evidence"]["numeric"].get("compact_items", [])[:12]:
        structured[item.get("test_name", "test")] = {
            "value": item.get("value"),
            "unit": item.get("unit"),
            "reference": item.get("reference_text") or item.get("reference_status"),
            "flag": item.get("abnormal_flag"),
        }
    return structured


def _build_lab_summary(bundle: dict[str, Any], limit: int = 6) -> str:
    lines: list[str] = []
    for item in bundle["extracted_evidence"]["numeric"].get("compact_items", [])[:limit]:
        test_name = item.get("test_name", "Test")
        value = item.get("value", "-")
        unit = item.get("unit") or ""
        flag = item.get("abnormal_flag") or item.get("evidence_note") or ""
        suffix = f" ({flag})" if flag else ""
        line = f"{test_name}: {value} {unit}".strip() + suffix
        lines.append(line.strip())
    signal_notes = bundle["extracted_evidence"]["numeric"].get("signals", {}).get("top_notes", [])[:2]
    parts = []
    if lines:
        parts.append("Lab Ozeti:\n" + "\n".join(lines))
    if signal_notes:
        parts.append("Kisa Klinik Not:\n" + "\n".join(signal_notes))
    return _normalize_whitespace("\n\n".join(parts)).replace(" Lab Ozeti:", "\nLab Ozeti:")


def _build_context_text(bundle: dict[str, Any], limit: int = 3) -> str:
    excerpts = [item.get("excerpt", "") for item in bundle["extracted_evidence"]["text"].get("compact_items", [])[:limit]]
    return _clean_context_text(_join_target_segments(excerpts, limit=360))


def _build_sample_id(patient_id: str, sample_type: str, key: str) -> str:
    return stable_hash({"patient_id": patient_id, "sample_type": sample_type, "key": key})[:16]


def _vision_target_from_bundle(bundle: dict[str, Any], vision_item: dict[str, Any], text_target: str) -> str:
    extracted = str(vision_item.get("extracted_text_if_any", "")).strip()
    if extracted and extracted.lower() not in {"image document detected.", "visual health document or scanned report detected"}:
        return short_text(extracted, 320)
    if text_target:
        return text_target
    return ""


def _detect_source_dataset(bundle: dict[str, Any]) -> str:
    source_documents = bundle.get("source_documents", [])
    preferred_sources = [
        str(item.get("source_name", "")).strip()
        for item in source_documents
        if str(item.get("source_name", "")).strip()
        and str(item.get("source_name", "")).strip() not in {"local_notes", "shared_context"}
    ]
    return preferred_sources[0] if preferred_sources else "mimic_demo"


def build_samples_for_patient_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    patient_id = str(bundle.get("patient_id", "patient"))
    source_dataset = _detect_source_dataset(bundle)
    text_items = bundle["extracted_evidence"]["text"].get("compact_items", [])
    numeric_items = bundle["extracted_evidence"]["numeric"].get("compact_items", [])
    vision_items = bundle["extracted_evidence"]["vision"].get("compact_items", [])
    text_target = _build_training_target(bundle)
    lab_summary = _build_lab_summary(bundle)
    context_text = _build_context_text(bundle)

    if numeric_items and text_target:
        samples.append(
            {
                "sample_id": _build_sample_id(patient_id, "lab_summary_to_comment", "numeric"),
                "sample_type": "lab_summary_to_comment",
                "patient_id": patient_id,
                "patient_label": bundle.get("patient_label"),
                "source_dataset": source_dataset,
                "input_text": "Bu laboratuvar ve vital bulgularini Turkce ve guvenli tibbi dille yorumla.",
                "lab_summary": lab_summary,
                "structured_input": _numeric_structured_input(bundle),
                "context_text": _join_target_segments(bundle["extracted_evidence"]["numeric"].get("signals", {}).get("top_notes", [])),
                "text_context": context_text,
                "target_text": text_target,
                "metadata": {
                    "source_documents": bundle.get("source_documents", [])[:6],
                    "target_source": "text_evidence",
                },
                "modality": ["numeric", "text"],
            }
        )

    if text_items and text_target:
        samples.append(
            {
                "sample_id": _build_sample_id(patient_id, "text_context_to_comment", "text"),
                "sample_type": "text_context_to_comment",
                "patient_id": patient_id,
                "patient_label": bundle.get("patient_label"),
                "source_dataset": source_dataset,
                "input_text": "Bu klinik baglami Turkce olarak ozetle.",
                "context_text": context_text,
                "text_context": context_text,
                "target_text": text_target,
                "metadata": {
                    "source_documents": bundle.get("source_documents", [])[:6],
                    "target_source": "text_evidence",
                },
                "modality": ["text"],
            }
        )

    for index, item in enumerate(vision_items[:3]):
        image_path = item.get("file_path")
        if not image_path or not Path(image_path).exists():
            continue
        target = _vision_target_from_bundle(bundle, item, text_target)
        if not target:
            continue
        samples.append(
            {
                "sample_id": _build_sample_id(patient_id, "image_to_report", f"vision:{index}"),
                "sample_type": "image_to_report",
                "patient_id": patient_id,
                "patient_label": bundle.get("patient_label"),
                "source_dataset": source_dataset,
                "image_path": image_path,
                "input_text": "Bu medikal goruntu veya taranmis rapor kaydini Turkce yorumla. Yanitini Turkce ver.",
                "context_text": context_text,
                "text_context": _join_target_segments([text_target, context_text]),
                "target_text": target,
                "metadata": {
                    "source_document": item.get("source_document"),
                    "target_source": "paired_report_or_extracted_text",
                },
                "modality": ["image", "text"],
            }
        )

    if vision_items and numeric_items and text_target:
        first_image = vision_items[0].get("file_path")
        if first_image and Path(first_image).exists():
            samples.append(
                {
                    "sample_id": _build_sample_id(patient_id, "multimodal_sample", "multimodal"),
                    "sample_type": "multimodal_sample",
                    "patient_id": patient_id,
                    "patient_label": bundle.get("patient_label"),
                    "source_dataset": source_dataset,
                    "image_path": first_image,
                    "lab_summary": lab_summary,
                    "structured_input": _numeric_structured_input(bundle),
                    "context_text": context_text,
                    "text_context": context_text,
                    "input_text": "Gorsel, sayisal ve metinsel klinik verileri birlikte yorumla. Yanitini Turkce ver.",
                    "target_text": text_target,
                    "metadata": {
                        "source_documents": bundle.get("source_documents", [])[:6],
                        "target_source": "text_evidence",
                    },
                    "modality": ["image", "numeric", "text"],
                }
            )

    cleaned_samples = []
    for sample in samples:
        sample["context_text"] = _clean_context_text(sample.get("context_text", "") or sample.get("text_context", ""))
        sample["text_context"] = sample["context_text"]
        sample["target_text"] = short_text(_normalize_whitespace(sample.get("target_text", "")), 1000)
        quality_score, quality_reasons = _sample_quality(sample)
        sample["sample_quality_score"] = quality_score
        sample["quality_notes"] = quality_reasons
        if sample.get("target_text"):
            cleaned_samples.append(sample)
    return cleaned_samples


@dataclass
class VisionPairValidationResult:
    valid_samples: list[dict[str, Any]]
    total_candidate_pairs: int
    valid_image_pairs: int
    invalid_pairs: list[dict[str, Any]]
    missing_image_count: int
    missing_target_count: int
    empty_target_count: int


@dataclass
class DataPrepResult:
    output_dir: Path
    original_sample_count: int
    selected_sample_count: int
    sample_count: int
    train_count: int
    val_count: int
    test_count: int
    modality_counts: dict[str, int]
    sample_type_counts: dict[str, int]
    source_dataset_counts: dict[str, int]
    image_sample_count: int
    text_only_sample_count: int
    numeric_context_sample_count: int
    multimodal_sample_count: int
    total_candidate_pairs: int
    valid_image_pairs: int
    invalid_pairs: list[dict[str, Any]]
    missing_image_count: int
    missing_target_count: int
    empty_target_count: int
    dataset_readiness: dict[str, Any]
    sample_preview: list[dict[str, Any]]
    dropped_sample_count: int
    dropped_samples_by_reason: dict[str, int]


class DataPreparationManager:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.output_root = self.base_dir / "data" / "processed" / "training"
        self.vision_pairs_root = self.base_dir / "data" / "sources" / "vision_pairs"
        self.datasets_root = self.base_dir / "data" / "sources" / "datasets"
        self.custom_dataset_root = self.datasets_root / "custom_real_dataset"
        self.custom_samples_root = self.custom_dataset_root / "samples"
        self.custom_visual_root = self.custom_dataset_root / "visual_samples"
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.vision_pairs_root.mkdir(parents=True, exist_ok=True)
        self.custom_samples_root.mkdir(parents=True, exist_ok=True)
        self.custom_visual_root.mkdir(parents=True, exist_ok=True)

    def scan_vision_pairs(self) -> VisionPairValidationResult:
        valid_samples: list[dict[str, Any]] = []
        invalid_pairs: list[dict[str, Any]] = []
        missing_image_count = 0
        missing_target_count = 0
        empty_target_count = 0

        candidate_dirs = [path for path in sorted(self.vision_pairs_root.iterdir()) if path.is_dir()]
        for sample_dir in candidate_dirs:
            image_files = [path for path in sorted(sample_dir.iterdir()) if path.is_file() and path.suffix.lower() in VISION_IMAGE_EXTENSIONS]
            report_path = sample_dir / "report.txt"
            reasons: list[str] = []

            image_path = image_files[0] if image_files else None
            if image_path is None:
                missing_image_count += 1
                reasons.append("image missing")
            if not report_path.exists():
                missing_target_count += 1
                reasons.append("report.txt missing")
                target_text = ""
            else:
                target_text = report_path.read_text(encoding="utf-8", errors="ignore").strip()
                if not target_text:
                    empty_target_count += 1
                    reasons.append("report.txt empty")

            if reasons:
                invalid_pairs.append(
                    {
                        "sample_dir": str(sample_dir),
                        "sample_name": sample_dir.name,
                        "reasons": reasons,
                    }
                )
                continue

            valid_samples.append(
                {
                    "sample_id": stable_hash({"sample_dir": str(sample_dir)})[:16],
                    "sample_type": "vision_pair",
                    "patient_id": sample_dir.name,
                    "patient_label": sample_dir.name,
                    "image_path": str(image_path),
                    "input_text": "Bu medikal goruntuyu Turkce ve guvenli tibbi dille yorumla. Yanitini Turkce ver.",
                    "target_text": short_text(target_text, 1000),
                    "metadata": {
                        "sample_dir": str(sample_dir),
                        "target_source": str(report_path),
                    },
                    "modality": ["image", "text"],
                }
            )

        return VisionPairValidationResult(
            valid_samples=valid_samples,
            total_candidate_pairs=len(candidate_dirs),
            valid_image_pairs=len(valid_samples),
            invalid_pairs=invalid_pairs,
            missing_image_count=missing_image_count,
            missing_target_count=missing_target_count,
            empty_target_count=empty_target_count,
        )

    def build_samples(self, records: list[dict[str, Any]], patients: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], VisionPairValidationResult]:
        samples: list[dict[str, Any]] = []
        for patient in patients:
            bundle = build_patient_bundle(records, patient)
            samples.extend(build_samples_for_patient_bundle(bundle))
        samples.extend(self.load_custom_real_dataset_samples())
        vision_validation = self.scan_vision_pairs()
        samples.extend(vision_validation.valid_samples)
        return self._deduplicate_samples(samples), vision_validation

    def load_custom_real_dataset_samples(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []

        candidate_files: list[Path] = []
        for relative in [
            self.custom_dataset_root / "samples.jsonl",
            self.custom_dataset_root / "samples.json",
        ]:
            if relative.exists() and relative.is_file():
                candidate_files.append(relative)
        if self.custom_samples_root.exists():
            candidate_files.extend(
                path
                for path in self.custom_samples_root.rglob("*")
                if path.is_file() and path.suffix.lower() in SAMPLE_FILE_EXTENSIONS
            )

        for path in candidate_files:
            samples.extend(self._read_custom_sample_file(path))

        if self.custom_visual_root.exists():
            for sample_dir in sorted(path for path in self.custom_visual_root.iterdir() if path.is_dir()):
                sample = self._read_custom_visual_sample_dir(sample_dir)
                if sample:
                    samples.append(sample)

        return samples

    def _read_custom_sample_file(self, path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        try:
            if path.suffix.lower() == ".jsonl":
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        rows.append(json.loads(line))
            else:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    rows.extend(item for item in payload if isinstance(item, dict))
                elif isinstance(payload, dict):
                    if isinstance(payload.get("samples"), list):
                        rows.extend(item for item in payload["samples"] if isinstance(item, dict))
                    else:
                        rows.append(payload)
        except Exception:
            return []

        samples: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            sample = self._normalize_custom_sample(row, source_file=path, fallback_key=f"{path.name}:{index}")
            if sample:
                samples.append(sample)
        return samples

    def _read_custom_visual_sample_dir(self, sample_dir: Path) -> dict[str, Any] | None:
        image_files = [path for path in sorted(sample_dir.iterdir()) if path.is_file() and path.suffix.lower() in VISION_IMAGE_EXTENSIONS]
        report_path = sample_dir / "report.txt"
        if not image_files or not report_path.exists():
            return None
        target_text = report_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not target_text:
            return None

        context_path = sample_dir / "context.txt"
        lab_path = sample_dir / "lab_summary.txt"
        return {
            "sample_id": stable_hash({"sample_dir": str(sample_dir)})[:16],
            "source_dataset": "custom_real_dataset",
            "sample_type": "custom_multimodal_sample",
            "image_path": str(image_files[0]),
            "lab_summary": lab_path.read_text(encoding="utf-8", errors="ignore").strip() if lab_path.exists() else "",
            "context_text": context_path.read_text(encoding="utf-8", errors="ignore").strip() if context_path.exists() else "",
            "target_text": short_text(target_text, 1000),
            "input_text": "Bu medikal goruntuyu ve ek baglami Turkce ve guvenli tibbi dille yorumla. Yanitini Turkce ver.",
            "metadata": {
                "sample_dir": str(sample_dir),
                "target_source": str(report_path),
            },
            "modality": ["image", "text"],
        }

    def _normalize_custom_sample(self, row: dict[str, Any], source_file: Path, fallback_key: str) -> dict[str, Any] | None:
        target_text = str(row.get("target_text", "")).strip()
        if not target_text:
            return None

        image_path = str(row.get("image_path", "")).strip()
        if image_path:
            resolved_image = Path(image_path)
            if not resolved_image.is_absolute():
                resolved_image = (source_file.parent / resolved_image).resolve()
            if not resolved_image.exists():
                return None
            image_path = str(resolved_image)

        lab_summary = str(row.get("lab_summary", "")).strip()
        context_text = str(row.get("context_text", "")).strip()
        if not any([image_path, lab_summary, context_text]):
            return None

        sample_id = str(row.get("sample_id", "")).strip() or stable_hash({"source_file": str(source_file), "key": fallback_key})[:16]
        source_dataset = str(row.get("source_dataset", "")).strip() or "custom_real_dataset"
        modality = []
        if image_path:
            modality.append("image")
        if lab_summary:
            modality.append("numeric")
        if context_text or target_text:
            modality.append("text")

        sample_type = str(row.get("sample_type", "")).strip()
        if not sample_type:
            if image_path and (lab_summary or context_text):
                sample_type = "custom_multimodal_sample"
            elif image_path:
                sample_type = "custom_image_sample"
            elif lab_summary:
                sample_type = "custom_text_numeric_sample"
            else:
                sample_type = "custom_text_sample"

        return {
            "sample_id": sample_id,
            "source_dataset": source_dataset,
            "sample_type": sample_type,
            "image_path": image_path or None,
            "lab_summary": lab_summary,
            "context_text": context_text,
            "text_context": context_text,
            "target_text": short_text(target_text, 1000),
            "input_text": str(row.get("input_text", "")).strip()
            or (
                "Bu laboratuvar ve klinik baglami Turkce ve guvenli tibbi dille yorumla."
                if lab_summary or context_text
                else "Bu medikal girdiyi Turkce yorumla."
            ),
            "metadata": {
                "source_file": str(source_file),
                "target_source": str(row.get("target_source", "")).strip() or str(source_file),
                **(row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}),
            },
            "modality": modality or ["text"],
        }

    def _deduplicate_samples(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: dict[str, dict[str, Any]] = {}
        for sample in samples:
            sample_id = str(sample.get("sample_id", "")).strip()
            key = sample_id or stable_hash(
                {
                    "source_dataset": sample.get("source_dataset"),
                    "image_path": sample.get("image_path"),
                    "lab_summary": sample.get("lab_summary"),
                    "context_text": sample.get("context_text"),
                    "target_text": sample.get("target_text"),
                }
            )[:16]
            sample["sample_id"] = key
            unique[key] = sample
        return list(unique.values())

    def _filter_samples_for_training(self, samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        kept: list[dict[str, Any]] = []
        dropped: dict[str, int] = {}
        preferred_types = {
            "lab_summary_to_comment",
            "custom_text_numeric_sample",
            "custom_multimodal_sample",
            "custom_image_sample",
            "vision_pair",
            "image_to_report",
            "multimodal_sample",
        }
        for sample in samples:
            sample_type = str(sample.get("sample_type", ""))
            quality_score = float(sample.get("sample_quality_score", 0.0))
            reasons = list(sample.get("quality_notes", []))
            if sample_type == "text_context_to_comment":
                dropped["text_context varsayilan disi"] = dropped.get("text_context varsayilan disi", 0) + 1
                continue
            if sample_type not in preferred_types:
                dropped["desteklenmeyen sample_tipi"] = dropped.get("desteklenmeyen sample_tipi", 0) + 1
                continue
            if quality_score < 0.6:
                key = reasons[0] if reasons else "dusuk kalite"
                dropped[key] = dropped.get(key, 0) + 1
                continue
            kept.append(sample)
        return kept, dropped

    def _select_balanced_subset(self, samples: list[dict[str, Any]], subset_size: int, seed: int) -> list[dict[str, Any]]:
        if subset_size <= 0 or len(samples) <= subset_size:
            return samples

        grouped: dict[str, list[dict[str, Any]]] = {}
        for sample in samples:
            grouped.setdefault(str(sample.get("sample_type", "unknown")), []).append(sample)

        rng = random.Random(seed)
        for rows in grouped.values():
            rng.shuffle(rows)

        total = len(samples)
        selected: list[dict[str, Any]] = []
        remainders: list[tuple[float, str]] = []
        quotas: dict[str, int] = {}

        for sample_type, rows in grouped.items():
            raw = subset_size * (len(rows) / total)
            quota = min(len(rows), int(raw))
            quotas[sample_type] = quota
            remainders.append((raw - quota, sample_type))

        assigned = sum(quotas.values())
        remainder_slots = subset_size - assigned
        for _, sample_type in sorted(remainders, reverse=True):
            if remainder_slots <= 0:
                break
            available = len(grouped[sample_type]) - quotas[sample_type]
            if available > 0:
                quotas[sample_type] += 1
                remainder_slots -= 1

        if remainder_slots > 0:
            for sample_type, rows in sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True):
                while remainder_slots > 0 and quotas[sample_type] < len(rows):
                    quotas[sample_type] += 1
                    remainder_slots -= 1

        for sample_type, rows in grouped.items():
            selected.extend(rows[: quotas[sample_type]])

        rng.shuffle(selected)
        return selected[:subset_size]

    def prepare_dataset(
        self,
        records: list[dict[str, Any]],
        patients: list[dict[str, Any]],
        dataset_name: str = "medical_training_dataset",
        seed: int = 42,
        subset_size: int = 100,
    ) -> DataPrepResult:
        samples, vision_validation = self.build_samples(records, patients)
        original_sample_count = len(samples)
        samples, dropped_samples_by_reason = self._filter_samples_for_training(samples)
        samples = self._select_balanced_subset(samples, subset_size=subset_size, seed=seed)
        random.Random(seed).shuffle(samples)

        total = len(samples)
        if total >= 100 and subset_size == 100:
            train_target, val_target, test_target = 70, 15, 15
        else:
            train_target = max(1, int(total * 0.7)) if total else 0
            val_target = max(1, int(total * 0.15)) if total > 2 else 0
            test_target = max(0, total - train_target - val_target)
            while train_target + val_target + test_target > total:
                train_target = max(0, train_target - 1)
            while train_target + val_target + test_target < total:
                test_target += 1

        train_end = train_target
        val_end = train_target + val_target

        train_samples = [dict(sample, split="train") for sample in samples[:train_end]]
        val_samples = [dict(sample, split="val") for sample in samples[train_end:val_end]]
        test_samples = [dict(sample, split="test") for sample in samples[val_end : val_end + test_target]]

        dataset_dir = self.output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(dataset_dir / "train.jsonl", train_samples)
        self._write_jsonl(dataset_dir / "val.jsonl", val_samples)
        self._write_jsonl(dataset_dir / "test.jsonl", test_samples)

        modality_counts: dict[str, int] = {}
        sample_type_counts: dict[str, int] = {}
        source_dataset_counts: dict[str, int] = {}
        image_sample_count = 0
        text_only_sample_count = 0
        numeric_context_sample_count = 0
        multimodal_sample_count = 0
        for sample in samples:
            sample_type = str(sample.get("sample_type", "unknown"))
            sample_type_counts[sample_type] = sample_type_counts.get(sample_type, 0) + 1
            source_dataset = str(sample.get("source_dataset", "unknown"))
            source_dataset_counts[source_dataset] = source_dataset_counts.get(source_dataset, 0) + 1
            if sample.get("image_path"):
                image_sample_count += 1
            modalities = sample.get("modality", [])
            if sample_type == "text_context_to_comment":
                text_only_sample_count += 1
            if sample_type == "lab_summary_to_comment":
                numeric_context_sample_count += 1
            if len(modalities) >= 2 and "image" in modalities:
                multimodal_sample_count += 1
            for modality in sample.get("modality", []):
                modality_counts[modality] = modality_counts.get(modality, 0) + 1

        readiness_score = 0.0
        if total:
            target_ready = sum(1 for sample in samples if sample.get("target_text"))
            context_ready = sum(1 for sample in samples if sample.get("context_text"))
            lab_ready = sum(1 for sample in samples if sample.get("lab_summary"))
            image_ready = sum(1 for sample in samples if sample.get("image_path"))
            readiness_score = round(
                min(
                    1.0,
                    (target_ready / total) * 0.45
                    + (context_ready / total) * 0.2
                    + (lab_ready / total) * 0.15
                    + (image_ready / total) * 0.2,
                ),
                2,
            )
        dataset_readiness = {
            "readiness_score": readiness_score,
            "target_text_coverage": round(sum(1 for sample in samples if sample.get("target_text")) / total, 2) if total else 0.0,
            "context_coverage": round(sum(1 for sample in samples if sample.get("context_text")) / total, 2) if total else 0.0,
            "lab_summary_coverage": round(sum(1 for sample in samples if sample.get("lab_summary")) / total, 2) if total else 0.0,
            "image_coverage": round(sum(1 for sample in samples if sample.get("image_path")) / total, 2) if total else 0.0,
            "is_ready_for_finetuning": total >= 20 and readiness_score >= 0.5,
            "available_training_modes": (
                ["text_numeric", "multimodal"] if image_sample_count > 0 and total >= 20
                else ["text_numeric"] if total >= 20
                else []
            ),
            "data_scale_note": (
                "Smoke test icin uygun"
                if 20 <= total < 80
                else "Odev seviyesi icin uygun" if 80 <= total <= 150
                else "Daha buyuk veri ile daha stabil olabilir" if total > 150
                else "Cok kucuk veri, once daha fazla ornek ekleyin"
            ),
        }

        manifest = {
            "dataset_name": dataset_name,
            "original_sample_count": original_sample_count,
            "selected_sample_count": total,
            "sample_count": total,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "test_count": len(test_samples),
            "sample_type_counts": sample_type_counts,
            "source_dataset_counts": source_dataset_counts,
            "image_sample_count": image_sample_count,
            "text_only_sample_count": text_only_sample_count,
            "numeric_context_sample_count": numeric_context_sample_count,
            "multimodal_sample_count": multimodal_sample_count,
            "total_candidate_pairs": vision_validation.total_candidate_pairs,
            "valid_image_pairs": vision_validation.valid_image_pairs,
            "invalid_pairs": vision_validation.invalid_pairs,
            "missing_image_count": vision_validation.missing_image_count,
            "missing_target_count": vision_validation.missing_target_count,
            "empty_target_count": vision_validation.empty_target_count,
            "dataset_readiness": dataset_readiness,
            "subset_strategy": {
                "seed": seed,
                "subset_size": subset_size,
                "balanced_by_sample_type": True,
                "default_training_focus": "lab_summary_to_comment",
            },
            "dropped_sample_count": sum(dropped_samples_by_reason.values()),
            "dropped_samples_by_reason": dropped_samples_by_reason,
            "disclaimer": DISCLAIMER,
        }
        (dataset_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        return DataPrepResult(
            output_dir=dataset_dir,
            original_sample_count=original_sample_count,
            selected_sample_count=total,
            sample_count=total,
            train_count=len(train_samples),
            val_count=len(val_samples),
            test_count=len(test_samples),
            modality_counts=modality_counts,
            sample_type_counts=sample_type_counts,
            source_dataset_counts=source_dataset_counts,
            image_sample_count=image_sample_count,
            text_only_sample_count=text_only_sample_count,
            numeric_context_sample_count=numeric_context_sample_count,
            multimodal_sample_count=multimodal_sample_count,
            total_candidate_pairs=vision_validation.total_candidate_pairs,
            valid_image_pairs=vision_validation.valid_image_pairs,
            invalid_pairs=vision_validation.invalid_pairs,
            missing_image_count=vision_validation.missing_image_count,
            missing_target_count=vision_validation.missing_target_count,
            empty_target_count=vision_validation.empty_target_count,
            dataset_readiness=dataset_readiness,
            sample_preview=samples[:5],
            dropped_sample_count=sum(dropped_samples_by_reason.values()),
            dropped_samples_by_reason=dropped_samples_by_reason,
        )

    def _write_jsonl(self, path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
