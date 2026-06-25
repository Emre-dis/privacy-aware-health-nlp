from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.connectors import (
    CheXpertConnector,
    ENabizDownloadsConnector,
    GenericDatasetConnector,
    LocalNotesConnector,
    MIMICDemoConnector,
)
from src.data_prep import DataPreparationManager
from src.inference import InferenceService
from src.llm_client import ModelResolver
from src.model_registry import ModelRegistry
from src.models import (
    AnalyzeRequest,
    ModelStatusResponse,
    PrepareDatasetRequest,
    PrivacyTermsUpdate,
    ResultsResponse,
    ScanRequest,
    TrainingRequest,
)
from src.trainers import TrainingConfig, TrainingManager, check_text_training_dependencies, check_vision_dependencies
from src.utils import assign_patient_groups, ensure_project_structure, filter_records_by_patient, load_json_file, save_json_file


BASE_DIR = Path(__file__).resolve().parent
ensure_project_structure(BASE_DIR)
logger = logging.getLogger(__name__)

app = FastAPI(title="Privacy-Aware Multimodal Health Analyzer", version="0.3.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

data_prep_manager = DataPreparationManager(BASE_DIR)
training_manager = TrainingManager(BASE_DIR)
model_registry = ModelRegistry(BASE_DIR)
inference_service = InferenceService(BASE_DIR)


def load_settings() -> dict[str, Any]:
    return load_json_file(
        BASE_DIR / "config" / "settings.json",
        default={
            "default_enabiz_path": "data/sources/enabiz_downloads",
            "default_datasets_path": "data/sources/datasets",
            "selected_dataset": "custom_real_dataset",
            "default_notes_path": "data/sources/notes",
        },
    )


def save_settings(settings: dict[str, Any]) -> None:
    save_json_file(BASE_DIR / "config" / "settings.json", settings)


def resolve_source_path(path_value: str, fallback: str) -> Path:
    candidate = Path(path_value or fallback)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


def list_dataset_names(settings: dict[str, Any]) -> list[str]:
    datasets_root = resolve_source_path(
        settings.get("default_datasets_path", "data/sources/datasets"),
        "data/sources/datasets",
    )
    datasets_root.mkdir(parents=True, exist_ok=True)
    names = sorted(path.name for path in datasets_root.iterdir() if path.is_dir())
    return names or ["custom_real_dataset"]


def build_primary_connector(settings: dict[str, Any], source_mode: str, source_path: str | None, dataset_name: str | None) -> Any:
    selected_dataset = dataset_name or settings.get("selected_dataset", "custom_real_dataset")
    if source_mode == "ENABIZ_SOURCE":
        enabiz_path = resolve_source_path(
            source_path or settings.get("default_enabiz_path", "data/sources/enabiz_downloads"),
            "data/sources/enabiz_downloads",
        )
        return ENabizDownloadsConnector(enabiz_path, BASE_DIR)

    dataset_path = resolve_source_path(
        source_path or f"{settings.get('default_datasets_path', 'data/sources/datasets')}/{selected_dataset}",
        f"data/sources/datasets/{selected_dataset}",
    )
    normalized_name = selected_dataset.lower()
    if normalized_name == "mimic_demo":
        return MIMICDemoConnector(dataset_path, BASE_DIR)
    if normalized_name == "chexpert":
        return CheXpertConnector(dataset_path, BASE_DIR)
    return GenericDatasetConnector(dataset_path, BASE_DIR, dataset_name=selected_dataset)


def build_notes_connector(settings: dict[str, Any], source_mode: str) -> LocalNotesConnector:
    notes_path = resolve_source_path(settings.get("default_notes_path", "data/sources/notes"), "data/sources/notes")
    return LocalNotesConnector(notes_path, BASE_DIR, source_mode=source_mode)


def write_processed_records(records: list[dict[str, Any]]) -> None:
    save_json_file(BASE_DIR / "data" / "processed" / "records.json", {"records": records})


def read_processed_records() -> list[dict[str, Any]]:
    return load_json_file(BASE_DIR / "data" / "processed" / "records.json", default={"records": []}).get("records", [])


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_heldout_test_samples() -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    active_model = model_registry.get_active_model()
    if not active_model:
        return [], None
    dataset_dir = Path(str(active_model.get("dataset_dir", "")))
    if not dataset_dir.exists():
        return [], active_model
    samples = read_jsonl_rows(dataset_dir / "test.jsonl")
    return samples, active_model


def clear_uploaded_enabiz_files() -> None:
    target_dir = BASE_DIR / "data" / "sources" / "enabiz_downloads"
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in target_dir.iterdir():
        if path.is_file() and path.name != ".gitkeep":
            path.unlink()


async def save_uploaded_enabiz_files(files: list[UploadFile]) -> list[str]:
    target_dir = BASE_DIR / "data" / "sources" / "enabiz_downloads"
    clear_uploaded_enabiz_files()
    saved_files: list[str] = []
    allowed = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in allowed:
            continue
        destination = target_dir / Path(upload.filename or "document").name
        with destination.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        saved_files.append(str(destination))
    return saved_files


async def save_uploaded_dataset_files(dataset_name: str, files: list[UploadFile]) -> list[str]:
    target_dir = BASE_DIR / "data" / "sources" / "datasets" / dataset_name
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []
    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename:
            continue
        destination = target_dir / filename
        with destination.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        saved_files.append(str(destination))
    return saved_files


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    settings = load_settings()
    privacy_terms = load_json_file(BASE_DIR / "config" / "privacy_terms.json", default={"sensitive_terms": []})
    context = {
        "request": request,
        "settings": settings,
        "privacy_terms": privacy_terms,
        "datasets": list_dataset_names(settings),
        "base_models": model_registry.list_base_models(),
        "trained_models": model_registry.list_trained_models(),
    }
    return templates.TemplateResponse("index.html", context)


@app.post("/scan-source")
async def scan_source(payload: ScanRequest) -> JSONResponse:
    try:
        settings = load_settings()
        if payload.source_mode == "REAL_DATASET_SOURCE" and payload.dataset_name:
            settings["selected_dataset"] = payload.dataset_name
        save_settings(settings)
        primary_connector = build_primary_connector(settings, payload.source_mode, payload.source_path, payload.dataset_name)
        notes_connector = build_notes_connector(settings, payload.source_mode)
        primary_files = primary_connector.list_supported_files()
        if not primary_files:
            raise HTTPException(status_code=400, detail="Secilen kaynakta gecerli dosya bulunamadi.")
        primary_scan = primary_connector.scan()
        notes_scan = notes_connector.scan()
        summary = primary_connector.summarize_scan(primary_files)
        return JSONResponse(
            {
                "success": True,
                "message": f"{summary['file_count']} dosya tarandi.",
                "documents": primary_scan,
                "notes": notes_scan,
                "file_count": summary["file_count"],
                "detected_modalities": summary["detected_modalities"],
                "patients": [],
                "source_summary": summary["source_summary"],
            }
        )
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "message": str(exc.detail),
                "file_count": 0,
                "detected_modalities": {},
                "patients": [],
                "source_summary": {},
                "documents": [],
                "notes": [],
            },
        )
    except Exception as exc:
        logger.exception("scan-source failed")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Tarama hatasi: {exc}",
                "file_count": 0,
                "detected_modalities": {},
                "patients": [],
                "source_summary": {},
                "documents": [],
                "notes": [],
            },
        )


@app.post("/fetch")
async def fetch_documents(
    source_mode: str = Form("ENABIZ_SOURCE"),
    dataset_name: str | None = Form(None),
    source_path: str | None = Form(None),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    settings = load_settings()
    try:
        if source_mode == "ENABIZ_SOURCE":
            if files:
                saved_files = await save_uploaded_enabiz_files(files)
                if not saved_files:
                    raise HTTPException(status_code=400, detail="Uygun e-Nabiz dosyasi secilmedi.")
        else:
            chosen_dataset = dataset_name or settings.get("selected_dataset", "custom_real_dataset")
            if files:
                await save_uploaded_dataset_files(chosen_dataset, files)
            if dataset_name:
                settings["selected_dataset"] = dataset_name
        save_settings(settings)

        primary_connector = build_primary_connector(settings, source_mode, source_path, dataset_name)
        notes_connector = build_notes_connector(settings, source_mode)
        records = primary_connector.fetch_records() + notes_connector.fetch_records()
        if not records:
            raise HTTPException(status_code=400, detail="Islenebilir kayit uretilemedi.")
    except Exception as exc:
        logger.exception("fetch failed")
        if isinstance(exc, HTTPException):
            raise exc
        raise HTTPException(status_code=500, detail=f"Veri cekme sirasinda hata olustu: {exc}") from exc

    records_payload = [record.model_dump(mode="json") for record in records]
    records_payload, patients = assign_patient_groups(records_payload)
    write_processed_records(records_payload)
    return {
        "status": "ok",
        "record_count": len(records_payload),
        "records": records_payload,
        "patients": patients,
        "selected_patient": patients[0]["patient_key"] if patients else None,
    }


@app.post("/prepare-dataset")
async def prepare_dataset(payload: PrepareDatasetRequest) -> dict[str, Any]:
    records = read_processed_records()
    patients: list[dict[str, Any]] = []
    if records:
        records, patients = assign_patient_groups(records)
    result = data_prep_manager.prepare_dataset(
        records,
        patients,
        dataset_name=payload.dataset_name,
        seed=payload.seed,
        subset_size=payload.subset_size,
    )
    if result.sample_count == 0:
        raise HTTPException(status_code=400, detail="Gecerli egitim ornegi bulunamadi.")
    return {
        "success": True,
        "message": "Kucuk egitim alt kumesi hazirlandi.",
        "dataset_name": payload.dataset_name,
        "output_dir": str(result.output_dir),
        "original_sample_count": result.original_sample_count,
        "selected_sample_count": result.selected_sample_count,
        "sample_count": result.sample_count,
        "train_count": result.train_count,
        "val_count": result.val_count,
        "test_count": result.test_count,
        "modality_counts": result.modality_counts,
        "sample_type_counts": result.sample_type_counts,
        "source_dataset_counts": result.source_dataset_counts,
        "image_sample_count": result.image_sample_count,
        "text_only_sample_count": result.text_only_sample_count,
        "numeric_context_sample_count": result.numeric_context_sample_count,
        "multimodal_sample_count": result.multimodal_sample_count,
        "total_candidate_pairs": result.total_candidate_pairs,
        "valid_image_pairs": result.valid_image_pairs,
        "invalid_pairs": result.invalid_pairs,
        "missing_image_count": result.missing_image_count,
        "missing_target_count": result.missing_target_count,
        "empty_target_count": result.empty_target_count,
        "dataset_readiness": result.dataset_readiness,
        "sample_preview": result.sample_preview,
        "dropped_sample_count": result.dropped_sample_count,
        "dropped_samples_by_reason": result.dropped_samples_by_reason,
        "subset_strategy": {
            "subset_size": payload.subset_size,
            "seed": payload.seed,
            "balanced_by_sample_type": True,
            "default_training_focus": "lab_summary_to_comment",
        },
    }


@app.post("/start-training")
async def start_training(payload: TrainingRequest) -> dict[str, Any]:
    dataset_dir = BASE_DIR / "data" / "processed" / "training" / payload.dataset_name
    if not dataset_dir.exists():
        raise HTTPException(status_code=400, detail="Once veri hazirlama adimini tamamla.")
    manifest = load_json_file(dataset_dir / "manifest.json", default={})
    status = training_manager.start_training(
        TrainingConfig(
            dataset_dir=dataset_dir,
            base_model_ref=payload.base_model_ref,
            model_label=payload.model_label,
            trainer_type=payload.trainer_type,
            epochs=payload.epochs,
            learning_rate=payload.learning_rate,
            batch_size=payload.batch_size,
        )
    )
    return {
        "success": True,
        "message": "Kucuk veriyle fine-tuning baslatildi.",
        "training": status,
        "recommendation": f"{manifest.get('train_count', '-')} train / {manifest.get('val_count', '-')} val / {manifest.get('test_count', '-')} test ornegiyle egitim yapiliyor.",
        "dataset_summary": {
            "selected_sample_count": manifest.get("selected_sample_count"),
            "original_sample_count": manifest.get("original_sample_count"),
            "sample_type_counts": manifest.get("sample_type_counts", {}),
            "source_dataset_counts": manifest.get("source_dataset_counts", {}),
        },
    }


@app.get("/training-status")
async def training_status() -> dict[str, Any]:
    return {
        "success": True,
        "training": training_manager.get_status(),
        "trained_models": model_registry.list_trained_models(),
        "text_dependencies": check_text_training_dependencies(),
        "vision_dependencies": check_vision_dependencies(),
    }


@app.post("/analyze")
async def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
    selected_sample = None
    if payload.selected_sample_id:
        heldout_samples, _ = load_heldout_test_samples()
        selected_sample = next((sample for sample in heldout_samples if sample.get("sample_id") == payload.selected_sample_id), None)
        if not selected_sample:
            raise HTTPException(status_code=400, detail="Secilen train disi test ornegi bulunamadi.")
        comparison = inference_service.compare_sample(selected_sample, payload.provider_mode)
        payload_to_save = {
            "records": [],
            "selected_sample": {
                "sample_id": selected_sample.get("sample_id"),
                "sample_type": selected_sample.get("sample_type"),
                "source_dataset": selected_sample.get("source_dataset"),
                "image_path": selected_sample.get("image_path"),
                "lab_summary": selected_sample.get("lab_summary"),
                "context_text": selected_sample.get("context_text") or selected_sample.get("text_context"),
                "target_text": selected_sample.get("target_text"),
            },
            "patients": [],
            "selected_patient": None,
            "patient_bundle": comparison["patient_bundle"],
            "results": {
                "baseline": {"output_text": comparison["baseline"]["output_text"]},
                "specialist": {"output_text": comparison["fine_tuned"]["output_text"]},
                "judge": {"output_text": comparison["judge"]["output_text"]},
            },
            "comparisons": [
                comparison["baseline"]["score"],
                comparison["fine_tuned"]["score"],
                comparison["judge"]["score"],
            ],
            "working_mode": payload.working_mode,
            "patient_summary": {
                "patient_label": comparison["patient_bundle"]["patient_label"],
                "record_count": 1,
                "modality_summary": comparison["prompt_package"]["evidence_counts"],
                "medical_summary": comparison["final_comment"]["general_summary"],
                "clinical_highlights": comparison["final_comment"]["main_points"],
                "safe_note": "Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.",
            },
            "evidence": comparison["patient_bundle"]["extracted_evidence"],
            "agent_outputs": {
                "data_prep_agent": comparison["prompt_package"],
            },
            "final_interpretation": {
                **comparison["final_comment"],
                "raw_model_outputs": {
                    "base_model": comparison["baseline"]["output_text"],
                    "fine_tuned_model": comparison["fine_tuned"]["output_text"],
                    "judge_model": comparison["judge"]["output_text"],
                },
            },
            "success": True,
            "mode": "heldout_inference",
            "message": "Train disi test ornegi icin temiz Turkce klinik yorum hazirlandi.",
            "warnings": [warning for warning in [comparison["baseline"].get("warning", ""), comparison["fine_tuned"].get("warning", "")] if warning],
            "pipelines": {
                "baseline": {
                    "status": comparison["baseline"]["status"],
                    "provider": comparison["baseline"]["provider"],
                    "model": comparison["baseline"]["model"],
                    "latency_seconds": comparison["baseline"]["latency_seconds"],
                    "output": {"output_text": comparison["baseline"]["output_text"]},
                    "scores": comparison["baseline"]["score"],
                    "error": None,
                    "reason": comparison["baseline"].get("warning", "") or "Base model held-out test ornegini yorumladi.",
                    "summary_note": "Base model sonucu",
                },
                "specialist": {
                    "status": comparison["fine_tuned"]["status"],
                    "provider": comparison["fine_tuned"]["provider"],
                    "model": comparison["fine_tuned"]["model"],
                    "latency_seconds": comparison["fine_tuned"]["latency_seconds"],
                    "output": {"output_text": comparison["fine_tuned"]["output_text"]},
                    "scores": comparison["fine_tuned"]["score"],
                    "error": None,
                    "reason": comparison["fine_tuned"].get("warning", "") or "Fine-tuned model held-out test ornegini yorumladi.",
                    "summary_note": "Egitilmis model sonucu",
                },
                "judge": {
                    "status": comparison["judge"]["status"],
                    "provider": comparison["judge"]["provider"],
                    "model": comparison["judge"]["model"],
                    "latency_seconds": comparison["judge"]["latency_seconds"],
                    "output": {"output_text": comparison["judge"]["output_text"]},
                    "scores": comparison["judge"]["score"],
                    "error": None,
                    "reason": "Reviewer model train disi ornek uzerinde iki sonucu karsilastirdi.",
                    "summary_note": "Reviewer sonucu",
                },
            },
            "comparison": {
                "status": "completed",
                "reason": "",
                "rows": [
                    comparison["baseline"]["score"] | {"pipeline_name": "base_model"},
                    comparison["fine_tuned"]["score"] | {"pipeline_name": "fine_tuned_model"},
                    comparison["judge"]["score"] | {"pipeline_name": "reviewer_model"},
                ],
            },
            "charts": {
                "pipeline_scores": {
                    "status": "completed",
                    "reason": "",
                    "labels": ["base_model", "fine_tuned_model", "reviewer_model"],
                    "metrics": {
                        "coverage_score": [
                            comparison["baseline"]["score"]["coverage_score"],
                            comparison["fine_tuned"]["score"]["coverage_score"],
                            comparison["judge"]["score"]["coverage_score"],
                        ],
                        "clarity_score": [
                            comparison["baseline"]["score"]["clarity_score"],
                            comparison["fine_tuned"]["score"]["clarity_score"],
                            comparison["judge"]["score"]["clarity_score"],
                        ],
                        "privacy_safety_score": [
                            comparison["baseline"]["score"]["privacy_safety_score"],
                            comparison["fine_tuned"]["score"]["privacy_safety_score"],
                            comparison["judge"]["score"]["privacy_safety_score"],
                        ],
                        "consistency_score": [
                            comparison["baseline"]["score"]["consistency_score"],
                            comparison["fine_tuned"]["score"]["consistency_score"],
                            comparison["judge"]["score"]["consistency_score"],
                        ],
                        "clinical_usefulness_score": [
                            comparison["baseline"]["score"]["clinical_usefulness_score"],
                            comparison["fine_tuned"]["score"]["clinical_usefulness_score"],
                            comparison["judge"]["score"]["clinical_usefulness_score"],
                        ],
                    },
                },
                "latency": {
                    "status": "completed",
                    "reason": "",
                    "labels": ["base_model", "fine_tuned_model", "reviewer_model"],
                    "values": [
                        comparison["baseline"]["latency_seconds"],
                        comparison["fine_tuned"]["latency_seconds"],
                        comparison["judge"]["latency_seconds"],
                    ],
                },
                "modality_composition": {
                    "status": "completed",
                    "reason": "",
                    "labels": list(comparison["prompt_package"]["evidence_counts"].keys()),
                    "values": list(comparison["prompt_package"]["evidence_counts"].values()),
                },
                "abnormal_lab_counts": {
                    "status": "completed",
                    "reason": "",
                    "labels": ["numeric", "text", "vision"],
                    "values": [
                        comparison["prompt_package"]["evidence_counts"].get("numeric", 0),
                        comparison["prompt_package"]["evidence_counts"].get("text", 0),
                        comparison["prompt_package"]["evidence_counts"].get("vision", 0),
                    ],
                },
            },
        }
        save_json_file(BASE_DIR / "data" / "outputs" / "latest_results.json", payload_to_save)
        return payload_to_save

    records = read_processed_records()
    if not records:
        raise HTTPException(status_code=400, detail="Once veri cekmelisin.")
    records, patients = assign_patient_groups(records)
    selected_patient = payload.selected_patient or (patients[0]["patient_key"] if patients else None)
    patient_records = filter_records_by_patient(records, selected_patient)
    if not patient_records:
        raise HTTPException(status_code=400, detail="Secilen hasta icin kayit bulunamadi.")

    comparison = inference_service.compare(patient_records, patients, selected_patient, payload.provider_mode)
    payload_to_save = {
        "records": patient_records,
        "patients": patients,
        "selected_patient": selected_patient,
        "patient_bundle": comparison["patient_bundle"],
        "results": {
            "baseline": {"output_text": comparison["baseline"]["output_text"]},
            "specialist": {"output_text": comparison["fine_tuned"]["output_text"]},
            "judge": {"output_text": comparison["judge"]["output_text"]},
        },
        "comparisons": [
            comparison["baseline"]["score"],
            comparison["fine_tuned"]["score"],
            comparison["judge"]["score"],
        ],
        "working_mode": payload.working_mode,
            "patient_summary": {
                "patient_label": comparison["patient_bundle"]["patient_label"],
                "record_count": len(patient_records),
                "modality_summary": comparison["prompt_package"]["evidence_counts"],
                "medical_summary": comparison["final_comment"]["general_summary"],
                "clinical_highlights": comparison["final_comment"]["main_points"],
                "safe_note": "Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.",
            },
        "evidence": comparison["patient_bundle"]["extracted_evidence"],
        "agent_outputs": {
            "data_prep_agent": comparison["prompt_package"],
        },
            "final_interpretation": {
                **comparison["final_comment"],
                "raw_model_outputs": {
                    "base_model": comparison["baseline"]["output_text"],
                    "fine_tuned_model": comparison["fine_tuned"]["output_text"],
                    "judge_model": comparison["judge"]["output_text"],
                },
            },
        "success": True,
        "mode": "training_inference",
        "message": "Temiz Turkce klinik yorum hazirlandi.",
        "warnings": [warning for warning in [comparison["baseline"].get("warning", ""), comparison["fine_tuned"].get("warning", "")] if warning],
        "pipelines": {
            "baseline": {
                "status": comparison["baseline"]["status"],
                "provider": comparison["baseline"]["provider"],
                "model": comparison["baseline"]["model"],
                "latency_seconds": comparison["baseline"]["latency_seconds"],
                "output": {"output_text": comparison["baseline"]["output_text"]},
                "scores": comparison["baseline"]["score"],
                "error": None,
                "reason": comparison["baseline"].get("warning", "") or ("Base VLM ayni gorsel ustunde yorum uretti." if comparison.get("visual_mode") else "Base foundation model tek prompt ile yorum uretti."),
                "summary_note": "Base foundation model sonucu" if not comparison.get("visual_mode") else "Base vision-language model sonucu",
            },
            "specialist": {
                "status": comparison["fine_tuned"]["status"],
                "provider": comparison["fine_tuned"]["provider"],
                "model": comparison["fine_tuned"]["model"],
                "latency_seconds": comparison["fine_tuned"]["latency_seconds"],
                "output": {"output_text": comparison["fine_tuned"]["output_text"]},
                "scores": comparison["fine_tuned"]["score"],
                "error": None,
                "reason": comparison["fine_tuned"].get("warning", "") or "Fine-tuned model sonucu uretildi.",
                "summary_note": "Egitilmis model sonucu" if not comparison.get("visual_mode") else "Fine-tuned vision-language model sonucu",
            },
            "judge": {
                "status": comparison["judge"]["status"],
                "provider": comparison["judge"]["provider"],
                "model": comparison["judge"]["model"],
                "latency_seconds": comparison["judge"]["latency_seconds"],
                "output": {"output_text": comparison["judge"]["output_text"]},
                "scores": comparison["judge"]["score"],
                "error": None,
                "reason": "Reviewer model base ve fine-tuned sonuclari degerlendirdi.",
                "summary_note": "Reviewer / judge sonucu",
            },
        },
        "comparison": {
            "status": "completed",
            "reason": "",
            "rows": [
                comparison["baseline"]["score"] | {"pipeline_name": "base_model"},
                comparison["fine_tuned"]["score"] | {"pipeline_name": "fine_tuned_model"},
                comparison["judge"]["score"] | {"pipeline_name": "reviewer_model"},
            ],
        },
        "charts": {
            "pipeline_scores": {
                "status": "completed",
                "reason": "",
                "labels": ["base_model", "fine_tuned_model", "reviewer_model"],
                "metrics": {
                    "coverage_score": [
                        comparison["baseline"]["score"]["coverage_score"],
                        comparison["fine_tuned"]["score"]["coverage_score"],
                        comparison["judge"]["score"]["coverage_score"],
                    ],
                    "clarity_score": [
                        comparison["baseline"]["score"]["clarity_score"],
                        comparison["fine_tuned"]["score"]["clarity_score"],
                        comparison["judge"]["score"]["clarity_score"],
                    ],
                    "privacy_safety_score": [
                        comparison["baseline"]["score"]["privacy_safety_score"],
                        comparison["fine_tuned"]["score"]["privacy_safety_score"],
                        comparison["judge"]["score"]["privacy_safety_score"],
                    ],
                    "consistency_score": [
                        comparison["baseline"]["score"]["consistency_score"],
                        comparison["fine_tuned"]["score"]["consistency_score"],
                        comparison["judge"]["score"]["consistency_score"],
                    ],
                    "clinical_usefulness_score": [
                        comparison["baseline"]["score"]["clinical_usefulness_score"],
                        comparison["fine_tuned"]["score"]["clinical_usefulness_score"],
                        comparison["judge"]["score"]["clinical_usefulness_score"],
                    ],
                },
            },
            "latency": {
                "status": "completed",
                "reason": "",
                "labels": ["base_model", "fine_tuned_model", "reviewer_model"],
                "values": [
                    comparison["baseline"]["latency_seconds"],
                    comparison["fine_tuned"]["latency_seconds"],
                    comparison["judge"]["latency_seconds"],
                ],
            },
            "modality_composition": {
                "status": "completed",
                "reason": "",
                "labels": list(comparison["prompt_package"]["evidence_counts"].keys()),
                "values": list(comparison["prompt_package"]["evidence_counts"].values()),
            },
            "abnormal_lab_counts": {
                "status": "completed",
                "reason": "",
                "labels": list(
                    comparison["patient_bundle"]["extracted_evidence"]["numeric"]
                    .get("summaries", {})
                    .get("abnormal_lab_counts_by_category", {})
                    .keys()
                ),
                "values": list(
                    comparison["patient_bundle"]["extracted_evidence"]["numeric"]
                    .get("summaries", {})
                    .get("abnormal_lab_counts_by_category", {})
                    .values()
                ),
            },
        },
    }

    save_json_file(BASE_DIR / "data" / "outputs" / "latest_results.json", payload_to_save)
    return payload_to_save


@app.get("/available-samples")
async def available_samples() -> dict[str, Any]:
    samples, active_model = load_heldout_test_samples()
    prepared = []
    for sample in samples:
        prepared.append(
            {
                "sample_id": sample.get("sample_id"),
                "label": sample.get("patient_label") or f"Test Ornegi - {sample.get('sample_type', 'sample')}",
                "sample_type": sample.get("sample_type"),
                "source_dataset": sample.get("source_dataset"),
                "has_image": bool(sample.get("image_path")),
                "lab_summary": sample.get("lab_summary", ""),
                "context_text": sample.get("context_text") or sample.get("text_context") or "",
                "target_preview": str(sample.get("target_text", ""))[:180],
            }
        )
    return {
        "success": True,
        "samples": prepared,
        "count": len(prepared),
        "active_model_dataset": active_model.get("dataset_dir") if active_model else None,
    }


@app.post("/privacy-terms")
async def update_privacy_terms(payload: PrivacyTermsUpdate) -> dict[str, Any]:
    terms = sorted({term.strip() for term in payload.sensitive_terms if term.strip()})
    save_json_file(BASE_DIR / "config" / "privacy_terms.json", {"sensitive_terms": terms})
    return {"status": "ok", "sensitive_terms": terms}


@app.get("/model-status", response_model=ModelStatusResponse)
async def get_model_status(provider_mode: str = "auto", working_mode: str = "compare") -> ModelStatusResponse:
    resolver = ModelResolver()
    records = read_processed_records()
    resolved = resolver.resolve(provider_mode, records, working_mode=working_mode)
    active_model = model_registry.get_active_model()
    payload = {k: resolved[k] for k in ["selected_provider", "selected_model", "selection_reason", "available_local_models", "available_api_models", "provider_mode", "role_routes"]}
    payload["active_trained_model"] = active_model or {}
    payload["inference_ready"] = bool(active_model)
    payload["status_message"] = (
        "Egitilmis model hazir. Web arayuzu inference icin kullanilabilir."
        if active_model
        else "Aktif fine-tuned model bulunamadi. Offline training calistirip checkpoint olusturman gerekir."
    )
    return ModelStatusResponse(**payload)


@app.get("/results", response_model=ResultsResponse)
async def get_results() -> ResultsResponse:
    payload = load_json_file(
        BASE_DIR / "data" / "outputs" / "latest_results.json",
        default={
            "records": [],
            "results": {},
            "comparisons": [],
            "patients": [],
            "selected_patient": None,
            "working_mode": "quick",
            "cache_hit": False,
            "execution_trace": [],
            "patient_summary": {},
            "patient_bundle": {},
            "evidence": {},
            "agent_outputs": {},
            "final_interpretation": {},
        },
    )
    return ResultsResponse(**payload)
