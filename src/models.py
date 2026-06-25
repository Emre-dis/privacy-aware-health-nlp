from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    source_mode: Literal["ENABIZ_SOURCE", "REAL_DATASET_SOURCE"] = "ENABIZ_SOURCE"
    source_path: str | None = None
    dataset_name: str | None = None


class FetchRequest(BaseModel):
    source_mode: Literal["ENABIZ_SOURCE", "REAL_DATASET_SOURCE"] = "ENABIZ_SOURCE"
    source_path: str | None = None
    dataset_name: str | None = None


class AnalyzeRequest(BaseModel):
    pipeline: Literal["all", "baseline", "specialist", "judge"] = "all"
    source_mode: Literal["ENABIZ_SOURCE", "REAL_DATASET_SOURCE"] = "ENABIZ_SOURCE"
    source_path: str | None = None
    dataset_name: str | None = None
    provider_mode: Literal["auto", "local_only", "api_only"] = "auto"
    working_mode: Literal["quick", "compare"] = "quick"
    selected_patient: str | None = None
    selected_sample_id: str | None = None


class PrivacyTermsUpdate(BaseModel):
    sensitive_terms: list[str]


class PrepareDatasetRequest(BaseModel):
    dataset_name: str = "medical_training_dataset"
    subset_size: int = 100
    seed: int = 42


class TrainingRequest(BaseModel):
    dataset_name: str = "medical_training_dataset"
    base_model_ref: str = "google/flan-t5-small"
    model_label: str = "FLAN-T5 Small"
    trainer_type: Literal["auto", "text_instruction", "vision_language"] = "auto"
    epochs: int = 1
    learning_rate: float = 2e-4
    batch_size: int = 1


class DocumentRecord(BaseModel):
    record_id: str
    source_mode: Literal["ENABIZ_SOURCE", "REAL_DATASET_SOURCE"]
    source_name: str
    source_table: str | None = None
    document_type: str
    filename: str
    modality: str
    raw_text: str
    parsed_values: dict[str, Any] = Field(default_factory=dict)
    file_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    fetched_at: datetime
    privacy_applied: bool = False
    extracted_summary: str = ""
    patient_key: str = "patient_1"
    patient_label: str = "Hasta 1"
    record_date: str | None = None


class AnalysisResult(BaseModel):
    pipeline_name: str
    output_text: str
    details: dict[str, Any] = Field(default_factory=dict)
    latency_seconds: float
    final_note: str = "Bu cikti bilgilendirme amaclidir, tibbi tani degildir."


class EvaluationResult(BaseModel):
    pipeline_name: str
    coverage_score: float
    clarity_score: float
    privacy_safety_score: float
    consistency_score: float
    clinical_usefulness_score: float
    latency_seconds: float
    provider_model: str = ""
    specialization_note: str = ""
    evidence_profile: dict[str, Any] = Field(default_factory=dict)
    final_comment: str


class ResultsResponse(BaseModel):
    records: list[dict[str, Any]] = Field(default_factory=list)
    results: dict[str, Any] = Field(default_factory=dict)
    comparisons: list[dict[str, Any]] = Field(default_factory=list)
    patients: list[dict[str, Any]] = Field(default_factory=list)
    selected_patient: str | None = None
    working_mode: str = "quick"
    cache_hit: bool = False
    execution_trace: list[str] = Field(default_factory=list)
    patient_summary: dict[str, Any] = Field(default_factory=dict)
    patient_bundle: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    final_interpretation: dict[str, Any] = Field(default_factory=dict)


class ModelStatusResponse(BaseModel):
    selected_provider: str
    selected_model: str
    selection_reason: str
    available_local_models: list[str] = Field(default_factory=list)
    available_api_models: list[str] = Field(default_factory=list)
    provider_mode: str
    role_routes: dict[str, Any] = Field(default_factory=dict)
    active_trained_model: dict[str, Any] = Field(default_factory=dict)
    inference_ready: bool = False
    status_message: str = ""
