from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from src.data_prep import DataPreparationManager, build_samples_for_patient_bundle
from src.evidence import build_patient_bundle
from src.inference import InferenceService
from src.trainers import TrainingConfig, TrainingManager, check_text_training_dependencies
from src.utils import assign_patient_groups, filter_records_by_patient, load_json_file


def _select_small_demo_subset(records: list[dict[str, Any]], patients: list[dict[str, Any]], min_samples: int = 20, max_samples: int = 30) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    chosen_patients: list[dict[str, Any]] = []
    chosen_keys: list[str] = []
    sample_count = 0

    for patient in patients:
        bundle = build_patient_bundle(records, patient)
        patient_samples = build_samples_for_patient_bundle(bundle)
        if not patient_samples:
            continue
        chosen_patients.append(patient)
        chosen_keys.append(patient["patient_key"])
        sample_count += len(patient_samples)
        if sample_count >= min_samples:
            break

    subset_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for patient_key in chosen_keys:
        for record in filter_records_by_patient(records, patient_key):
            record_id = str(record.get("record_id"))
            if record_id in seen_ids:
                continue
            seen_ids.add(record_id)
            subset_records.append(record)

    return subset_records, chosen_patients, sample_count


def run_smoke_test(base_dir: Path | None = None) -> dict[str, Any]:
    project_dir = base_dir or Path(__file__).resolve().parent.parent
    records_payload = load_json_file(project_dir / "data" / "processed" / "records.json", default={"records": []}).get("records", [])
    if not records_payload:
        return {
            "ok": False,
            "real_finetuning_verified": False,
            "message": "Smoke test icin once gercek veri cekilmeli.",
        }

    records, patients = assign_patient_groups(records_payload)
    subset_records, subset_patients, estimated_sample_count = _select_small_demo_subset(records, patients)
    if not subset_records or not subset_patients:
        return {
            "ok": False,
            "real_finetuning_verified": False,
            "message": "Text/numeric smoke test icin yeterli hasta ornegi secilemedi.",
            "record_count": len(records),
            "patient_count": len(patients),
        }

    prep = DataPreparationManager(project_dir)
    prep_result = prep.prepare_dataset(
        subset_records,
        subset_patients,
        dataset_name="text_numeric_smoke_test",
        subset_size=20,
        seed=42,
    )
    if prep_result.sample_count < 20:
        return {
            "ok": False,
            "real_finetuning_verified": False,
            "message": "Smoke test icin en az 20 egitim ornegi uretilmedi.",
            "sample_count": prep_result.sample_count,
            "dataset_readiness": prep_result.dataset_readiness,
        }

    dependency_report = check_text_training_dependencies()
    trainer = TrainingManager(project_dir)
    base_model_ref = os.getenv("SMALL_DATA_BASE_MODEL", "google/flan-t5-small")
    status = trainer.start_training(
        TrainingConfig(
            dataset_dir=prep_result.output_dir,
            base_model_ref=base_model_ref,
            model_label="Small Data Smoke Test Model",
            trainer_type="text_instruction",
            epochs=1,
            learning_rate=2e-4,
            batch_size=1,
        )
    )

    started = time.time()
    while status.get("status") == "running" and (time.time() - started) < 180:
        time.sleep(1)
        status = trainer.get_status()

    if status.get("status") != "completed":
        return {
            "ok": False,
            "real_finetuning_verified": False,
            "message": "Tiny text/numeric smoke test egitimi tamamlanamadi.",
            "training_status": status,
            "dependencies": dependency_report,
            "sample_count": prep_result.sample_count,
        }

    selected_patient = subset_patients[0]["patient_key"]
    patient_records = filter_records_by_patient(subset_records, selected_patient)
    inference = InferenceService(project_dir)
    comparison = inference.compare(patient_records, subset_patients, selected_patient, provider_mode="auto")

    artifact_dir = status["artifacts"][0] if status.get("artifacts") else None
    checkpoint_exists = bool(artifact_dir and Path(artifact_dir).exists())
    training_backend = status.get("training_backend")
    real_finetuning_verified = training_backend in {"hf_seq2seq", "hf_causal_lm"}
    inference_ok = all(
        part.get("status") in {"completed", "skipped", "not_ready"}
        for part in [comparison["baseline"], comparison["fine_tuned"], comparison["judge"]]
    )

    message = (
        "Mini text/numeric smoke test tamamlandi."
        if real_finetuning_verified
        else "Mini text/numeric smoke test tamamlanamadi; gercek HF fine-tuning backend dogrulanmadi."
    )

    return {
        "ok": checkpoint_exists and inference_ok and real_finetuning_verified,
        "real_finetuning_verified": real_finetuning_verified,
        "message": message,
        "record_count": len(subset_records),
        "patient_count": len(subset_patients),
        "estimated_sample_count": estimated_sample_count,
        "sample_count": prep_result.sample_count,
        "train_count": prep_result.train_count,
        "val_count": prep_result.val_count,
        "test_count": prep_result.test_count,
        "sample_type_counts": prep_result.sample_type_counts,
        "text_only_sample_count": prep_result.text_only_sample_count,
        "numeric_context_sample_count": prep_result.numeric_context_sample_count,
        "multimodal_sample_count": prep_result.multimodal_sample_count,
        "dataset_readiness": prep_result.dataset_readiness,
        "dependencies": dependency_report,
        "training_started": True,
        "training_status": status.get("status"),
        "training_backend": training_backend,
        "checkpoint_created": checkpoint_exists,
        "checkpoint_or_artifact": artifact_dir,
        "inference_completed": inference_ok,
        "comparison_ready": True,
        "inference_models": {
            "base": comparison["baseline"].get("model"),
            "fine_tuned": comparison["fine_tuned"].get("model"),
            "judge": comparison["judge"].get("model"),
        },
        "compare_scores": {
            "base": comparison["baseline"]["score"]["clinical_usefulness_score"],
            "fine_tuned": comparison["fine_tuned"]["score"]["clinical_usefulness_score"],
            "judge": comparison["judge"]["score"]["clinical_usefulness_score"],
        },
        "final_outputs": {
            "base": comparison["baseline"].get("output_text"),
            "fine_tuned": comparison["fine_tuned"].get("output_text"),
            "judge": comparison["judge"].get("output_text"),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_smoke_test(), ensure_ascii=False, indent=2))
