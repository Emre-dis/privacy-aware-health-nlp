from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.data_prep import DataPreparationManager
from src.trainers import TrainingConfig, TrainingManager
from src.utils import assign_patient_groups, load_json_file


def run_offline_training(
    base_dir: Path,
    dataset_name: str,
    base_model_ref: str,
    model_label: str,
    subset_size: int,
    seed: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
) -> dict:
    records_payload = load_json_file(base_dir / "data" / "processed" / "records.json", default={"records": []}).get("records", [])
    if not records_payload:
        raise ValueError("Offline training icin once gercek veri cekilip records.json olusturulmali.")

    records, patients = assign_patient_groups(records_payload)
    prep = DataPreparationManager(base_dir)
    prep_result = prep.prepare_dataset(
        records,
        patients,
        dataset_name=dataset_name,
        subset_size=subset_size,
        seed=seed,
    )
    trainer = TrainingManager(base_dir)
    status = trainer.start_training(
        TrainingConfig(
            dataset_dir=prep_result.output_dir,
            base_model_ref=base_model_ref,
            model_label=model_label,
            trainer_type="text_instruction",
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )
    )

    started = time.time()
    while status.get("status") == "running" and (time.time() - started) < 7200:
        time.sleep(2)
        status = trainer.get_status()

    return {
        "prepare": {
            "dataset_name": dataset_name,
            "original_sample_count": prep_result.original_sample_count,
            "selected_sample_count": prep_result.selected_sample_count,
            "train_count": prep_result.train_count,
            "val_count": prep_result.val_count,
            "test_count": prep_result.test_count,
            "sample_type_counts": prep_result.sample_type_counts,
            "source_dataset_counts": prep_result.source_dataset_counts,
        },
        "training": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline small-data training runner")
    parser.add_argument("--dataset-name", default="full_text_numeric_training")
    parser.add_argument("--base-model-ref", default="google/flan-t5-small")
    parser.add_argument("--model-label", default="FLAN-T5 Small Full Data")
    parser.add_argument("--subset-size", type=int, default=0, help="0 = tum uygun ornekler")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    result = run_offline_training(
        base_dir=base_dir,
        dataset_name=args.dataset_name,
        base_model_ref=args.base_model_ref,
        model_label=args.model_label,
        subset_size=args.subset_size,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
