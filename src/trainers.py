from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.model_registry import ModelRegistry


@dataclass
class TrainingConfig:
    dataset_dir: Path
    base_model_ref: str
    model_label: str
    trainer_type: str = "auto"
    epochs: int = 1
    learning_rate: float = 2e-4
    batch_size: int = 1


class TrainingManager:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.registry = ModelRegistry(base_dir)
        self.jobs_root = self.base_dir / "data" / "models" / "runs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._status: dict[str, Any] = {
            "status": "idle",
            "message": "Egitim henuz baslatilmadi.",
            "active_run_id": None,
            "history": [],
        }
        self._lock = threading.Lock()

    def start_training(self, config: TrainingConfig) -> dict[str, Any]:
        run_id = f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        run_dir = self.jobs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "dataset_dir": str(config.dataset_dir),
                    "base_model_ref": config.base_model_ref,
                    "model_label": config.model_label,
                    "trainer_type": config.trainer_type,
                    "epochs": config.epochs,
                    "learning_rate": config.learning_rate,
                    "batch_size": config.batch_size,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        with self._lock:
            self._status = {
                "status": "running",
                "message": "Egitim basladi.",
                "active_run_id": run_id,
                "run_dir": str(run_dir),
                "log_path": str(run_dir / "training.log"),
                "trainer_type": config.trainer_type,
                "training_backend": None,
                "epochs": config.epochs,
                "current_epoch": 0,
                "train_loss": [],
                "eval_metric": [],
                "artifacts": [],
                "warning": "",
                "history": self._status.get("history", []),
            }

        try:
            self._preload_training_backend(config)
        except Exception as exc:
            with self._lock:
                self._status["status"] = "failed"
                self._status["message"] = f"Egitim hatasi: {exc}"
            return self.get_status()

        thread = threading.Thread(target=self._run_training, args=(run_id, run_dir, config), daemon=True)
        thread.start()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._status))

    def _run_training(self, run_id: str, run_dir: Path, config: TrainingConfig) -> None:
        try:
            train_rows = self._read_jsonl(config.dataset_dir / "train.jsonl")
            val_rows = self._read_jsonl(config.dataset_dir / "val.jsonl")
            manifest = self._read_json(config.dataset_dir / "manifest.json")
            if not train_rows:
                raise ValueError("Egitim veri kumesi bos.")

            metrics_path = run_dir / "metrics.json"
            log_path = run_dir / "training.log"
            artifacts_dir = run_dir / "checkpoint-last"
            artifacts_dir.mkdir(parents=True, exist_ok=True)

            resolved_trainer = self._resolve_trainer_type(config.trainer_type, train_rows)
            warning = ""

            if resolved_trainer == "vision_language":
                if not self._has_image_samples(train_rows):
                    raise ValueError("Vision-language egitimi icin image_path + target_text eslesmeleri bulunamadi.")
                backend, warning = self._run_vision_language_training(config, train_rows, val_rows, run_dir, artifacts_dir, metrics_path)
                supports_vision = True
            else:
                backend, warning = self._run_text_training(config, train_rows, val_rows, run_dir, artifacts_dir, metrics_path)
                supports_vision = False

            log_path.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "trainer_type": resolved_trainer,
                        "training_backend": backend,
                        "epochs": config.epochs,
                        "train_samples": len(train_rows),
                        "val_samples": len(val_rows),
                        "selected_sample_count": manifest.get("selected_sample_count", len(train_rows) + len(val_rows)),
                        "warning": warning,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            model_metadata = {
                "model_id": f"fine_tuned_{run_id}",
                "run_id": run_id,
                "label": f"Fine-Tuned {config.model_label}",
                "base_model_ref": config.base_model_ref,
                "artifact_dir": str(artifacts_dir),
                "dataset_dir": str(config.dataset_dir),
                "training_backend": backend,
                "trainer_type": resolved_trainer,
                "supports_vision": supports_vision,
                "created_at": datetime.utcnow().isoformat(),
                "warning": warning,
            }
            self.registry.register_trained_model(model_metadata, activate=True)

            with self._lock:
                self._status["status"] = "completed"
                self._status["message"] = "Egitim tamamlandi. Checkpoint olusturuldu."
                self._status["trainer_type"] = resolved_trainer
                self._status["training_backend"] = backend
                self._status["artifacts"] = [str(artifacts_dir), str(metrics_path)]
                self._status["warning"] = warning
                self._status["history"].append(model_metadata)
        except Exception as exc:
            with self._lock:
                self._status["status"] = "failed"
                self._status["message"] = f"Egitim hatasi: {exc}"

    def _resolve_trainer_type(self, requested: str, train_rows: list[dict[str, Any]]) -> str:
        if requested in {"text_instruction", "vision_language"}:
            return requested
        return "vision_language" if self._has_image_samples(train_rows) else "text_instruction"

    def _has_image_samples(self, rows: list[dict[str, Any]]) -> bool:
        for row in rows:
            image_path = row.get("image_path")
            if image_path and Path(str(image_path)).exists() and row.get("target_text"):
                return True
        return False

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _run_text_training(
        self,
        config: TrainingConfig,
        train_rows: list[dict[str, Any]],
        val_rows: list[dict[str, Any]],
        run_dir: Path,
        artifacts_dir: Path,
        metrics_path: Path,
    ) -> tuple[str, str]:
        if not self._supports_transformers_load(config.base_model_ref):
            raise ValueError("Secilen text modeli Hugging Face veya yerel model klasoru olarak yuklenebilir olmali.")

        model_kind = self._detect_text_model_kind(config.base_model_ref)

        if model_kind == "seq2seq":
            try:
                from transformers.data.data_collator import DataCollatorForSeq2Seq
                from transformers.models.auto.modeling_auto import AutoModelForSeq2SeqLM
                from transformers.models.auto.tokenization_auto import AutoTokenizer
                from transformers.trainer_seq2seq import Seq2SeqTrainer
                from transformers.training_args_seq2seq import Seq2SeqTrainingArguments
            except Exception as exc:
                raise ValueError(f"Seq2seq fine-tuning icin gerekli HF kutuphaneleri yuklenemedi: {exc}") from exc

            tokenizer = AutoTokenizer.from_pretrained(config.base_model_ref)
            model = AutoModelForSeq2SeqLM.from_pretrained(config.base_model_ref)
            dataset = self._build_hf_seq2seq_dataset(train_rows, val_rows, tokenizer)
            args = Seq2SeqTrainingArguments(
                output_dir=str(run_dir),
                num_train_epochs=config.epochs,
                per_device_train_batch_size=config.batch_size,
                per_device_eval_batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                eval_strategy="epoch",
                logging_strategy="epoch",
                save_strategy="epoch",
                predict_with_generate=True,
                report_to=[],
                remove_unused_columns=False,
            )
            trainer = Seq2SeqTrainer(
                model=model,
                args=args,
                train_dataset=dataset["train"],
                eval_dataset=dataset["validation"],
                data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
            )
            trainer.train()
            trainer.save_model(str(artifacts_dir))
            tokenizer.save_pretrained(str(artifacts_dir))
            log_history = trainer.state.log_history
            self._update_metrics_from_history(log_history)
            metrics_path.write_text(json.dumps(log_history, ensure_ascii=False, indent=2), encoding="utf-8")
            return "hf_seq2seq", ""

        try:
            from transformers.models.auto.modeling_auto import AutoModelForCausalLM
            from transformers.models.auto.tokenization_auto import AutoTokenizer
            from transformers.trainer import Trainer
            from transformers.training_args import TrainingArguments
        except Exception as exc:
            raise ValueError(f"Causal LM fine-tuning icin gerekli HF kutuphaneleri yuklenemedi: {exc}") from exc

        tokenizer = AutoTokenizer.from_pretrained(config.base_model_ref)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(config.base_model_ref)
        dataset = self._build_hf_causal_dataset(train_rows, val_rows, tokenizer)
        args = TrainingArguments(
            output_dir=str(run_dir),
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            eval_strategy="epoch",
            logging_strategy="epoch",
            save_strategy="epoch",
            report_to=[],
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
        )
        trainer.train()
        trainer.save_model(str(artifacts_dir))
        tokenizer.save_pretrained(str(artifacts_dir))
        log_history = trainer.state.log_history
        self._update_metrics_from_history(log_history)
        metrics_path.write_text(json.dumps(log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        return "hf_causal_lm", ""

    def _run_vision_language_training(
        self,
        config: TrainingConfig,
        train_rows: list[dict[str, Any]],
        val_rows: list[dict[str, Any]],
        run_dir: Path,
        artifacts_dir: Path,
        metrics_path: Path,
    ) -> tuple[str, str]:
        dependency_report = check_vision_dependencies()
        if not dependency_report["ok"]:
            raise ValueError(dependency_report["message"])

        from PIL import Image
        from torch.utils.data import Dataset
        from transformers import AutoProcessor, Trainer, TrainingArguments

        if not self._supports_transformers_load(config.base_model_ref):
            raise ValueError("Secilen vision-language model yerel/Hugging Face uyumlu bir yol olmali.")

        processor = AutoProcessor.from_pretrained(config.base_model_ref)
        model = self._load_vlm_model(config.base_model_ref)
        warning = ""

        class VisionDataset(Dataset):
            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self.rows = [row for row in rows if row.get("image_path") and Path(str(row["image_path"])).exists() and row.get("target_text")]

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, index: int) -> dict[str, Any]:
                return self.rows[index]

        class VisionCollator:
            def __init__(self, processor_obj: Any) -> None:
                self.processor = processor_obj

            def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
                images = []
                prompts = []
                targets = []
                for feature in features:
                    image = Image.open(feature["image_path"]).convert("RGB")
                    prompt = feature.get("input_text", "Bu medikal goruntuyu yorumla.")
                    if feature.get("text_context"):
                        prompt = f"{prompt}\nBaglam: {feature['text_context']}"
                    images.append(image)
                    prompts.append(prompt)
                    targets.append(feature.get("target_text", ""))

                encoded = self.processor(
                    images=images,
                    text=prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                label_batch = self.processor(
                    text=targets,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                labels = label_batch["input_ids"]
                pad_id = getattr(self.processor, "tokenizer", None).pad_token_id if getattr(self.processor, "tokenizer", None) else None
                if pad_id is not None:
                    labels = labels.clone()
                    labels[labels == pad_id] = -100
                encoded["labels"] = labels
                return encoded

        train_dataset = VisionDataset(train_rows)
        val_dataset = VisionDataset(val_rows or train_rows[:1])
        if len(train_dataset) == 0:
            raise ValueError("Vision-language egitimi icin kullanilabilir image-text ciftleri bulunamadi.")

        args = TrainingArguments(
            output_dir=str(run_dir),
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            evaluation_strategy="epoch",
            logging_strategy="epoch",
            save_strategy="epoch",
            report_to=[],
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=VisionCollator(processor),
        )
        trainer.train()
        trainer.save_model(str(artifacts_dir))
        processor.save_pretrained(str(artifacts_dir))
        log_history = trainer.state.log_history
        self._update_metrics_from_history(log_history)
        metrics_path.write_text(json.dumps(log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        return "transformers_vision_language", warning

    def _load_vlm_model(self, model_ref: str) -> Any:
        loader_errors: list[str] = []
        try:
            from transformers import AutoModelForVision2Seq

            return AutoModelForVision2Seq.from_pretrained(model_ref)
        except Exception as exc:
            loader_errors.append(f"AutoModelForVision2Seq: {exc}")
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(model_ref)
        except Exception as exc:
            loader_errors.append(f"AutoModelForImageTextToText: {exc}")
        raise ValueError("Secilen model vision-language olarak yuklenemedi. " + " | ".join(loader_errors))

    def _detect_text_model_kind(self, base_model_ref: str) -> str:
        lowered = base_model_ref.lower()
        if any(token in lowered for token in ["t5", "flan"]):
            return "seq2seq"
        return "causal"

    def _serialize_prompt(self, row: dict[str, Any]) -> str:
        prompt = row.get("input_text", "")
        lab_summary = row.get("lab_summary", "")
        context = row.get("context_text", "") or row.get("text_context", "")
        structured = row.get("structured_input")
        if lab_summary:
            prompt = f"{prompt}\nLab Ozeti:\n{lab_summary}"
        if structured:
            prompt = f"{prompt}\nYapilandirilmis veri: {json.dumps(structured, ensure_ascii=False)}"
        if context:
            prompt = f"{prompt}\nKlinik Baglam: {context}"
        prompt = f"{prompt}\nYanitini Turkce ver. Bilgilendirme amacli guvenli medikal dil kullan. Kesin tani koyma."
        return prompt.strip()

    def _build_hf_seq2seq_dataset(self, train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
        from datasets import Dataset

        def convert(rows: list[dict[str, Any]]) -> Any:
            serialized = [
                {
                    "input_text": self._serialize_prompt(row),
                    "target_text": row.get("target_text", ""),
                }
                for row in rows
                if row.get("target_text")
            ]
            dataset = Dataset.from_list(serialized)
            source_columns = list(dataset.column_names)

            def tokenize(batch: dict[str, Any]) -> dict[str, Any]:
                model_inputs = tokenizer(batch["input_text"], truncation=True, padding="max_length", max_length=512)
                labels = tokenizer(text_target=batch["target_text"], truncation=True, padding="max_length", max_length=256)
                model_inputs["labels"] = labels["input_ids"]
                return model_inputs

            tokenized = dataset.map(tokenize, batched=True, remove_columns=source_columns)
            tokenized.set_format(type="torch")
            return tokenized

        return {
            "train": convert(train_rows),
            "validation": convert(val_rows or train_rows[:1]),
        }

    def _build_hf_causal_dataset(self, train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
        from datasets import Dataset

        def convert(rows: list[dict[str, Any]]) -> Any:
            serialized = []
            for row in rows:
                target = row.get("target_text", "")
                if not target:
                    continue
                prompt = self._serialize_prompt(row)
                full_text = f"<|user|>\n{prompt}\n<|assistant|>\n{target}"
                serialized.append({"text": full_text})
            dataset = Dataset.from_list(serialized)
            source_columns = list(dataset.column_names)

            def tokenize(batch: dict[str, Any]) -> dict[str, Any]:
                encoded = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=512)
                encoded["labels"] = [list(ids) for ids in encoded["input_ids"]]
                return encoded

            tokenized = dataset.map(tokenize, batched=True, remove_columns=source_columns)
            tokenized.set_format(type="torch")
            return tokenized

        return {
            "train": convert(train_rows),
            "validation": convert(val_rows or train_rows[:1]),
        }

    def _update_metrics_from_history(self, history: list[dict[str, Any]]) -> None:
        with self._lock:
            for row in history:
                if "epoch" in row:
                    self._status["current_epoch"] = int(row["epoch"])
                if "loss" in row:
                    self._status["train_loss"].append(row["loss"])
                if "eval_loss" in row:
                    self._status["eval_metric"].append(row["eval_loss"])

    def _supports_transformers_load(self, base_model_ref: str) -> bool:
        if Path(base_model_ref).exists():
            return True
        return ":" not in base_model_ref

    def _preload_training_backend(self, config: TrainingConfig) -> None:
        try:
            import huggingface_hub
            import huggingface_hub.utils  # noqa: F401
            from huggingface_hub import logging as _hub_logging  # noqa: F401
        except Exception as exc:
            raise ValueError(f"Hugging Face Hub kutuphanesi hazir degil: {exc}") from exc

        trainer_type = config.trainer_type
        model_kind = self._detect_text_model_kind(config.base_model_ref)
        if trainer_type == "vision_language":
            try:
                from transformers.models.auto.processing_auto import AutoProcessor  # noqa: F401
                from transformers.trainer import Trainer  # noqa: F401
                from transformers.training_args import TrainingArguments  # noqa: F401
            except Exception as exc:
                raise ValueError(f"Vision-language egitimi icin gerekli kutuphaneler preload edilemedi: {exc}") from exc
            return

        if model_kind == "seq2seq":
            try:
                from transformers.data.data_collator import DataCollatorForSeq2Seq  # noqa: F401
                from transformers.models.auto.modeling_auto import AutoModelForSeq2SeqLM  # noqa: F401
                from transformers.models.auto.tokenization_auto import AutoTokenizer  # noqa: F401
                from transformers.trainer_seq2seq import Seq2SeqTrainer  # noqa: F401
                from transformers.training_args_seq2seq import Seq2SeqTrainingArguments  # noqa: F401
            except Exception as exc:
                raise ValueError(f"Seq2seq egitimi icin gerekli kutuphaneler preload edilemedi: {exc}") from exc
            return

        try:
            from transformers.models.auto.modeling_auto import AutoModelForCausalLM  # noqa: F401
            from transformers.models.auto.tokenization_auto import AutoTokenizer  # noqa: F401
            from transformers.trainer import Trainer  # noqa: F401
            from transformers.training_args import TrainingArguments  # noqa: F401
        except Exception as exc:
            raise ValueError(f"Causal LM egitimi icin gerekli kutuphaneler preload edilemedi: {exc}") from exc

def check_vision_dependencies() -> dict[str, Any]:
    required = {
        "transformers": False,
        "datasets": False,
        "peft": False,
        "accelerate": False,
        "pillow": False,
    }
    details: dict[str, str] = {}

    modules = {
        "transformers": "transformers",
        "datasets": "datasets",
        "peft": "peft",
        "accelerate": "accelerate",
        "pillow": "PIL",
    }
    for key, module_name in modules.items():
        try:
            __import__(module_name)
            required[key] = True
        except Exception as exc:
            details[key] = str(exc)

    return {
        "ok": all(required.values()),
        "required": required,
        "details": details,
        "message": "Vision training icin gerekli bagimliliklar hazir." if all(required.values()) else "Vision training icin gerekli bagimliliklar eksik.",
    }


def check_text_training_dependencies() -> dict[str, Any]:
    required = {
        "transformers": False,
        "datasets": False,
        "torch": False,
        "sentencepiece": False,
    }
    details: dict[str, str] = {}

    modules = {
        "transformers": "transformers",
        "datasets": "datasets",
        "torch": "torch",
        "sentencepiece": "sentencepiece",
    }
    for key, module_name in modules.items():
        try:
            __import__(module_name)
            required[key] = True
        except Exception as exc:
            details[key] = str(exc)

    return {
        "ok": all(required.values()),
        "required": required,
        "details": details,
        "message": "Text/numeric fine-tuning icin gerekli bagimliliklar hazir."
        if all(required.values())
        else "Text/numeric fine-tuning icin gerekli bagimliliklar eksik.",
    }
