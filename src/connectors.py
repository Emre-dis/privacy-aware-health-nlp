from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from src.loaders import load_file
from src.models import DocumentRecord
from src.privacy import PrivacyFilter
from src.utils import (
    DATASET_EXTENSIONS,
    ENABIZ_EXTENSIONS,
    detect_supported_extension,
    is_supported_file,
    make_record_id,
    short_text,
)


class BaseConnector(ABC):
    source_name: str
    source_mode: str
    supported_extensions: set[str]

    def __init__(self, base_path: Path, project_root: Path) -> None:
        self.path_existed = base_path.exists()
        self.base_path = base_path
        self.project_root = project_root
        self.base_path.mkdir(parents=True, exist_ok=True)

    def list_supported_files(self) -> list[Path]:
        return [
            path for path in self.base_path.rglob("*")
            if is_supported_file(path, self.supported_extensions)
        ]

    def build_scan_item(self, path: Path) -> dict[str, Any]:
        return {
            "source_mode": self.source_mode,
            "source_name": self.source_name,
            "filename": path.name,
            "file_path": str(path),
            "extension": detect_supported_extension(path),
            "last_modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
            "is_new": True,
        }

    def summarize_scan(self, files: list[Path]) -> dict[str, Any]:
        modalities: dict[str, int] = {}
        extensions: dict[str, int] = {}
        for path in files:
            extension = detect_supported_extension(path)
            extensions[extension] = extensions.get(extension, 0) + 1
            if extension in {".png", ".jpg", ".jpeg"}:
                modalities["image"] = modalities.get("image", 0) + 1
            elif extension in {".csv", ".csv.gz", ".json"}:
                modalities["structured"] = modalities.get("structured", 0) + 1
            else:
                modalities["text"] = modalities.get("text", 0) + 1
        return {
            "file_count": len(files),
            "detected_modalities": modalities,
            "source_summary": {
                "source_name": self.source_name,
                "source_mode": self.source_mode,
                "extensions": extensions,
                "path_exists": self.path_existed,
                "scanned_path": str(self.base_path),
            },
        }

    def build_record_from_path(self, path: Path) -> DocumentRecord:
        privacy_filter = PrivacyFilter(self.project_root)
        payload = load_file(path)
        raw_text = payload.get("raw_text", "")
        masked_text = privacy_filter.apply(raw_text)
        return DocumentRecord(
            record_id=make_record_id(),
            source_mode=self.source_mode,  # type: ignore[arg-type]
            source_name=self.source_name,
            source_table=payload.get("source_table"),
            document_type=payload["document_type"],
            filename=payload["filename"],
            modality=payload["modality"],
            raw_text=masked_text,
            parsed_values=payload.get("parsed_values", {}),
            file_path=payload["file_path"],
            metadata=payload.get("metadata", {}),
            fetched_at=datetime.utcnow(),
            privacy_applied=True,
            extracted_summary=short_text(masked_text, limit=180),
        )

    def build_error_record(self, path: Path, exc: Exception) -> DocumentRecord:
        return DocumentRecord(
            record_id=make_record_id(),
            source_mode=self.source_mode,  # type: ignore[arg-type]
            source_name=self.source_name,
            source_table=None,
            document_type="failed_document",
            filename=path.name,
            modality="unknown",
            raw_text=f"Document could not be parsed safely: {exc}",
            parsed_values={},
            file_path=str(path),
            metadata={},
            fetched_at=datetime.utcnow(),
            privacy_applied=True,
            extracted_summary="Document parsing failed.",
        )

    @abstractmethod
    def scan(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def fetch_records(self) -> list[DocumentRecord]:
        raise NotImplementedError


class ENabizDownloadsConnector(BaseConnector):
    source_name = "enabiz_downloads"
    source_mode = "ENABIZ_SOURCE"
    supported_extensions = ENABIZ_EXTENSIONS

    def scan(self) -> list[dict[str, Any]]:
        return [self.build_scan_item(path) for path in self.list_supported_files()]

    def fetch_records(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []

        for path in self.list_supported_files():
            try:
                records.append(self.build_record_from_path(path))
            except Exception as exc:
                records.append(self.build_error_record(path, exc))

        return records


class MIMICDemoConnector(BaseConnector):
    source_name = "mimic_demo"
    source_mode = "REAL_DATASET_SOURCE"
    supported_extensions = {".csv", ".csv.gz", ".json", ".txt"}

    def scan(self) -> list[dict[str, Any]]:
        return [self.build_scan_item(path) for path in self.list_supported_files()]

    def fetch_records(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []
        for path in self.list_supported_files():
            try:
                record = self.build_record_from_path(path)
                record.document_type = "clinical_tabular_dataset"
                record.modality = "structured"
                records.append(record)
            except Exception as exc:
                records.append(self.build_error_record(path, exc))
        return records


class CheXpertConnector(BaseConnector):
    source_name = "chexpert"
    source_mode = "REAL_DATASET_SOURCE"
    supported_extensions = DATASET_EXTENSIONS

    def scan(self) -> list[dict[str, Any]]:
        return [self.build_scan_item(path) for path in self.list_supported_files()]

    def fetch_records(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []
        for path in self.list_supported_files():
            try:
                record = self.build_record_from_path(path)
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    record.document_type = "chest_xray_image"
                    record.modality = "image"
                elif path.suffix.lower() in {".csv", ".json"}:
                    record.document_type = "chexpert_metadata"
                    record.modality = "structured"
                records.append(record)
            except Exception as exc:
                records.append(self.build_error_record(path, exc))
        return records


class GenericDatasetConnector(BaseConnector):
    source_mode = "REAL_DATASET_SOURCE"
    supported_extensions = DATASET_EXTENSIONS

    def __init__(self, base_path: Path, project_root: Path, dataset_name: str | None = None) -> None:
        super().__init__(base_path, project_root)
        self.source_name = dataset_name or base_path.name or "generic_real_dataset"

    def scan(self) -> list[dict[str, Any]]:
        return [self.build_scan_item(path) for path in self.list_supported_files()]

    def fetch_records(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []
        for path in self.list_supported_files():
            try:
                records.append(self.build_record_from_path(path))
            except Exception as exc:
                records.append(self.build_error_record(path, exc))
        return records


class LocalNotesConnector(BaseConnector):
    source_name = "local_notes"
    source_mode = "REAL_DATASET_SOURCE"
    supported_extensions = {".txt", ".csv", ".csv.gz", ".json"}

    def __init__(self, base_path: Path, project_root: Path, source_mode: str = "ENABIZ_SOURCE") -> None:
        super().__init__(base_path, project_root)
        self.source_mode = source_mode

    def scan(self) -> list[dict[str, Any]]:
        return [self.build_scan_item(path) for path in self.list_supported_files()]

    def fetch_records(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []
        for path in self.list_supported_files():
            try:
                records.append(self.build_record_from_path(path))
            except Exception as exc:
                records.append(self.build_error_record(path, exc))
        return records
