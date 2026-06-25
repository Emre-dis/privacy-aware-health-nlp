from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.analysis_utils import build_patient_summary, build_structured_sections, compose_final_interpretation
from src.evidence import build_numeric_interpretation, build_patient_bundle, build_text_interpretation, build_vision_interpretation
from src.models import AnalysisResult
from src.utils import short_text


PIPELINE_ORDER = ["baseline", "specialist", "judge"]


class PipelineRunner:
    def __init__(self, base_dir: Path, agents: dict[str, Any], evaluator: Any, settings: dict[str, Any]) -> None:
        self.base_dir = base_dir
        self.agents = agents
        self.evaluator = evaluator
        self.settings = settings

    def baseline_pipeline(self, patient_bundle: dict[str, Any]) -> AnalysisResult:
        started = time.perf_counter()
        compact = patient_bundle["compact_evidence"]
        numeric_summary = build_numeric_interpretation(patient_bundle["extracted_evidence"]["numeric"])
        text_summary = build_text_interpretation(patient_bundle["extracted_evidence"]["text"])
        vision_summary = build_vision_interpretation(patient_bundle["extracted_evidence"]["vision"])
        prompt = "\n".join(
            [
                f"Patient: {patient_bundle['patient_label']}",
                f"Numeric summary: {numeric_summary}",
                f"Text summary: {text_summary}",
                f"Vision summary: {vision_summary}",
                f"Missing modalities: {', '.join(compact['missing_modalities']) or 'none'}",
            ]
        )
        raw_output = self.agents["baseline_client"].analyze(
            "Asagidaki compact evidence ozetlerini tek modelle yorumla ve hasta bazli genel degerlendirme uret:\n" + prompt
        )
        sections = build_structured_sections(
            records=patient_bundle["text_records"] + patient_bundle["numeric_records"] + patient_bundle["vision_records"],
            generated_text=raw_output,
            pipeline_name="Baseline",
            text_summary=text_summary,
            numeric_summary=numeric_summary,
            vision_summary=vision_summary,
            findings=[numeric_summary, text_summary, vision_summary, short_text(raw_output, 180)],
        )
        return AnalysisResult(
            pipeline_name="baseline",
            output_text=self._format_output(sections),
            details={
                "sections": sections,
                "evidence": patient_bundle["extracted_evidence"],
                "provider": self.agents["baseline_route"]["provider"],
                "model": self.agents["baseline_route"]["model"],
                "routing_reason": self.agents["baseline_route"]["reason"],
                "pipeline_meta": {
                    "executed_agents": ["baseline"],
                    "used_evidence_counts": {
                        "numeric": len(patient_bundle["extracted_evidence"]["numeric"].get("compact_items", [])),
                        "text": len(patient_bundle["extracted_evidence"]["text"].get("compact_items", [])),
                        "vision": len(patient_bundle["extracted_evidence"]["vision"].get("compact_items", [])),
                    },
                    "signal_count": len(patient_bundle["extracted_evidence"]["numeric"].get("signals", {}).get("items", [])),
                    "filtered_low_value_count": 0,
                    "low_value_filtering": False,
                    "vision_used": patient_bundle["extracted_evidence"]["vision"].get("available", False),
                    "summary_note": "Baseline tek model ile tum compact evidence'i tek promptta yorumladi.",
                },
            },
            latency_seconds=time.perf_counter() - started,
        )

    def specialist_pipeline(self, patient_bundle: dict[str, Any], working_mode: str) -> AnalysisResult:
        started = time.perf_counter()
        numeric_result = self.agents["numeric_agent"].run(patient_bundle["extracted_evidence"]["numeric"])
        text_result = self.agents["text_agent"].run(patient_bundle["extracted_evidence"]["text"])
        if patient_bundle["extracted_evidence"]["vision"]["available"]:
            vision_result = self.agents["vision_agent"].run(patient_bundle["extracted_evidence"]["vision"])
        else:
            vision_result = {
                "agent_name": "VisionAgent",
                "route": self.agents["vision_agent"].route_info(),
                "summary": "Bu hasta icin gorsel modality yok veya uygun gorsel kanit bulunmadi.",
                "findings": ["Vision branch skipped."],
                "evidence": [],
                "limitations": ["Vision modality olmadigi icin calistirilmadi."],
                "stats": {"vision_evidence_count": 0},
                "model_note": "Vision provider gerekmedi.",
            }
        fusion_result = self.agents["fusion_agent"].run(patient_bundle, numeric_result, text_result, vision_result)
        sections = build_structured_sections(
            records=patient_bundle["text_records"] + patient_bundle["numeric_records"] + patient_bundle["vision_records"],
            generated_text=fusion_result["summary"],
            pipeline_name="Specialist Agents",
            text_summary=text_result["summary"],
            numeric_summary=numeric_result["summary"],
            vision_summary=vision_result["summary"],
            findings=fusion_result.get("findings", []),
            limitations=fusion_result.get("limitations", []),
        )
        return AnalysisResult(
            pipeline_name="specialist",
            output_text=self._format_output(sections),
            details={
                "working_mode": working_mode,
                "sections": sections,
                "agent_outputs": {
                    "numeric_agent": numeric_result,
                    "text_agent": text_result,
                    "vision_agent": vision_result,
                    "fusion_agent": fusion_result,
                },
                "provider": fusion_result["route"]["provider"],
                "model": fusion_result["route"]["model"],
                "routing_reason": fusion_result["route"]["reason"],
                "evidence": patient_bundle["extracted_evidence"],
                "pipeline_meta": {
                    "executed_agents": ["numeric_agent", "text_agent"] + (["vision_agent"] if patient_bundle["extracted_evidence"]["vision"]["available"] else []) + ["fusion_agent"],
                    "used_evidence_counts": {
                        "numeric": numeric_result.get("stats", {}).get("high_reliability_count", 0),
                        "text": text_result.get("stats", {}).get("text_evidence_count", 0),
                        "vision": vision_result.get("stats", {}).get("vision_evidence_count", 0),
                    },
                    "signal_count": numeric_result.get("stats", {}).get("signal_count", 0),
                    "filtered_low_value_count": numeric_result.get("stats", {}).get("low_value_filtered_count", 0),
                    "low_value_filtering": True,
                    "vision_used": patient_bundle["extracted_evidence"]["vision"]["available"],
                    "summary_note": "Specialist pipeline numeric ve text evidence'i ayri ajanlarla isledi; fusion ile birlestirdi.",
                },
            },
            latency_seconds=time.perf_counter() - started,
        )

    def judge_pipeline(
        self,
        baseline_result: AnalysisResult | None,
        specialist_result: AnalysisResult | None,
        patient_bundle: dict[str, Any],
    ) -> AnalysisResult:
        started = time.perf_counter()
        if specialist_result is None and baseline_result is None:
            raise ValueError("Judge pipeline suitable output bulamadi.")

        baseline_payload = baseline_result.model_dump() if baseline_result else {"output_text": "", "details": {}}
        specialist_payload = specialist_result.model_dump() if specialist_result else {"output_text": "", "details": {}}

        judged = self.agents["judge_agent"].run(
            baseline_payload,
            specialist_payload,
            patient_bundle["extracted_evidence"],
        )
        specialist_details = specialist_result.details.get("agent_outputs", {}) if specialist_result else {}
        sections = build_structured_sections(
            records=patient_bundle["text_records"] + patient_bundle["numeric_records"] + patient_bundle["vision_records"],
            generated_text=judged["summary"],
            pipeline_name="Judge Review",
            text_summary=specialist_details.get("text_agent", {}).get("summary", "Text akisi denetlendi."),
            numeric_summary=specialist_details.get("numeric_agent", {}).get("summary", "Numeric akisi denetlendi."),
            vision_summary=specialist_details.get("vision_agent", {}).get("summary", "Vision akisi denetlendi."),
            findings=judged.get("findings", []),
            limitations=judged.get("limitations", []),
        )
        return AnalysisResult(
            pipeline_name="judge",
            output_text=self._format_output(sections),
            details={
                "sections": sections,
                "agent_outputs": {**specialist_details, "judge_agent": judged},
                "provider": judged["route"]["provider"],
                "model": judged["route"]["model"],
                "comparison_provider": (specialist_result.details.get("provider", "") if specialist_result else ""),
                "routing_reason": judged["route"]["reason"],
                "evidence": patient_bundle["extracted_evidence"],
                "pipeline_meta": {
                    "executed_agents": ["judge_agent"],
                    "used_evidence_counts": (specialist_result.details.get("pipeline_meta", {}).get("used_evidence_counts", {}) if specialist_result else {}),
                    "signal_count": (specialist_result.details.get("pipeline_meta", {}).get("signal_count", 0) if specialist_result else 0),
                    "filtered_low_value_count": (specialist_result.details.get("pipeline_meta", {}).get("filtered_low_value_count", 0) if specialist_result else 0),
                    "low_value_filtering": True,
                    "vision_used": (specialist_result.details.get("pipeline_meta", {}).get("vision_used", False) if specialist_result else False),
                    "summary_note": "Judge baseline ve specialist ciktilarini evidence ile capraz kontrol etti.",
                },
            },
            latency_seconds=time.perf_counter() - started,
        )

    def _format_output(self, sections: dict[str, Any]) -> str:
        return (
            f"Kisa genel ozet:\n{sections['general_summary']}\n\n"
            f"Ana bulgular:\n- " + "\n- ".join(sections["main_findings"]) + "\n\n"
            f"Sayisal verilerden cikarimlar:\n- " + "\n- ".join(sections["numeric_insights"]) + "\n\n"
            f"Metin verilerden cikarimlar:\n- " + "\n- ".join(sections["text_insights"]) + "\n\n"
            f"Gorsel verilerden cikarimlar:\n- " + "\n- ".join(sections["vision_insights"]) + "\n\n"
            f"Eksik veri / limitasyon:\n- " + "\n- ".join(sections["limitations"]) + "\n\n"
            f"Guvenli kullanim notu:\n{sections['safe_note']}"
        )

    def _empty_pipeline_entry(self, name: str, status: str, reason: str) -> dict[str, Any]:
        return {
            "status": status,
            "provider": None,
            "model": None,
            "latency_seconds": 0.0,
            "output": None,
            "scores": None,
            "error": None if status != "error" else reason,
            "reason": reason,
            "executed_agents": [],
            "used_evidence_count": {"numeric": 0, "text": 0, "vision": 0},
            "used_signal_count": 0,
            "modality_count_used": 0,
            "structured_vs_generic_ratio": None,
            "summary_note": f"{name.capitalize()} pipeline: {reason}",
        }

    def _completed_pipeline_entry(self, result: AnalysisResult, score: dict[str, Any]) -> dict[str, Any]:
        meta = result.details.get("pipeline_meta", {})
        used_counts = meta.get("used_evidence_counts", {})
        total_used = sum(int(value or 0) for value in used_counts.values())
        return {
            "status": "completed",
            "provider": result.details.get("provider"),
            "model": result.details.get("model"),
            "latency_seconds": round(result.latency_seconds, 2),
            "output": result.model_dump(),
            "scores": score,
            "error": None,
            "reason": result.details.get("routing_reason", ""),
            "executed_agents": meta.get("executed_agents", []),
            "used_evidence_count": used_counts,
            "used_signal_count": meta.get("signal_count", 0),
            "modality_count_used": sum(1 for value in used_counts.values() if (value or 0) > 0),
            "structured_vs_generic_ratio": round(min(1.0, total_used / max(1, total_used + 4)), 2) if total_used else 0.0,
            "summary_note": meta.get("summary_note", ""),
        }

    def _error_pipeline_entry(self, name: str, error: Exception) -> dict[str, Any]:
        return {
            "status": "error",
            "provider": None,
            "model": None,
            "latency_seconds": 0.0,
            "output": None,
            "scores": None,
            "error": str(error),
            "reason": f"{name} pipeline tamamlanamadi.",
            "executed_agents": [],
            "used_evidence_count": {"numeric": 0, "text": 0, "vision": 0},
            "used_signal_count": 0,
            "modality_count_used": 0,
            "structured_vs_generic_ratio": None,
            "summary_note": f"{name.capitalize()} pipeline hata verdi.",
        }

    def _evaluate_result(self, name: str, result: AnalysisResult, records: list[dict[str, Any]]) -> dict[str, Any]:
        return self.evaluator.evaluate(name, result.output_text, records, result.latency_seconds, details=result.details).model_dump()

    def _build_charts(self, pipelines: dict[str, Any], patient_bundle: dict[str, Any], working_mode: str) -> dict[str, Any]:
        modality_counts = {
            "text": len(patient_bundle["extracted_evidence"]["text"].get("items", [])),
            "numeric": len(patient_bundle["extracted_evidence"]["numeric"].get("high_reliability_items", [])),
            "vision": len(patient_bundle["extracted_evidence"]["vision"].get("items", [])),
        }
        abnormal_counts = patient_bundle["extracted_evidence"]["numeric"].get("summaries", {}).get("abnormal_lab_counts_by_category", {})

        if working_mode != "compare":
            return {
                "pipeline_scores": {
                    "status": "skipped",
                    "reason": "Pipeline score chart sadece Compare Mode'da uretilir.",
                    "labels": [],
                    "metrics": {},
                },
                "latency": {
                    "status": "skipped",
                    "reason": "Latency chart sadece Compare Mode'da uretilir.",
                    "labels": [],
                    "values": [],
                },
                "modality_composition": {
                    "status": "completed",
                    "reason": "",
                    "labels": list(modality_counts.keys()),
                    "values": list(modality_counts.values()),
                },
                "abnormal_lab_counts": {
                    "status": "completed",
                    "reason": "",
                    "labels": list(abnormal_counts.keys()),
                    "values": list(abnormal_counts.values()),
                },
            }

        completed = {name: payload for name, payload in pipelines.items() if payload.get("status") == "completed" and payload.get("scores")}
        return {
            "pipeline_scores": {
                "status": "completed" if completed else "skipped",
                "reason": "" if completed else "Compare mode chart verisi olusmadi.",
                "labels": list(completed.keys()),
                "metrics": {
                    metric: [completed[name]["scores"].get(metric, 0) for name in completed]
                    for metric in [
                        "coverage_score",
                        "clarity_score",
                        "privacy_safety_score",
                        "consistency_score",
                        "clinical_usefulness_score",
                    ]
                },
            },
            "latency": {
                "status": "completed" if completed else "skipped",
                "reason": "" if completed else "Compare mode latency verisi olusmadi.",
                "labels": list(completed.keys()),
                "values": [completed[name].get("latency_seconds", 0) for name in completed],
            },
            "modality_composition": {
                "status": "completed",
                "reason": "",
                "labels": list(modality_counts.keys()),
                "values": list(modality_counts.values()),
            },
            "abnormal_lab_counts": {
                "status": "completed",
                "reason": "",
                "labels": list(abnormal_counts.keys()),
                "values": list(abnormal_counts.values()),
            },
        }

    def run(
        self,
        records: list[dict[str, Any]],
        selected_pipeline: str,
        patients: list[dict[str, Any]],
        selected_patient: str | None,
        working_mode: str = "quick",
    ) -> dict[str, Any]:
        execution_trace = ["evidence hazirlaniyor"]
        warnings: list[str] = []
        selected_patient_info = next((item for item in patients if item["patient_key"] == selected_patient), patients[0] if patients else None)
        patient_bundle = build_patient_bundle(records, selected_patient_info)
        patient_summary = build_patient_summary(selected_patient_info, records)

        baseline_result: AnalysisResult | None = None
        specialist_result: AnalysisResult | None = None
        judge_result: AnalysisResult | None = None

        pipelines = {
            "baseline": self._empty_pipeline_entry("baseline", "not_requested", "Pipeline henuz calistirilmadi."),
            "specialist": self._empty_pipeline_entry("specialist", "waiting", "Specialist pipeline hazirlaniyor."),
            "judge": self._empty_pipeline_entry("judge", "not_requested", "Pipeline henuz calistirilmadi."),
        }

        if working_mode == "quick":
            execution_trace.extend(["numeric yorum uretiliyor", "text yorum uretiliyor", "fusion hazirlaniyor"])
            pipelines["baseline"] = self._empty_pipeline_entry("baseline", "skipped", "Baseline bu modda calistirilmadi.")
            pipelines["judge"] = self._empty_pipeline_entry("judge", "skipped", "Judge bu modda calistirilmadi.")
            try:
                specialist_result = self.specialist_pipeline(patient_bundle, working_mode=working_mode)
                specialist_score = self._evaluate_result("specialist", specialist_result, records)
                pipelines["specialist"] = self._completed_pipeline_entry(specialist_result, specialist_score)
            except Exception as exc:
                warnings.append(f"Specialist pipeline hatasi: {exc}")
                pipelines["specialist"] = self._error_pipeline_entry("specialist", exc)
        else:
            execution_trace.extend(["baseline hazirlaniyor", "specialist ajanlari calisiyor", "judge ve comparison hazirlaniyor"])
            try:
                baseline_result = self.baseline_pipeline(patient_bundle)
                baseline_score = self._evaluate_result("baseline", baseline_result, records)
                pipelines["baseline"] = self._completed_pipeline_entry(baseline_result, baseline_score)
            except Exception as exc:
                warnings.append(f"Baseline pipeline hatasi: {exc}")
                pipelines["baseline"] = self._error_pipeline_entry("baseline", exc)

            try:
                specialist_result = self.specialist_pipeline(patient_bundle, working_mode=working_mode)
                specialist_score = self._evaluate_result("specialist", specialist_result, records)
                pipelines["specialist"] = self._completed_pipeline_entry(specialist_result, specialist_score)
            except Exception as exc:
                warnings.append(f"Specialist pipeline hatasi: {exc}")
                pipelines["specialist"] = self._error_pipeline_entry("specialist", exc)

            try:
                if baseline_result is None and specialist_result is None:
                    pipelines["judge"] = self._empty_pipeline_entry("judge", "skipped", "Judge icin uygun baseline veya specialist sonucu bulunamadi.")
                else:
                    judge_result = self.judge_pipeline(baseline_result, specialist_result, patient_bundle)
                    judge_score = self._evaluate_result("judge", judge_result, records)
                    pipelines["judge"] = self._completed_pipeline_entry(judge_result, judge_score)
            except Exception as exc:
                warnings.append(f"Judge pipeline hatasi: {exc}")
                pipelines["judge"] = self._error_pipeline_entry("judge", exc)

        results: dict[str, Any] = {}
        comparisons: list[dict[str, Any]] = []
        for name in PIPELINE_ORDER:
            pipeline_payload = pipelines[name]
            if pipeline_payload.get("output"):
                results[name] = pipeline_payload["output"]
            if working_mode == "compare" and pipeline_payload.get("scores"):
                comparisons.append(pipeline_payload["scores"])

        agent_outputs: dict[str, Any] = {}
        if specialist_result:
            agent_outputs.update(specialist_result.details.get("agent_outputs", {}))
        if judge_result:
            agent_outputs.update(judge_result.details.get("agent_outputs", {}))

        final_interpretation = compose_final_interpretation(
            patient_summary=patient_summary,
            text_result=agent_outputs.get("text_agent"),
            numeric_result=agent_outputs.get("numeric_agent"),
            vision_result=agent_outputs.get("vision_agent"),
            fusion_result=agent_outputs.get("fusion_agent"),
            judge_result=agent_outputs.get("judge_agent"),
        )

        charts = self._build_charts(pipelines, patient_bundle, working_mode)
        comparison_payload = {
            "status": "completed" if comparisons else "skipped",
            "reason": "" if comparisons else ("Quick mode secildigi icin compare tablosu uretilmedi." if working_mode == "quick" else "Pipeline skorlari olusmadi."),
            "rows": comparisons,
        }

        message = (
            "Quick mode tamamlandi; yalnizca specialist pipeline calistirildi."
            if working_mode == "quick"
            else "Compare mode tamamlandi; baseline, specialist ve judge pipeline'lari degerlendirildi."
        )

        payload = {
            "success": True,
            "mode": working_mode,
            "message": message,
            "warnings": warnings,
            "selected_patient": selected_patient,
            "pipelines": pipelines,
            "comparison": comparison_payload,
            "charts": charts,
            "records": records,
            "results": results,
            "comparisons": comparisons,
            "model_selection": self.settings.get("resolved_models", {}),
            "patients": patients,
            "working_mode": working_mode,
            "cache_hit": False,
            "execution_trace": execution_trace,
            "patient_summary": patient_summary,
            "patient_bundle": patient_bundle,
            "evidence": patient_bundle["extracted_evidence"],
            "agent_outputs": agent_outputs,
            "final_interpretation": final_interpretation,
        }

        self.evaluator.persist(
            records=records,
            results=results,
            comparisons=comparisons,
            patients=patients,
            selected_patient=selected_patient,
            patient_summary=patient_summary,
            patient_bundle=patient_bundle,
            evidence=patient_bundle["extracted_evidence"],
            agent_outputs=agent_outputs,
            final_interpretation=final_interpretation,
            working_mode=working_mode,
            cache_hit=False,
            execution_trace=execution_trace,
        )
        return payload
