from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.data_prep import build_samples_for_patient_bundle
from src.evidence import build_patient_bundle
from src.evaluator import Evaluator
from src.llm_client import LLMClient, ModelResolver
from src.model_registry import ModelRegistry
from src.utils import DISCLAIMER, short_text


BANNED_OUTPUT_TERMS = {"subject_id", "hadm_id", "stay_id", "icd", "icd_code", "admission_id", "lab_summary", "context_text"}
ENGLISH_LEAK_MARKERS = {
    "above",
    "below",
    "within",
    "summary",
    "context",
    "measurement",
    "findings",
    "abnormal",
    "lab_summary",
    "context_text",
    "repeated abnormality",
    "combined inflammatory labs",
    "may support",
    "may deserve review",
}
LOW_VALUE_MEASURES = {"weight", "weight (lbs)", "height", "bmi", "bmi (kg/m2)", "body mass index"}
TEST_NAME_TRANSLATIONS = {
    "hemoglobin": "Hemoglobin",
    "hematocrit": "Hematokrit",
    "mcv": "MCV",
    "mch": "MCH",
    "mchc": "MCHC",
    "wbc": "Beyaz kure",
    "white blood cells": "Beyaz kure",
    "creatinine": "Kreatinin",
    "creat": "Kreatinin",
    "bun": "Ure",
    "urea nitrogen": "Ure",
    "urea": "Ure",
    "sodium": "Sodyum",
    "potassium": "Potasyum",
    "glucose": "Glukoz",
    "platelet": "Trombosit",
    "platelets": "Trombosit",
    "plt": "Trombosit",
    "pt": "PT",
    "ptt": "PTT",
    "inr": "INR",
    "ast": "AST",
    "alt": "ALT",
    "bilirubin": "Bilirubin",
}
SAFE_NOTE_TR = "Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez."


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split()).strip()


def _tr_test_name(name: str) -> str:
    raw = _normalize_text(name)
    lowered = raw.lower()
    return TEST_NAME_TRANSLATIONS.get(lowered, raw.title() if raw else "Olcum")


def _sanitize_user_facing_text(text: str, limit: int = 480) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""
    lowered = normalized.lower()
    if any(marker in lowered for marker in BANNED_OUTPUT_TERMS):
        return ""
    if lowered.count("icds") >= 2:
        return ""
    words = lowered.split()
    if len(words) >= 8:
        dominant = max(words.count(word) for word in set(words))
        if dominant / len(words) > 0.35:
            return ""
    if sum(char.isdigit() for char in normalized) / max(len(normalized), 1) > 0.18:
        return ""
    return short_text(normalized, limit)


def _contains_english_leak(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_english_leak(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_english_leak(v) for v in value)
    text = _normalize_text(value)
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in ENGLISH_LEAK_MARKERS)


def _high_value_numeric_items(patient_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    numeric = patient_bundle.get("extracted_evidence", {}).get("numeric", {})
    items = numeric.get("compact_items", []) or numeric.get("high_reliability_items", [])
    filtered: list[dict[str, Any]] = []
    for item in items:
        test_name = str(item.get("test_name", "")).strip().lower()
        clinical_group = str(item.get("clinical_group", "")).strip().lower()
        source_table = str(item.get("source_table", "")).strip().lower()
        if clinical_group == "bmi / nutrition" or test_name in LOW_VALUE_MEASURES:
            continue
        if source_table == "omr" and not item.get("abnormal_flag"):
            continue
        filtered.append(item)
    return filtered


def _low_value_measurement_items(patient_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    numeric = patient_bundle.get("extracted_evidence", {}).get("numeric", {})
    items = numeric.get("compact_items", []) or numeric.get("high_reliability_items", [])
    selected: list[dict[str, Any]] = []
    for item in items:
        test_name = str(item.get("test_name", "")).strip().lower()
        clinical_group = str(item.get("clinical_group", "")).strip().lower()
        if clinical_group == "bmi / nutrition" or test_name in LOW_VALUE_MEASURES:
            selected.append(item)
    return selected


def _text_context_features(patient_bundle: dict[str, Any]) -> list[str]:
    text_items = patient_bundle.get("extracted_evidence", {}).get("text", {}).get("compact_items", [])
    features: list[str] = []
    for item in text_items[:4]:
        excerpt = _sanitize_user_facing_text(item.get("excerpt", ""), limit=180)
        if excerpt:
            lowered = excerpt.lower()
            if not any(token in lowered for token in BANNED_OUTPUT_TERMS):
                features.append(excerpt)
    return features


def _match_item(items: list[dict[str, Any]], keywords: tuple[str, ...]) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for item in items:
        haystack = " ".join(
            [
                str(item.get("test_name", "")),
                str(item.get("clinical_group", "")),
                str(item.get("evidence_note", "")),
                str(item.get("abnormal_flag", "")),
            ]
        ).lower()
        if any(keyword in haystack for keyword in keywords):
            matched.append(item)
    return matched


def _evidence_label(item: dict[str, Any]) -> str:
    name = _tr_test_name(str(item.get("test_name", "")))
    value = str(item.get("value", "-")).strip()
    unit = str(item.get("unit") or "").strip()
    pieces = [name]
    if value and value != "-":
        pieces.append(value)
    if unit:
        pieces.append(unit)
    return " ".join(pieces).strip()


def _severity_rank(severity: str) -> int:
    return {"high": 3, "strong": 3, "moderate": 2, "medium": 2, "low": 1, "weak": 1}.get(str(severity).lower(), 0)


def _signal_severity(count: int) -> str:
    if count >= 3:
        return "high"
    if count == 2:
        return "moderate"
    return "low"


def _abnormal_direction(item: dict[str, Any]) -> str:
    flag = str(item.get("abnormal_flag", "")).lower()
    if "below" in flag or flag == "low":
        return "low"
    if "above" in flag or flag == "high":
        return "high"
    return "other"


def _format_value_clause(item: dict[str, Any]) -> str:
    value = str(item.get("value", "-")).strip()
    unit = str(item.get("unit") or "").strip()
    if value and value != "-" and unit:
        return f"({value} {unit})"
    if value and value != "-":
        return f"({value})"
    return ""


def _make_signal(signal_name: str, items: list[dict[str, Any]], summary_sentence: str, severity: str | None = None) -> dict[str, Any] | None:
    if not items:
        return None
    return {
        "signal_name": signal_name,
        "severity": severity or _signal_severity(len(items)),
        "evidence_items": [_evidence_label(item) for item in items[:4]],
        "summary_tr": summary_sentence,
    }


def _build_hematology_signals(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    hemoglobin_items = _match_item(items, ("hemoglobin", "hgb"))
    hematocrit_items = _match_item(items, ("hematocrit", "hct"))
    mcv_items = _match_item(items, ("mcv",))
    mch_items = _match_item(items, ("mch", "mchc"))
    platelet_items = _match_item(items, ("platelet count", "platelet", "platelets", "plt"))

    anemia_evidence = [item for item in hemoglobin_items + hematocrit_items + mcv_items + mch_items if _abnormal_direction(item) != "other"]
    if anemia_evidence:
        severity = "low"
        summaries: list[str] = []
        if any(_abnormal_direction(item) == "low" for item in hemoglobin_items):
            item = next(item for item in hemoglobin_items if _abnormal_direction(item) == "low")
            summaries.append(f"Hemoglobin dusuklugu {_format_value_clause(item)}, anemi acisindan dikkat cekebilir.".replace('  ', ' ').strip())
        if any(_abnormal_direction(item) == "low" for item in hematocrit_items):
            item = next(item for item in hematocrit_items if _abnormal_direction(item) == "low")
            summaries.append(f"Hematokrit dusuklugu {_format_value_clause(item)}, hematolojik degerlendirme gerektirebilir.".replace('  ', ' ').strip())
        if any(_abnormal_direction(item) == "low" for item in mcv_items):
            summaries.append("MCV dusuklugu mikrositik anemi yonunden degerlendirilmesi gereken bir bulgu olabilir.")
        elif any(_abnormal_direction(item) == "high" for item in mcv_items):
            summaries.append("MCV yuksekligi makrositik anemi ile iliskili olabilecek bir bulgu olabilir.")
        if len([item for item in hemoglobin_items if _abnormal_direction(item) == 'low']) and len([item for item in hematocrit_items if _abnormal_direction(item) == 'low']):
            severity = "moderate"
        if severity == "moderate" and (mcv_items or mch_items):
            severity = "high"
        summary = " ".join(summaries) if summaries else "Hemoglobin veya hematokrit sapmalari anemi acisindan dikkat cekebilir."
        signals.append(_make_signal("anemia_signal", anemia_evidence, summary, severity=severity))

    if platelet_items:
        high_platelet = [item for item in platelet_items if _abnormal_direction(item) == 'high']
        low_platelet = [item for item in platelet_items if _abnormal_direction(item) == 'low']
        if high_platelet:
            item = high_platelet[0]
            summary = f"Trombosit yuksekligi {_format_value_clause(item)}, hematolojik veya inflamatuvar baglamda degerlendirilmelidir.".replace('  ', ' ').strip()
            signals.append(_make_signal("bleeding_or_platelet_signal", high_platelet, summary, severity="moderate" if len(high_platelet) > 1 else "low"))
        elif low_platelet:
            item = low_platelet[0]
            summary = f"Trombosit dusuklugu {_format_value_clause(item)}, kanama egilimi acisindan dikkat gerektirebilir.".replace('  ', ' ').strip()
            signals.append(_make_signal("bleeding_or_platelet_signal", low_platelet, summary, severity="moderate" if len(low_platelet) > 1 else "low"))
    return signals


def _build_clinical_signals(patient_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    items = _high_value_numeric_items(patient_bundle)
    text_features = " ".join(_text_context_features(patient_bundle)).lower()
    source_signals = patient_bundle.get("extracted_evidence", {}).get("numeric", {}).get("signals", {}).get("items", [])
    source_signal_names = " ".join(str(signal.get("signal_name", "")) for signal in source_signals).lower()
    signals: list[dict[str, Any]] = []

    signals.extend(_build_hematology_signals(items))

    infection_items = _match_item(items, ("wbc", "white blood", "crp", "temperature", "fever"))
    if any(keyword in text_features for keyword in ("ates", "oksuruk", "enfeks", "mikrobiy", "pnomoni")):
        infection_items = infection_items or [{"test_name": "Klinik baglam", "value": "var"}]
    if "infection" in source_signal_names or "inflammation" in source_signal_names:
        infection_items = infection_items or [{"test_name": "Signal engine", "value": "var"}]
    signals.append(
        _make_signal(
            "infection_inflammation_signal",
            infection_items,
            "Beyaz kure yuksekligi enfeksiyon veya inflamasyonla iliskili olabilir.",
            severity="moderate" if len(infection_items) >= 2 else None,
        )
    )

    renal_items = _match_item(items, ("creatinine", "creat", "bun", "urea", "renal"))
    signals.append(
        _make_signal(
            "renal_signal",
            renal_items,
            "Kreatinin veya ure yuksekligi bobrek fonksiyonlari acisindan dikkat gerektirebilir.",
        )
    )

    electrolyte_items = _match_item(items, ("sodium", "potassium", "chloride", "electrolyte"))
    signals.append(
        _make_signal(
            "electrolyte_signal",
            electrolyte_items,
            "Sodyum veya potasyum duzeyindeki sapmalar elektrolit dengesi acisindan onem tasiyabilir.",
        )
    )

    metabolic_items = _match_item(items, ("glucose", "lactate", "metabolic"))
    signals.append(
        _make_signal(
            "metabolic_signal",
            metabolic_items,
            "Glukoz yuksekligi metabolik kontrol acisindan degerlendirilmesi gereken bir bulgu olabilir.",
        )
    )

    liver_items = _match_item(items, ("ast", "alt", "bilirubin", "alp"))
    signals.append(
        _make_signal(
            "liver_signal",
            liver_items,
            "Karaciger ile iliskili testlerdeki sapmalar ek klinik baglamla birlikte degerlendirilmelidir.",
        )
    )

    coag_items = _match_item(items, ("pt", "ptt", "inr", "coag"))
    signals.append(
        _make_signal(
            "coagulation_signal",
            coag_items,
            "Pihtilasma parametrelerindeki sapmalar dikkat gerektirebilir.",
        )
    )

    ranked = [signal for signal in signals if signal]
    ranked.sort(key=lambda signal: (_severity_rank(signal.get("severity")), len(signal.get("evidence_items", []))), reverse=True)
    return ranked


def _has_meaningful_clinical_evidence(patient_bundle: dict[str, Any], clinical_signals: list[dict[str, Any]]) -> bool:
    if clinical_signals:
        return True
    if _high_value_numeric_items(patient_bundle):
        return True
    if _text_context_features(patient_bundle):
        return True
    if patient_bundle.get("extracted_evidence", {}).get("vision", {}).get("compact_items"):
        return True
    return False


def _build_measurement_only_summary(measurements: list[dict[str, Any]]) -> tuple[str, list[str], str, list[str]]:
    measurement_bits: list[str] = []
    for item in measurements[:3]:
        measurement_bits.append(_evidence_label(item))
    general = "Mevcut veriler cogunlukla temel vucut olcumlerinden olusmaktadir."
    meaning = "Boy, kilo veya BMI gibi temel olcumler tek basina ayrintili klinik yorum icin yeterli degildir."
    limitations = [
        "Ek laboratuvar, rapor veya klinik baglam olmadan anlamli degerlendirme sinirlidir.",
        "Temel fiziksel olcumler hastalik yorumu icin tek basina yeterli kabul edilmedi.",
    ]
    if measurement_bits:
        points = [f"Onemli klinik bulgu saptanmadi; mevcut veri temel olcumlerle sinirli ({'; '.join(measurement_bits)})."]
    else:
        points = ["Onemli klinik bulgu saptanmadi; mevcut veri temel olcumlerle sinirli."]
    return general, points, meaning, limitations


def _fallback_final_summary() -> dict[str, Any]:
    general = "Mevcut veriler degerlendirildi, ancak dil temizleme nedeniyle yorum temkinli tutuldu."
    points = ["Elde bulunan ozet verilerde izlem gerektirebilecek bulgular olabilir."]
    meaning = "Bulgular klinik baglam ve hekim degerlendirmesi ile birlikte ele alinmalidir."
    limitations = ["Otomatik dil temizleme uygulandigi icin yorum kisa tutuldu."]
    final_text = (
        f"Kisa genel ozet:\n{general}\n\n"
        f"Onemli bulgular:\n- {points[0]}\n\n"
        f"Olasi klinik anlam:\n{meaning}\n\n"
        f"Eksik veri / sinirliliklar:\n- {limitations[0]}\n\n"
        f"Guvenli kullanim notu:\n{SAFE_NOTE_TR}"
    )
    return {
        "headline": "Final Turkce Klinik Yorum",
        "general_summary": general,
        "main_points": points,
        "clinical_meaning": meaning,
        "limitations": limitations,
        "safe_note": SAFE_NOTE_TR,
        "final_text": final_text,
        "general_summary_tr": general,
        "key_findings_tr": points,
        "clinical_meaning_tr": meaning,
        "limitations_tr": limitations,
        "safety_note_tr": SAFE_NOTE_TR,
        "clinical_signals": [],
    }


def _build_final_clinical_comment(
    patient_bundle: dict[str, Any],
    fine_tuned_text: str,
    judge_text: str,
    preferred_sample: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preferred_sample = preferred_sample or {}
    del fine_tuned_text, judge_text
    clinical_signals = _build_clinical_signals(patient_bundle)
    text_features = _text_context_features(patient_bundle)
    high_value_items = _high_value_numeric_items(patient_bundle)
    low_value_measurements = _low_value_measurement_items(patient_bundle)

    if not _has_meaningful_clinical_evidence(patient_bundle, clinical_signals):
        if low_value_measurements:
            general_summary, main_points, clinical_meaning, limitations = _build_measurement_only_summary(low_value_measurements)
        else:
            general_summary = "Mevcut veriyle ayrintili klinik degerlendirme yapmak sinirlidir."
            main_points = ["Onemli klinik bulgu olusturacak laboratuvar veya rapor verisi bulunmuyor."]
            clinical_meaning = "Eldeki kayitlar belirgin bir risk veya klinik yonelim cikarmak icin yetersizdir."
            limitations = [
                "Kayitlar cogunlukla temel veya klinik baglami sinirli olculerden olusuyor.",
                "Ek laboratuvar, rapor veya klinik baglam olmadan degerlendirme kisitlidir.",
            ]
    else:
        if clinical_signals:
            top_signals = clinical_signals[:2]
            if top_signals[0].get("signal_name") in {"anemia_signal", "bleeding_or_platelet_signal"}:
                general_summary = "Laboratuvar verilerinde hematolojik acidan dikkat gerektirebilecek bulgular bulunmaktadir."
            elif top_signals[0].get("signal_name") == "renal_signal":
                general_summary = "Laboratuvar verilerinde bobrek fonksiyonlari acisindan dikkat gerektirebilecek bulgular bulunmaktadir."
            elif top_signals[0].get("signal_name") == "infection_inflammation_signal":
                general_summary = "Laboratuvar verilerinde enfeksiyon veya inflamasyon acisindan dikkat gerektirebilecek bulgular bulunmaktadir."
            else:
                general_summary = " ".join(signal["summary_tr"] for signal in top_signals)
        else:
            general_summary = "Mevcut verilerde klinik olarak dikkate alinmasi gereken bulgular olabilir."

        main_points = [signal["summary_tr"] for signal in clinical_signals[:5]]
        if not main_points and high_value_items:
            main_points = ["Anormal laboratuvar bulgulari klinik baglamla birlikte degerlendirilmelidir."]
        if not main_points:
            main_points = ["Belirgin klinik bulgu sinirli."]

        if clinical_signals:
            signal_names = {signal.get("signal_name") for signal in clinical_signals[:3]}
            if "anemia_signal" in signal_names or "bleeding_or_platelet_signal" in signal_names:
                clinical_meaning = "Hematolojik bulgular birlikte degerlendirildiginde anemi, trombosit yaniti veya inflamatuvar baglam acisindan ek inceleme gerektirebilir."
            elif "renal_signal" in signal_names:
                clinical_meaning = "Bobrek fonksiyonlariyla iliskili bulgular klinik izlem ve gerekirse ek laboratuvar degerlendirmesi gerektirebilir."
            elif "electrolyte_signal" in signal_names:
                clinical_meaning = "Elektrolit duzeylerindeki sapmalar sivi dengesi ve genel klinik durum acisindan onem tasiyabilir."
            elif "infection_inflammation_signal" in signal_names:
                clinical_meaning = "Bu bulgular enfeksiyon veya inflamasyon baglaminda klinik izlem ve ek degerlendirme gerektirebilir."
            else:
                clinical_meaning = "Bu bulgular birlikte degerlendirildiginde ilgili sistemler acisindan klinik izlem veya ek degerlendirme gerektirebilir."
        elif text_features:
            clinical_meaning = "Metinsel baglam ile birlikte ele alindiginda bulgular klinik degerlendirmeyi destekleyebilir."
        else:
            clinical_meaning = "Bulgularin klinik baglam ve hekim degerlendirmesi ile birlikte ele alinmasi uygun olur."

        limitations = []
        if not high_value_items:
            limitations.append("Yuksek klinik oncelikli laboratuvar bulgusu sinirli.")
        if not text_features:
            limitations.append("Metinsel klinik baglam sinirli.")
        if low_value_measurements and not clinical_signals:
            limitations.append("Mevcut verinin bir kismi temel vucut olcumlerinden olusuyor.")
        if preferred_sample.get("image_path") and not patient_bundle.get("extracted_evidence", {}).get("vision", {}).get("compact_items"):
            limitations.append("Gorsel baglam dogrulanamadi.")
        if not limitations:
            limitations.append("Yorum mevcut ozet verilerle sinirlidir.")

    final_text = (
        f"Kisa genel ozet:\n{general_summary}\n\n"
        f"Onemli bulgular:\n" + "\n".join(f"- {point}" for point in main_points) + "\n\n"
        f"Olasi klinik anlam:\n{clinical_meaning}\n\n"
        f"Eksik veri / sinirliliklar:\n" + "\n".join(f"- {item}" for item in limitations) + "\n\n"
        f"Guvenli kullanim notu:\n{SAFE_NOTE_TR}"
    )

    summary = {
        "headline": "Final Turkce Klinik Yorum",
        "general_summary": general_summary,
        "main_points": main_points,
        "clinical_meaning": clinical_meaning,
        "limitations": limitations,
        "safe_note": SAFE_NOTE_TR,
        "final_text": final_text,
        "general_summary_tr": general_summary,
        "key_findings_tr": main_points,
        "clinical_meaning_tr": clinical_meaning,
        "limitations_tr": limitations,
        "safety_note_tr": SAFE_NOTE_TR,
        "clinical_signals": clinical_signals,
    }
    if _contains_english_leak(summary):
        return _fallback_final_summary()
    return summary


class DataPrepAgent:
    def build_prompt_package(self, patient_bundle: dict[str, Any]) -> dict[str, Any]:
        numeric = patient_bundle["extracted_evidence"]["numeric"]
        text = patient_bundle["extracted_evidence"]["text"]
        vision = patient_bundle["extracted_evidence"]["vision"]
        samples = build_samples_for_patient_bundle(patient_bundle)

        preferred_sample = next((sample for sample in samples if sample.get("lab_summary")), None)
        if preferred_sample is None:
            preferred_sample = next((sample for sample in samples if sample.get("context_text") or sample.get("text_context")), None)
        if preferred_sample is None:
            preferred_sample = next((sample for sample in samples if sample.get("image_path")), None)

        lab_summary = preferred_sample.get("lab_summary", "") if preferred_sample else ""
        context_text = ""
        if preferred_sample:
            context_text = preferred_sample.get("context_text", "") or preferred_sample.get("text_context", "")

        structured_input = {
            "lab_summary": lab_summary,
            "clinical_signals": numeric.get("signals", {}).get("items", []),
            "context_text": context_text,
            "vision_summary": vision.get("summary"),
        }

        prompt_parts = [
            "Secili hastaya ait kucuk veri odakli tibbi girdileri Turkce ve guvenli bir dille yorumla.",
            "Kesin tani koyma.",
            "Bilgilendirme amacli, kisa ve anlasilir yaz.",
            f"Hasta: {patient_bundle.get('patient_label')}",
        ]
        if lab_summary:
            prompt_parts.append(f"Lab Ozeti:\n{lab_summary}")
        if context_text:
            prompt_parts.append(f"Klinik Baglam:\n{context_text}")
        if vision.get("summary") and vision.get("summary") != "vision modality unavailable":
            prompt_parts.append(f"Gorsel Durum: {vision.get('summary')}")

        prompt = (
            "\n\n".join(prompt_parts)
            + "\n\nYanitini Turkce ver. Bilgilendirme amacli guvenli medikal dil kullan. Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez."
        )

        visual_sample = next(
            (
                sample
                for sample in samples
                if sample.get("image_path") and sample.get("sample_type") in {"image_to_report", "multimodal_sample", "vision_pair"}
            ),
            None,
        )

        return {
            "prompt": prompt,
            "structured_input": structured_input,
            "evidence_counts": {
                "numeric": len(numeric.get("high_reliability_items", [])),
                "text": len(text.get("compact_items", [])),
                "vision": len(vision.get("compact_items", [])),
            },
            "signal_count": len(numeric.get("signals", {}).get("items", [])),
            "visual_sample": visual_sample,
            "preferred_sample": preferred_sample,
        }


class BaseMedicalModel:
    def generate_text(self, provider: str, model_name: str, prompt: str) -> dict[str, Any]:
        client = LLMClient(provider=provider, model_name=model_name)
        started = time.perf_counter()
        text = client.analyze(prompt)
        return {
            "status": "completed",
            "provider": client.provider,
            "model": client.model_name,
            "latency_seconds": round(time.perf_counter() - started, 2),
            "output_text": short_text(text, 1400),
            "warning": "",
        }

    def generate_local_transformer(self, base_model_ref: str, prompt: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            from transformers.models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForSeq2SeqLM
            from transformers.models.auto.tokenization_auto import AutoTokenizer
            import torch

            tokenizer = AutoTokenizer.from_pretrained(base_model_ref)
            if any(token in base_model_ref.lower() for token in ["t5", "flan"]):
                model = AutoModelForSeq2SeqLM.from_pretrained(base_model_ref)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    output_ids = model.generate(**inputs, max_new_tokens=160)
            else:
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(base_model_ref)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    output_ids = model.generate(**inputs, max_new_tokens=160)
            text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return {
                "status": "completed",
                "provider": "huggingface",
                "model": base_model_ref,
                "latency_seconds": round(time.perf_counter() - started, 2),
                "output_text": f"{short_text(text, 1400)}\n\n{DISCLAIMER}",
                "warning": "",
            }
        except Exception as exc:
            return {
                "status": "error",
                "provider": "huggingface",
                "model": base_model_ref,
                "latency_seconds": round(time.perf_counter() - started, 2),
                "output_text": "Base transformer model yorumu uretilemedi.",
                "warning": f"Base transformer model yerel olarak yuklenemedi: {exc}",
            }

    def generate_visual(self, base_model_ref: str, visual_sample: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            processor, model = _load_vlm_bundle(base_model_ref)
            prompt = visual_sample.get("input_text", "Bu medikal goruntuyu yorumla.")
            if visual_sample.get("text_context"):
                prompt = f"{prompt}\nBaglam: {visual_sample['text_context']}"
            text = _run_vlm_generation(processor, model, visual_sample["image_path"], prompt)
            return {
                "status": "completed",
                "provider": "huggingface",
                "model": base_model_ref,
                "latency_seconds": round(time.perf_counter() - started, 2),
                "output_text": f"{short_text(text, 1400)}\n\n{DISCLAIMER}",
                "warning": "",
            }
        except Exception as exc:
            return {
                "status": "error",
                "provider": "huggingface",
                "model": base_model_ref,
                "latency_seconds": round(time.perf_counter() - started, 2),
                "output_text": "Gorsel base model yorumu uretilemedi.",
                "warning": f"Vision base model yuklenemedi veya calismadi: {exc}",
            }


class FineTunedMedicalModel:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.registry = ModelRegistry(base_dir)

    def generate(self, prompt: str, visual_sample: dict[str, Any] | None = None) -> dict[str, Any]:
        model_meta = self.registry.get_active_model()
        if not model_meta:
            return {
                "status": "not_ready",
                "provider": None,
                "model": None,
                "latency_seconds": 0.0,
                "output_text": "Henuz aktif bir fine-tuned model bulunmuyor.",
                "warning": "Once veri hazirlama ve egitim adimini tamamla.",
            }

        started = time.perf_counter()
        trainer_type = model_meta.get("trainer_type", "text_instruction")
        backend = model_meta.get("training_backend")

        if trainer_type == "vision_language":
            if not visual_sample or not visual_sample.get("image_path"):
                return {
                    "status": "skipped",
                    "provider": "fine_tuned",
                    "model": model_meta.get("label"),
                    "latency_seconds": 0.0,
                    "output_text": "Bu aktif fine-tuned model gorsel bekliyor ancak secili girdi icin kullanilabilir gorsel ornek bulunamadi.",
                    "warning": "Vision-language inference atlandi.",
                }
            try:
                processor, model = _load_vlm_bundle(model_meta.get("artifact_dir"))
                prompt_text = visual_sample.get("input_text", "Bu medikal goruntuyu yorumla.")
                if visual_sample.get("text_context"):
                    prompt_text = f"{prompt_text}\nBaglam: {visual_sample['text_context']}"
                text = _run_vlm_generation(processor, model, visual_sample["image_path"], prompt_text)
                warning = model_meta.get("warning", "")
            except Exception as exc:
                text = f"Fine-tuned vision model yuklenemedi: {exc}"
                warning = "Checkpoint bulundu ancak gorsel inference basarisiz oldu."
        elif backend in {"hf_seq2seq", "hf_causal_lm", "transformers_text"}:
            try:
                from transformers.models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForSeq2SeqLM
                from transformers.models.auto.tokenization_auto import AutoTokenizer
                import torch

                artifact_dir = model_meta.get("artifact_dir")
                base_model_ref = str(model_meta.get("base_model_ref", ""))
                tokenizer = AutoTokenizer.from_pretrained(artifact_dir)
                if any(token in base_model_ref.lower() for token in ["t5", "flan"]):
                    model = AutoModelForSeq2SeqLM.from_pretrained(artifact_dir)
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        output_ids = model.generate(**inputs, max_new_tokens=180)
                else:
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    model = AutoModelForCausalLM.from_pretrained(artifact_dir)
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        output_ids = model.generate(**inputs, max_new_tokens=180)
                text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                warning = model_meta.get("warning", "")
            except Exception as exc:
                text = f"Fine-tuned model yuklenemedi: {exc}"
                warning = "Checkpoint bulundu ancak inference basarisiz oldu."
        else:
            artifact_dir = Path(model_meta.get("artifact_dir", ""))
            package_file = artifact_dir / "training_package.json"
            package_note = ""
            if package_file.exists():
                package_note = short_text(package_file.read_text(encoding="utf-8"), 300)
            text = (
                "Fallback egitim paketi mevcut. Tam adapter yuklenemese de egitim kaydi ve veri kapsami olusturuldu. "
                f"Model girdisi: {short_text(prompt, 320)}"
            )
            warning = model_meta.get("warning", "") or package_note

        return {
            "status": "completed",
            "provider": "fine_tuned",
            "model": model_meta.get("label"),
            "latency_seconds": round(time.perf_counter() - started, 2),
            "output_text": f"{short_text(text, 1200)}\n\n{DISCLAIMER}",
            "warning": warning,
            "model_meta": model_meta,
        }


class ReviewerModel:
    def __init__(self, provider: str, model_name: str) -> None:
        self.client = LLMClient(provider=provider, model_name=model_name)

    def review(self, base_text: str, tuned_text: str, prompt_package: dict[str, Any], target_text: str = "") -> dict[str, Any]:
        prompt = (
            "Asagidaki iki medikal yorumu Turkce degerlendir. "
            "Hangisi daha acik, daha guvenli, daha az generic ve klinik olarak daha yararli gorunuyor? Kisa karar ver.\n"
            f"Yapilandirilmis ozet: {json.dumps(prompt_package.get('structured_input', {}), ensure_ascii=False)}\n"
            f"Hedef metin: {target_text or 'Mevcut degil'}\n"
            f"Base model yorumu: {base_text}\n"
            f"Fine-tuned model yorumu: {tuned_text}\n"
            "Yanitini Turkce ver. Bilgilendirme amacli guvenli medikal dil kullan."
        )
        started = time.perf_counter()
        text = self.client.analyze(prompt)
        return {
            "status": "completed",
            "provider": self.client.provider,
            "model": self.client.model_name,
            "latency_seconds": round(time.perf_counter() - started, 2),
            "output_text": short_text(text, 1200),
        }


class InferenceService:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.evaluator = Evaluator(base_dir)
        self.registry = ModelRegistry(base_dir)
        self.prep_agent = DataPrepAgent()
        self.fine_tuned = FineTunedMedicalModel(base_dir)
        self.base_model = BaseMedicalModel()

    def compare(
        self,
        records: list[dict[str, Any]],
        patients: list[dict[str, Any]],
        selected_patient: str | None,
        provider_mode: str,
    ) -> dict[str, Any]:
        patient = next((item for item in patients if item["patient_key"] == selected_patient), patients[0] if patients else None)
        patient_bundle = build_patient_bundle(records, patient)
        prompt_package = self.prep_agent.build_prompt_package(patient_bundle)
        visual_sample = prompt_package.get("visual_sample")
        preferred_sample = prompt_package.get("preferred_sample") or {}
        target_text = preferred_sample.get("target_text", "")

        active_model = self.registry.get_active_model()
        visual_mode = bool(visual_sample and active_model and active_model.get("supports_vision"))

        resolver = ModelResolver()
        resolved = resolver.resolve(provider_mode, records, working_mode="compare")
        base_route = resolved.get("role_routes", {}).get("baseline", {})
        judge_route = resolved.get("role_routes", {}).get("judge_agent", {})

        if visual_mode and active_model:
            base_output = self.base_model.generate_visual(active_model.get("base_model_ref"), visual_sample)
        elif active_model and active_model.get("training_backend") in {"hf_seq2seq", "hf_causal_lm", "transformers_text"}:
            base_output = self.base_model.generate_local_transformer(active_model.get("base_model_ref"), prompt_package["prompt"])
            if base_output.get("status") != "completed":
                fallback = self.base_model.generate_text(
                    provider=base_route.get("provider", resolved.get("selected_provider", "mock")),
                    model_name=base_route.get("model", resolved.get("selected_model", "demo-model")),
                    prompt=prompt_package["prompt"],
                )
                fallback["warning"] = base_output.get("warning", "")
                base_output = fallback
        else:
            base_output = self.base_model.generate_text(
                provider=base_route.get("provider", resolved.get("selected_provider", "mock")),
                model_name=base_route.get("model", resolved.get("selected_model", "demo-model")),
                prompt=prompt_package["prompt"],
            )

        tuned_output = self.fine_tuned.generate(prompt_package["prompt"], visual_sample=visual_sample)
        reviewer = ReviewerModel(
            provider=judge_route.get("provider", base_route.get("provider", "mock")),
            model_name=judge_route.get("model", base_route.get("model", "demo-model")),
        )
        review_output = reviewer.review(
            base_output.get("output_text", ""),
            tuned_output.get("output_text", ""),
            prompt_package,
            target_text=target_text,
        )

        base_details = self._build_evaluation_details(
            patient_bundle,
            prompt_package,
            base_output,
            executed_agents=["base_foundation_model"],
            summary_note="Base model ayni compact input ustunde yorum uretti." if not visual_mode else "Base VLM ayni gorsel ustunde yorum uretti.",
            section_keys=("text_insights", "numeric_insights"),
        )
        tuned_details = self._build_evaluation_details(
            patient_bundle,
            prompt_package,
            tuned_output,
            executed_agents=["data_prep_agent", "fine_tuned_medical_model"],
            summary_note="Fine-tuned model ayni compact input ustunde yorum uretti." if not visual_mode else "Fine-tuned VLM ayni gorsel ustunde yorum uretti.",
            section_keys=("text_insights", "numeric_insights"),
        )
        judge_details = self._build_evaluation_details(
            patient_bundle,
            prompt_package,
            review_output,
            executed_agents=["reviewer_model"],
            summary_note="Reviewer model base ve fine-tuned ciktilari karsilastirdi.",
            section_keys=("text_insights",),
            comparison_provider=base_output.get("provider"),
        )

        baseline_score = self.evaluator.evaluate(
            "baseline",
            base_output.get("output_text", ""),
            records,
            base_output.get("latency_seconds", 0.0),
            details=base_details,
        ).model_dump()
        tuned_score = self.evaluator.evaluate(
            "specialist",
            tuned_output.get("output_text", ""),
            records,
            tuned_output.get("latency_seconds", 0.0),
            details=tuned_details,
        ).model_dump()
        judge_score = self.evaluator.evaluate(
            "judge",
            review_output.get("output_text", ""),
            records,
            review_output.get("latency_seconds", 0.0),
            details=judge_details,
        ).model_dump()

        final_comment = _build_final_clinical_comment(
            patient_bundle,
            tuned_output.get("output_text", ""),
            review_output.get("output_text", ""),
            preferred_sample=preferred_sample,
        )

        return {
            "prompt_package": prompt_package,
            "patient_bundle": patient_bundle,
            "visual_mode": visual_mode,
            "visual_sample": visual_sample,
            "final_comment": final_comment,
            "baseline": self._pack_output(base_output, baseline_score),
            "fine_tuned": self._pack_output(tuned_output, tuned_score),
            "judge": self._pack_output(review_output, judge_score),
        }

    def compare_sample(self, sample: dict[str, Any], provider_mode: str) -> dict[str, Any]:
        active_model = self.registry.get_active_model()
        visual_available = bool(sample.get("image_path")) and bool(active_model and active_model.get("supports_vision"))
        if visual_available and active_model:
            return self.compare_vision_sample(sample, provider_mode, active_model.get("base_model_ref"))

        prompt_parts = [
            sample.get("input_text", "Bu medikal girdiyi Turkce ve guvenli tibbi dille yorumla."),
            "Yanitini Turkce ver.",
            "Bilgilendirme amacli guvenli medikal dil kullan.",
            "Kesin tani koyma.",
        ]
        if sample.get("lab_summary"):
            prompt_parts.append(f"Lab Ozeti:\n{sample['lab_summary']}")
        if sample.get("context_text") or sample.get("text_context"):
            prompt_parts.append(f"Klinik Baglam:\n{sample.get('context_text') or sample.get('text_context')}")
        if sample.get("image_path") and not visual_available:
            prompt_parts.append("Gorsel dosya mevcut ancak aktif fine-tuned model gorsel branch desteklemiyor; yorum metin ve sayisal baglam ustunden yapilacak.")
        prompt = "\n\n".join(part for part in prompt_parts if part).strip()

        prompt_package = {
            "prompt": prompt,
            "structured_input": {
                "lab_summary": sample.get("lab_summary", ""),
                "context_text": sample.get("context_text", "") or sample.get("text_context", ""),
                "image_path": sample.get("image_path"),
            },
            "evidence_counts": {
                "numeric": 1 if sample.get("lab_summary") else 0,
                "text": 1 if sample.get("context_text") or sample.get("text_context") or sample.get("target_text") else 0,
                "vision": 1 if sample.get("image_path") else 0,
            },
            "signal_count": 0,
            "visual_sample": sample if sample.get("image_path") else None,
            "preferred_sample": sample,
        }

        resolver = ModelResolver()
        resolved = resolver.resolve(provider_mode, [], working_mode="compare")
        base_route = resolved.get("role_routes", {}).get("baseline", {})
        judge_route = resolved.get("role_routes", {}).get("judge_agent", {})

        if active_model and active_model.get("training_backend") in {"hf_seq2seq", "hf_causal_lm", "transformers_text"}:
            base_output = self.base_model.generate_local_transformer(active_model.get("base_model_ref"), prompt)
            if base_output.get("status") != "completed":
                fallback = self.base_model.generate_text(
                    provider=base_route.get("provider", resolved.get("selected_provider", "mock")),
                    model_name=base_route.get("model", resolved.get("selected_model", "demo-model")),
                    prompt=prompt,
                )
                fallback["warning"] = base_output.get("warning", "")
                base_output = fallback
        else:
            base_output = self.base_model.generate_text(
                provider=base_route.get("provider", resolved.get("selected_provider", "mock")),
                model_name=base_route.get("model", resolved.get("selected_model", "demo-model")),
                prompt=prompt,
            )

        tuned_output = self.fine_tuned.generate(prompt, visual_sample=prompt_package.get("visual_sample"))
        reviewer = ReviewerModel(
            provider=judge_route.get("provider", base_route.get("provider", "mock")),
            model_name=judge_route.get("model", base_route.get("model", "demo-model")),
        )
        review_output = reviewer.review(
            base_output.get("output_text", ""),
            tuned_output.get("output_text", ""),
            prompt_package,
            target_text=sample.get("target_text", ""),
        )

        evidence = {
            "numeric": {
                "high_reliability_items": ([{"test_name": "lab_summary", "value": sample.get("lab_summary")}]) if sample.get("lab_summary") else [],
                "compact_items": ([{"test_name": "lab_summary", "value": sample.get("lab_summary")}]) if sample.get("lab_summary") else [],
                "signals": {"items": []},
                "summaries": {},
            },
            "text": {
                "compact_items": [
                    {
                        "excerpt": short_text(sample.get("context_text") or sample.get("text_context") or sample.get("target_text", ""), 200),
                    }
                ]
                if sample.get("context_text") or sample.get("text_context") or sample.get("target_text")
                else [],
                "summaries": {},
            },
            "vision": {
                "compact_items": ([{"file_path": sample.get("image_path"), "visual_summary": "Held-out gorsel ornek"}]) if sample.get("image_path") else [],
                "summary": "visual evidence available" if sample.get("image_path") else "vision modality unavailable",
            },
        }
        patient_bundle = {
            "patient_id": sample.get("sample_id"),
            "patient_label": sample.get("patient_label") or sample.get("sample_id") or "Test Ornegi",
            "source_documents": [
                {
                    "source_name": sample.get("source_dataset", "test_split"),
                    "filename": sample.get("image_path") or sample.get("sample_type", "sample"),
                }
            ],
            "extracted_evidence": evidence,
        }

        base_details = {
            "provider": base_output.get("provider"),
            "model": base_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(base_output.get("output_text", ""), 200)],
                "text_insights": [short_text(base_output.get("output_text", ""), 140)],
                "numeric_insights": [short_text(base_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["base_foundation_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Base model held-out test ornegini yorumladi.",
            },
        }
        tuned_details = {
            "provider": tuned_output.get("provider"),
            "model": tuned_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(tuned_output.get("output_text", ""), 200)],
                "text_insights": [short_text(tuned_output.get("output_text", ""), 140)],
                "numeric_insights": [short_text(tuned_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["fine_tuned_medical_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Fine-tuned model held-out test ornegini yorumladi.",
            },
        }
        judge_details = {
            "provider": review_output.get("provider"),
            "model": review_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(review_output.get("output_text", ""), 200)],
                "text_insights": [short_text(review_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["reviewer_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Reviewer model train disi test orneginde base ve fine-tuned farkini degerlendirdi.",
            },
        }

        baseline_score = self.evaluator.evaluate("baseline", base_output.get("output_text", ""), [], base_output.get("latency_seconds", 0.0), details=base_details).model_dump()
        tuned_score = self.evaluator.evaluate("specialist", tuned_output.get("output_text", ""), [], tuned_output.get("latency_seconds", 0.0), details=tuned_details).model_dump()
        judge_score = self.evaluator.evaluate("judge", review_output.get("output_text", ""), [], review_output.get("latency_seconds", 0.0), details=judge_details).model_dump()

        final_comment = _build_final_clinical_comment(
            patient_bundle,
            tuned_output.get("output_text", ""),
            review_output.get("output_text", ""),
            preferred_sample=sample,
        )

        return {
            "prompt_package": prompt_package,
            "patient_bundle": patient_bundle,
            "visual_mode": visual_available,
            "visual_sample": prompt_package.get("visual_sample"),
            "selected_sample": sample,
            "final_comment": final_comment,
            "baseline": self._pack_output(base_output, baseline_score),
            "fine_tuned": self._pack_output(tuned_output, tuned_score),
            "judge": self._pack_output(review_output, judge_score),
        }

    def compare_vision_sample(self, sample: dict[str, Any], provider_mode: str, base_model_ref: str) -> dict[str, Any]:
        prompt_text = sample.get("input_text", "Bu medikal goruntuyu Turkce yorumla.")
        if sample.get("text_context"):
            prompt_text = f"{prompt_text}\nBaglam: {sample['text_context']}"
        prompt_package = {
            "prompt": prompt_text,
            "structured_input": {
                "vision_summary": {
                    "sample_id": sample.get("sample_id"),
                    "image_path": sample.get("image_path"),
                    "metadata": sample.get("metadata", {}),
                }
            },
            "evidence_counts": {"numeric": 0, "text": 1 if sample.get("target_text") else 0, "vision": 1},
            "signal_count": 0,
            "visual_sample": sample,
            "preferred_sample": sample,
        }

        base_output = self.base_model.generate_visual(base_model_ref, sample)
        tuned_output = self.fine_tuned.generate(prompt_text, visual_sample=sample)

        resolver = ModelResolver()
        resolved = resolver.resolve(provider_mode, [], working_mode="compare")
        judge_route = resolved.get("role_routes", {}).get("judge_agent", {})
        reviewer = ReviewerModel(
            provider=judge_route.get("provider", resolved.get("selected_provider", "mock")),
            model_name=judge_route.get("model", resolved.get("selected_model", "demo-model")),
        )
        review_output = reviewer.review(
            base_output.get("output_text", ""),
            tuned_output.get("output_text", ""),
            prompt_package,
            target_text=sample.get("target_text", ""),
        )

        evidence = {
            "numeric": {"high_reliability_items": [], "compact_items": [], "signals": {"items": []}, "summaries": {}},
            "text": {"compact_items": [{"excerpt": short_text(sample.get("target_text", ""), 180)}], "summaries": {}},
            "vision": {
                "compact_items": [
                    {
                        "file_path": sample.get("image_path"),
                        "visual_summary": "Gorsel ornek smoke test icin secildi.",
                        "extracted_text_if_any": short_text(sample.get("target_text", ""), 180),
                    }
                ],
                "summary": "visual evidence available",
            },
        }

        base_details = {
            "provider": base_output.get("provider"),
            "model": base_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(base_output.get("output_text", ""), 200)],
                "vision_insights": [short_text(base_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["base_vision_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Base vision-language model gorsel ornegi yorumladi.",
            },
        }
        tuned_details = {
            "provider": tuned_output.get("provider"),
            "model": tuned_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(tuned_output.get("output_text", ""), 200)],
                "vision_insights": [short_text(tuned_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["fine_tuned_medical_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Fine-tuned vision-language model gorsel ornegi yorumladi.",
            },
        }
        judge_details = {
            "provider": review_output.get("provider"),
            "model": review_output.get("model"),
            "evidence": evidence,
            "sections": {
                "main_findings": [short_text(review_output.get("output_text", ""), 200)],
                "vision_insights": [short_text(review_output.get("output_text", ""), 140)],
            },
            "pipeline_meta": {
                "executed_agents": ["reviewer_model"],
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": 0,
                "low_value_filtering": True,
                "summary_note": "Reviewer model base ve fine-tuned gorsel yorumlarini degerlendirdi.",
            },
        }

        baseline_score = self.evaluator.evaluate("baseline", base_output.get("output_text", ""), [], base_output.get("latency_seconds", 0.0), details=base_details).model_dump()
        tuned_score = self.evaluator.evaluate("specialist", tuned_output.get("output_text", ""), [], tuned_output.get("latency_seconds", 0.0), details=tuned_details).model_dump()
        judge_score = self.evaluator.evaluate("judge", review_output.get("output_text", ""), [], review_output.get("latency_seconds", 0.0), details=judge_details).model_dump()

        final_comment = _build_final_clinical_comment(
            {
                "extracted_evidence": evidence,
            },
            tuned_output.get("output_text", ""),
            review_output.get("output_text", ""),
            preferred_sample=sample,
        )

        return {
            "prompt_package": prompt_package,
            "visual_sample": sample,
            "final_comment": final_comment,
            "baseline": self._pack_output(base_output, baseline_score),
            "fine_tuned": self._pack_output(tuned_output, tuned_score),
            "judge": self._pack_output(review_output, judge_score),
        }

    def _build_evaluation_details(
        self,
        patient_bundle: dict[str, Any],
        prompt_package: dict[str, Any],
        output: dict[str, Any],
        executed_agents: list[str],
        summary_note: str,
        section_keys: tuple[str, ...],
        comparison_provider: str | None = None,
    ) -> dict[str, Any]:
        sections: dict[str, Any] = {"main_findings": [short_text(output.get("output_text", ""), 200)]}
        for key in section_keys:
            sections[key] = [short_text(output.get("output_text", ""), 140)]
        return {
            "provider": output.get("provider"),
            "model": output.get("model"),
            "comparison_provider": comparison_provider,
            "evidence": patient_bundle["extracted_evidence"],
            "sections": sections,
            "pipeline_meta": {
                "executed_agents": executed_agents,
                "used_evidence_counts": prompt_package["evidence_counts"],
                "signal_count": prompt_package["signal_count"],
                "low_value_filtering": True,
                "summary_note": summary_note,
            },
        }

    def _pack_output(self, output: dict[str, Any], score: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": output.get("status", "completed"),
            "provider": output.get("provider"),
            "model": output.get("model"),
            "latency_seconds": output.get("latency_seconds", 0.0),
            "output_text": short_text(output.get("output_text", ""), 1400),
            "score": score,
            "warning": output.get("warning", ""),
        }


def _load_vlm_bundle(model_ref: str | None) -> tuple[Any, Any]:
    if not model_ref:
        raise ValueError("Model referansi bulunamadi.")
    try:
        from transformers import AutoProcessor
    except Exception as exc:
        raise ValueError("Transformers kurulu degil, vision-language inference calisamaz.") from exc

    processor = AutoProcessor.from_pretrained(model_ref, local_files_only=True)
    loader_errors: list[str] = []
    try:
        from transformers import AutoModelForVision2Seq

        model = AutoModelForVision2Seq.from_pretrained(model_ref, local_files_only=True)
        return processor, model
    except Exception as exc:
        loader_errors.append(f"AutoModelForVision2Seq: {exc}")
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_ref, local_files_only=True)
        return processor, model
    except Exception as exc:
        loader_errors.append(f"AutoModelForImageTextToText: {exc}")
    raise ValueError("Vision-language model yuklenemedi. " + " | ".join(loader_errors))


def _run_vlm_generation(processor: Any, model: Any, image_path: str, prompt_text: str) -> str:
    from PIL import Image
    import torch

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, text=prompt_text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=160)
    if hasattr(processor, "batch_decode"):
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer:
        return tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return str(generated_ids)
