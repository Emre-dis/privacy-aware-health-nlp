# Privacy-Aware Multimodal Health NLP Analyzer

## Overview

This project analyzes structured clinical tables, text records, and optional visual inputs through a privacy-aware health NLP workflow. It supports offline fine-tuning experiments and web-based inference with a final Turkish clinical summary layer.

## Methodology

The system combines data connectors, privacy filtering, evidence extraction, model inference, and evaluator components:

- Source connectors load local health datasets and documents.
- Privacy filters mask direct identifiers before user-facing reporting.
- Evidence builders summarize numeric, text, and optional image-derived signals.
- Inference compares baseline, specialist, and judge-style pipelines.
- Offline training utilities prepare text/numeric datasets for sequence-to-sequence fine-tuning.

## Repository Structure

```text
privacy-aware-health-nlp/
  app.py
  config/
  results/
  src/
  static/
  templates/
  requirements.txt
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional local model serving requires a running Ollama server. External provider use requires filling `.env` from `.env.example`.

## Dataset

Datasets are not included. Place local datasets under `data/sources/datasets/` and keep generated training data under `data/`; both are ignored by Git. The original experiments used MIMIC-style demo tables and a custom local dataset layout, but those files are excluded from this portfolio draft.

## Usage

Run the web app:

```powershell
uvicorn app:app --reload
```

Prepare an offline training dataset from local data:

```powershell
python -m src.run_offline_training --dataset-name full_text_numeric_training --base-model-ref google/flan-t5-small --model-label "FLAN-T5 Small Full Data" --subset-size 0 --epochs 1 --learning-rate 0.0002 --batch-size 1
```

Run the smoke path if local data is available:

```powershell
python -m src.smoke_test
```

## Results

The included `results/comparison_table.csv` summarizes one previous comparison run:

| Pipeline | Coverage | Clarity | Privacy Safety | Consistency | Clinical Usefulness | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.98 | 0.75 | 0.88 | 0.85 | 0.77 | 15.79s |
| specialist | 0.98 | 0.75 | 0.88 | 0.85 | 0.91 | 57.82s |
| judge | 0.98 | 0.79 | 0.91 | 0.85 | 0.87 | 19.54s |

These are copied from the existing result summary and are not newly generated.

![Pipeline comparison](assets/pipeline_comparison.png)

## Limitations

- Full datasets and trained checkpoints are not included.
- End-to-end inference depends on local dataset availability and configured model providers.
- Medical output is informational and must not be treated as a diagnosis.
- Some training commands require substantial dependencies and local compute resources.
