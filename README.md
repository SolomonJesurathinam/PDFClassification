<div align="center">

# PDFClassification · On-Device Document AI Kit (v2.5)

**End-to-end machine learning pipeline, CLI predictor, and FastAPI microservice classifying PDFs & documents across 6 categories (`Communication`, `Finance`, `Forms`, `Information`, `Professional`, `Technical`) — exported to TensorFlow Lite (`.tflite`) for offline Android apps.**

![CI](https://github.com/SolomonJesurathinam/PDFClassification/actions/workflows/ci.yml/badge.svg)
![TFLite](https://img.shields.io/badge/Edge_ML-TFLite_/_Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/REST_API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Classes](https://img.shields.io/badge/Categories-6_Document_Types-2563EB?style=flat-square)

</div>

---

## Pipeline: Notebooks → Mobile Edge & REST API

```mermaid
flowchart LR
    Raw["PDF / Text Documents"] --> Norm["Deterministic Preprocessor<br/>(preprocessing_rules.json)"]
    Norm --> Vec["TF-IDF Vectorizer (.pkl)"]
    Vec --> Model["Neural Classifier<br/>modeltf.tflite / kerasmodel.keras"]
    Model --> Android["Offline Android App (PDFolio)"]
    Model --> CLI["CLI Batch Classifier (predict.py)"]
    Model --> API["FastAPI Microservice (api.py)"]
```

---

## Standout Features (v2.5)

- **Reusable Inference Engine (`src/classifier.py`):** Loads `preprocessing_rules.json`, `tfidf_vectorizer.pkl`, `label_mapping.json`, and TFLite/Keras automatically + `explain_tokens()` for top contributing TF-IDF keywords
- **Batch CLI Predictor (`predict.py`):** Classify raw text, single `.pdf`/`.txt` files, or entire directories into CSV reports (`--dir ./docs --out results.csv`)
- **FastAPI Microservice (`api.py`):** Instant REST API (`POST /classify`, `POST /classify/file`, `GET /labels`) with Swagger UI at `/docs`
- **Production Edge Artifacts (`finalmodels/`):** Includes `modeltf.tflite` (1.29 MB) ready for offline Android apps

## Quick Start

```bash
pip install -r requirements.txt

# Classify via CLI
python predict.py --text "Invoice #4021 Subtotal 500 USD Net 30" --json
python predict.py sample.pdf --top-k 3
python predict.py --dir ./documents --out classifications.csv

# Or launch the FastAPI REST microservice
uvicorn api:app --host 0.0.0.0 --port 8000

# Run verification tests
pytest tests/test_classifier.py -v
```
