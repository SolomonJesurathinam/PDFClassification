import json
from pathlib import Path
from src.classifier import DocumentClassifier, apply_preprocessing_rules, DEFAULT_MODELS_DIR


def test_finalmodels_artifacts_present():
    assert (DEFAULT_MODELS_DIR / "preprocessing_rules.json").exists()
    assert (DEFAULT_MODELS_DIR / "label_mapping.json").exists()
    assert (DEFAULT_MODELS_DIR / "tfidf_vectorizer.pkl").exists()
    assert (DEFAULT_MODELS_DIR / "modeltf.tflite").exists()


def test_preprocessing_rules_match_training_pipeline():
    rules = json.loads((DEFAULT_MODELS_DIR / "preprocessing_rules.json").read_text(encoding="utf-8"))
    cleaned = apply_preprocessing_rules("Invoice #1042!!   Total: $450.00\nDue NOW", rules)
    assert cleaned == "invoice total due now"


def test_classifier_loads_all_six_document_labels():
    clf = DocumentClassifier()
    assert len(clf.labels) == 6
    assert set(clf.labels.values()) == {
        "Communication",
        "Finance",
        "Forms",
        "Information",
        "Professional",
        "Technical",
    }


def test_fastapi_health_and_labels_endpoints():
    from fastapi.testclient import TestClient
    from api import app

    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "healthy"
    assert len(h.json()["classes"]) == 6

    lbl = client.get("/labels")
    assert lbl.status_code == 200
    assert lbl.json()["labels"]["1"] == "Finance"
