"""
FastAPI REST Microservice for On-Device Document Classification (6 Categories).

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from src.classifier import DocumentClassifier

app = FastAPI(
    title="PDFClassification Document AI API",
    description="Classify PDF and text documents across 6 categories using the trained TF-IDF + TFLite/Keras model.",
    version="2.5.0",
)

_classifier = DocumentClassifier()


class TextRequest(BaseModel):
    text: str
    top_k: int = 3


@app.get("/health")
def health():
    return {"status": "healthy", "version": app.version, "classes": list(_classifier.labels.values())}


@app.get("/labels")
def list_labels():
    return {"labels": _classifier.labels}


@app.post("/classify")
def classify_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text must not be empty.")
    try:
        pred = _classifier.predict_text(req.text, top_k=req.top_k)
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err))
    return {
        "label": pred.label,
        "confidence": round(pred.confidence, 4),
        "top_k": [{"label": lbl, "confidence": round(c, 4)} for lbl, c in pred.top_k],
    }


@app.post("/classify/file")
def classify_uploaded_file(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, le=6),
):
    filename = (file.filename or "").lower()
    if not filename.endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Supported extensions: .pdf, .txt, .md")

    raw_bytes = file.file.read()
    if filename.endswith(".pdf"):
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    else:
        text = raw_bytes.decode("utf-8", errors="ignore")

    if not text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in uploaded document.")

    try:
        pred = _classifier.predict_text(text, top_k=top_k)
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err))

    return {
        "filename": file.filename,
        "label": pred.label,
        "confidence": round(pred.confidence, 4),
        "top_k": [{"label": lbl, "confidence": round(c, 4)} for lbl, c in pred.top_k],
    }
