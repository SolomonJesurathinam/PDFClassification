#!/usr/bin/env python3
"""
CLI for on-device PDF & Document Classification.

Examples:
    python predict.py --text "Invoice #4021 Amount Due $450.00 Net 30"
    python predict.py sample.pdf --top-k 3 --json
    python predict.py --dir ./documents --out classifications.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from src.classifier import DocumentClassifier


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Classify PDF/text documents using the trained TFLite/Keras model")
    parser.add_argument("file", nargs="?", help="Path to a single .pdf, .txt, or .md file")
    parser.add_argument("--text", help="Raw text string to classify")
    parser.add_argument("--dir", help="Classify all .pdf/.txt/.md files inside a directory")
    parser.add_argument("--out", help="Optional CSV output path for --dir batch mode")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top classes to return")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    args = parser.parse_args(argv)

    clf = DocumentClassifier()

    if args.text:
        pred = clf.predict_text(args.text, top_k=args.top_k)
        result = {
            "label": pred.label,
            "confidence": round(pred.confidence, 4),
            "top_k": [{"label": lbl, "confidence": round(c, 4)} for lbl, c in pred.top_k],
        }
        print(json.dumps(result, indent=2) if args.json else f"{pred.label} ({pred.confidence:.1%})")
        return 0

    if args.file:
        fp = Path(args.file)
        if not fp.exists():
            print(f"Error: file not found: {fp}", file=sys.stderr)
            return 1
        pred = clf.predict_file(fp, top_k=args.top_k)
        result = {
            "file": str(fp),
            "label": pred.label,
            "confidence": round(pred.confidence, 4),
            "top_k": [{"label": lbl, "confidence": round(c, 4)} for lbl, c in pred.top_k],
        }
        print(json.dumps(result, indent=2) if args.json else f"{fp.name}: {pred.label} ({pred.confidence:.1%})")
        return 0

    if args.dir:
        folder = Path(args.dir)
        if not folder.is_dir():
            print(f"Error: directory not found: {folder}", file=sys.stderr)
            return 1
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"})
        rows = []
        for f in files:
            pred = clf.predict_file(f, top_k=args.top_k)
            rows.append({"file": f.name, "label": pred.label, "confidence": f"{pred.confidence:.4f}"})
            print(f"{f.name:<40} -> {pred.label} ({pred.confidence:.1%})")

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["file", "label", "confidence"])
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved batch CSV report to: {out_path}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
