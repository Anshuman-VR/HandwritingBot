"""Build a local crop/transcription/stroke dataset from handwritten PDFs."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pymupdf
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT))

import hand
import pen
from tracing import InkSight, Transcriber


def render_page(page, dpi, path):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), alpha=False)
    Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(path)


def gpu_temperature():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        return int(result.stdout.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_for_gpu(target_celsius):
    while True:
        temperature = gpu_temperature()
        if temperature is None or temperature <= target_celsius:
            return
        print(f"GPU is {temperature}°C; waiting for it to cool to {target_celsius}°C...")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="dataset", help="folder containing handwriting PDFs")
    parser.add_argument("--out", default="dataset/processed", help="local output directory")
    parser.add_argument("--resume-candidates", help="reuse an existing ocr_review.jsonl and skip TrOCR")
    parser.add_argument("--model", default="hand.npz", help="local PenGPT model")
    parser.add_argument("--tracer", default="inksight", help="local InkSight model directory")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-candidates-per-page", type=int, default=16)
    parser.add_argument("--words-per-page", type=int, default=8)
    parser.add_argument("--enough", type=int, default=5)
    parser.add_argument("--min-legibility", type=int, default=6)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cooldown-to-c", type=int, default=72, help="wait for the GPU to cool to this temperature between pages")
    parser.add_argument("--trace-batch-size", type=int, default=4, help="small InkSight batches reduce GPU load")
    parser.add_argument("--preview-text", default="The quick brown fox jumps over the lazy dog")
    args = parser.parse_args()

    source = Path(args.input)
    pdfs = sorted(source.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF files found in {source}")
    for required in (Path(args.model), Path(args.tracer) / "weights.npz", Path(args.tracer) / "spm.model"):
        if not required.exists():
            raise SystemExit(f"Required local model file is missing: {required}")

    resume_manifest = Path(args.resume_candidates) if args.resume_candidates else None
    if resume_manifest and not resume_manifest.is_file():
        raise SystemExit(f"Candidate manifest not found: {resume_manifest}")
    run_dir = (
        resume_manifest.resolve().parent
        if resume_manifest
        else Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    crops_dir, samples_dir, pages_dir = run_dir / "candidates", run_dir / "samples", run_dir / "pages"
    crops_dir.mkdir(parents=True, exist_ok=bool(resume_manifest))
    samples_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    saved_readings = {}
    if resume_manifest:
        with resume_manifest.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                saved_readings[row["id"]] = (
                    row["text_suggestion"], int(row["ocr_legibility_proxy"])
                )

    pages = []
    all_crops = []
    with tempfile.TemporaryDirectory(prefix="handwritingbot_pages_") as temp:
        temp_dir = Path(temp)
        for pdf_path in pdfs:
            doc = pymupdf.open(pdf_path)
            for page_index, page in enumerate(doc, 1):
                rendered = temp_dir / f"{pdf_path.stem}_{page_index:03d}.png"
                render_page(page, args.dpi, rendered)
                photo, _ = hand.load_photo(rendered)
                crops, height = hand.find_words(photo, most=args.max_candidates_per_page)
                page_start = len(all_crops)
                if resume_manifest:
                    expected = [
                        f"{pdf_path.stem}_p{page_index:03d}_c{i + 1:03d}"
                        for i in range(len(crops))
                    ]
                    missing = [sample_id for sample_id in expected if sample_id not in saved_readings]
                    if missing:
                        raise SystemExit(
                            f"Candidate manifest does not match {pdf_path.name} page {page_index}; "
                            f"missing {len(missing)} crop IDs."
                        )
                pages.append({
                    "pdf": pdf_path.name,
                    "page": page_index,
                    "height": height,
                    "crops": crops,
                    "start": page_start,
                })
                all_crops.extend(crops)
            doc.close()

    print(f"Rendered {len(pages)} pages; found {len(all_crops)} crop candidates.")
    candidate_manifest = run_dir / "ocr_review.jsonl"
    if resume_manifest:
        readings = [
            saved_readings[
                f"{Path(page_info['pdf']).stem}_p{page_info['page']:03d}_c{offset + 1:03d}"
            ]
            for page_info in pages
            for offset in range(len(page_info["crops"]))
        ]
        print(f"Reusing local OCR suggestions from {candidate_manifest}; TrOCR will not run again.")
    else:
        print("Running local TrOCR transcription (cached weights only)...")
        readings = Transcriber()(all_crops)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with candidate_manifest.open("w", encoding="utf-8") as f:
            for page_info in pages:
                for offset, crop in enumerate(page_info["crops"]):
                    i = page_info["start"] + offset
                    sample_id = f"{Path(page_info['pdf']).stem}_p{page_info['page']:03d}_c{offset + 1:03d}"
                    image_name = f"{sample_id}.png"
                    crop.save(crops_dir / image_name)
                    text, legibility = readings[i]
                    f.write(json.dumps({
                        "id": sample_id,
                        "source_pdf": page_info["pdf"],
                        "page": page_info["page"],
                        "crop": f"candidates/{image_name}",
                        "text_suggestion": text,
                        "ocr_legibility_proxy": legibility,
                        "needs_text_review": True,
                    }, ensure_ascii=False) + "\n")

    print("Running InkSight reconstruction, recognition, and the existing quality/comparison flow...")
    tracer = InkSight(args.tracer)
    completed_manifest = run_dir / "pages_completed.jsonl"
    completed = set()
    if completed_manifest.exists():
        with completed_manifest.open(encoding="utf-8") as f:
            completed = {
                (row["source_pdf"], int(row["page"]))
                for row in (json.loads(line) for line in f)
            }
    for page_info in pages:
        page_key = (page_info["pdf"], page_info["page"])
        page_id = f"{Path(page_info['pdf']).stem}_p{page_info['page']:03d}"
        page_manifest = pages_dir / f"{page_id}.jsonl"
        if page_key in completed and page_manifest.exists():
            print(f"Skipping completed page {page_info['pdf']} page {page_info['page']}.")
            continue

        wait_for_gpu(args.cooldown_to_c)
        start = page_info["start"]
        end = start + len(page_info["crops"])
        page_reads = readings[start:end]
        words, readable = hand.trace_words(
            tracer,
            page_info["crops"],
            page_info["height"],
            n=args.words_per_page,
            enough=args.enough,
            min_legibility=args.min_legibility,
            reads=page_reads,
            trace_batch_size=args.trace_batch_size,
            cooldown=lambda: wait_for_gpu(args.cooldown_to_c),
        )
        print(f"{page_info['pdf']} page {page_info['page']}: {readable} OCR candidates, {len(words)} accepted strokes")
        page_rows = []
        for word_index, word in enumerate(words, 1):
            sample_id = f"{page_id}_w{word_index:02d}"
            image_name, points_name = f"{sample_id}.png", f"{sample_id}.npy"
            word["image"].save(samples_dir / image_name)
            np.save(samples_dir / points_name, word["points"])
            page_rows.append({
                "id": sample_id,
                "source_pdf": page_info["pdf"],
                "page": page_info["page"],
                "text": word["text"],
                "ocr_legibility_proxy": word["ocr_legibility"],
                "inksight_read": word["inksight_read"],
                "quality": word["quality"],
                "crop": f"samples/{image_name}",
                "points": f"samples/{points_name}",
            })
        with page_manifest.open("w", encoding="utf-8") as f:
            for row in page_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with completed_manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"source_pdf": page_info["pdf"], "page": page_info["page"]}) + "\n")
        completed.add(page_key)

    accepted = []
    for page_info in pages:
        page_id = f"{Path(page_info['pdf']).stem}_p{page_info['page']:03d}"
        page_manifest = pages_dir / f"{page_id}.jsonl"
        if page_manifest.exists():
            with page_manifest.open(encoding="utf-8") as f:
                accepted.extend(json.loads(line) for line in f)
    accepted_manifest = run_dir / "accepted.jsonl"
    with accepted_manifest.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if len(accepted) < 3:
        raise SystemExit(
            f"Only {len(accepted)} samples passed the unchanged quality checks; "
            f"review {candidate_manifest} before fitting a style."
        )

    print(f"Fitting the existing PenGPT style vector on {len(accepted)} accepted samples...")
    model = pen.Pen(args.model)
    texts = [row["text"] for row in accepted]
    points = [np.load(run_dir / row["points"]) for row in accepted]
    style, temperature = hand.fit_style(
        model, texts, points, steps=args.steps
    )
    np.save(run_dir / "style.npy", np.r_[style, temperature])
    generated = model.write(args.preview_text, style, temperature, top_k=5, seed=0)
    pen.svg(pen.layout(generated), str(run_dir / "preview.svg"), color="#333")
    print(f"Saved {len(accepted)} accepted samples, style profile, and preview under {run_dir}")


if __name__ == "__main__":
    main()
