
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path("inference").resolve()))

from hand import load_photo
from tracing import flatten, ink_mask

from transformers import TrOCRProcessor, VisionEncoderDecoderModel


IMAGE_PATH = "sample1_page.png"
MODEL_NAME = "microsoft/trocr-base-handwritten"



def extract_lines(photo):
    from scipy.signal import find_peaks
    from scipy.ndimage import gaussian_filter1d

    norm = flatten(photo)
    mask = norm < 0.5

    # Count dark pixels in each horizontal row.
    projection = mask.sum(axis=1).astype(float)
    smooth = gaussian_filter1d(projection, sigma=3)

    # Ignore page-edge artifacts.
    smooth[:25] = 0
    smooth[-15:] = 0

    # Detect likely handwritten line centers.
    peaks, properties = find_peaks(
        smooth,
        distance=38,
        prominence=18,
        height=25
    )

    if len(peaks) < 2:
        raise RuntimeError(
            f"Too few line centers detected: {len(peaks)}"
        )

    # Place boundaries halfway between adjacent line centers.
    boundaries = [25]
    boundaries += [
        int((peaks[i] + peaks[i + 1]) / 2)
        for i in range(len(peaks) - 1)
    ]
    boundaries.append(photo.height - 15)

    lines = []

    for i, center in enumerate(peaks):
        y0 = max(0, boundaries[i] - 12)
        y1 = min(photo.height, boundaries[i + 1] + 12)

        region = mask[y0:y1]
        occupied = np.where(region.any(axis=0))[0]

        if len(occupied) == 0:
            continue

        x0 = max(0, int(occupied.min()) - 15)
        x1 = min(photo.width, int(occupied.max()) + 16)

        crop = photo.crop((x0, y0, x1, y1)).convert("RGB")

        # Discard tiny or mostly empty crops.
        if crop.width > 100 and crop.height > 15:
            lines.append(crop)

    return lines



def main():
    if not Path(IMAGE_PATH).exists():
        raise SystemExit(f"Image not found: {IMAGE_PATH}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    photo, _ = load_photo(IMAGE_PATH)
    print("Image size:", photo.size)

    lines = extract_lines(photo)
    print("Handwritten lines detected:", len(lines))

    if not lines:
        raise SystemExit("No handwritten lines detected.")

    output_dir = Path("trocr_lines")
    output_dir.mkdir(exist_ok=True)

    print("\nLoading TrOCR:", MODEL_NAME)
    print("First run downloads the model weights.")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

    model.eval().to(device)

    if device == "cuda":
        model.half()

    print("\n--- RECOGNITION RESULTS ---")

    for i, line in enumerate(lines):
        line.save(output_dir / f"line_{i + 1:02d}.png")

        inputs = processor(
            images=line,
            return_tensors="pt"
        )

        pixel_values = inputs.pixel_values.to(device)

        if device == "cuda":
            pixel_values = pixel_values.half()

        with torch.inference_mode():
            generated = model.generate(
                pixel_values,
                max_new_tokens=128,
                num_beams=1
            )

        text = processor.batch_decode(
            generated,
            skip_special_tokens=True
        )[0]

        print(f"\nLine {i + 1}: {text}")

    print("\nSaved line images in:", output_dir.resolve())


if __name__ == "__main__":
    main()
