
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image

sys.path.insert(0, str(Path("inference").resolve()))

from tracing import flatten

IMAGE_PATH = "sample2_deskewed.png"

photo = Image.open(IMAGE_PATH).convert("L")
norm = flatten(photo)

# Identify dark handwriting.
mask = norm < 0.50

# Ignore narrow page borders and scanning artifacts.
mask[:, :35] = False
mask[:, -35:] = False
mask[:30, :] = False
mask[-30:, :] = False

# Join nearby words horizontally without joining
# handwriting on vertically neighboring lines.
structure = np.ones((1, 31), dtype=bool)
grouped = ndimage.binary_dilation(mask, structure=structure)

# Calculate horizontal projection.
projection = grouped.sum(axis=1).astype(float)
projection = ndimage.gaussian_filter1d(projection, sigma=2)

# Detect active horizontal bands.
threshold = max(5, projection.max() * 0.025)
active = projection > threshold

changes = np.diff(
    np.r_[False, active, False].astype(int)
)

starts = np.where(changes == 1)[0]
ends = np.where(changes == -1)[0]

bands = []

for start, end in zip(starts, ends):
    if end - start < 8:
        continue

    # Merge bands separated by very small gaps.
    if bands and start - bands[-1][1] <= 7:
        bands[-1][1] = end
    else:
        bands.append([int(start), int(end)])

print("Detected bands:", len(bands))
print("Band coordinates:", bands)

# Draw boundaries over the deskewed page.
fig, ax = plt.subplots(figsize=(12, 14))
ax.imshow(photo, cmap="gray")

for start, end in bands:
    ax.axhline(start, color="red", linewidth=0.8)
    ax.axhline(end, color="blue", linewidth=0.8)

ax.set_title("Horizontal grouping: red=start, blue=end")
ax.axis("off")

plt.tight_layout()
plt.savefig("trocr_grouped_lines.png", dpi=150)

# Save individual crops for inspection.
out = Path("trocr_grouped_crops")
out.mkdir(exist_ok=True)

for i, (start, end) in enumerate(bands):
    pad = 8
    y0 = max(0, start - pad)
    y1 = min(photo.height, end + pad)

    region = mask[y0:y1]
    occupied = np.where(region.any(axis=0))[0]

    if len(occupied) == 0:
        continue

    x0 = max(0, int(occupied.min()) - 15)
    x1 = min(photo.width, int(occupied.max()) + 16)

    crop = photo.crop((x0, y0, x1, y1))
    crop.save(out / f"line_{i + 1:02d}.png")

print("Saved overlay: trocr_grouped_lines.png")
print("Saved crops:", out.resolve())
