
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image

sys.path.insert(0, str(Path("inference").resolve()))

from hand import load_photo
from tracing import flatten


IMAGE_PATH = "sample2_page1.png"

photo, _ = load_photo(IMAGE_PATH)
norm = flatten(photo)
mask = norm < 0.5

best_angle = 0
best_score = -1

# Find the rotation that makes horizontal text lines
# produce the strongest horizontal projection.
for angle in np.arange(-5.0, 5.01, 0.25):
    rotated = ndimage.rotate(
        mask.astype(np.uint8),
        angle,
        reshape=False,
        order=0,
        mode="constant",
        cval=0
    )

    projection = rotated.sum(axis=1).astype(float)
    projection = ndimage.gaussian_filter1d(projection, 8)

    score = np.var(projection)

    if score > best_score:
        best_score = score
        best_angle = angle

print("Best deskew angle:", best_angle)
print("Projection score:", best_score)

# Rotate the original image using the detected angle.
deskewed = photo.rotate(
    best_angle,
    resample=Image.Resampling.BICUBIC,
    expand=True,
    fillcolor=255
)

deskewed.save("sample2_deskewed.png")

# Compare original and corrected pages.
fig, axes = plt.subplots(1, 2, figsize=(14, 10))

axes[0].imshow(photo, cmap="gray")
axes[0].set_title("Original")

axes[1].imshow(deskewed, cmap="gray")
axes[1].set_title(f"Deskewed ({best_angle:.2f} degrees)")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("deskew_comparison.png", dpi=150)

print("Saved sample2_deskewed.png")
print("Saved deskew_comparison.png")
