
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image

sys.path.insert(0, str(Path("inference").resolve()))

from tracing import flatten

photo = Image.open("sample2_deskewed.png").convert("L")
norm = flatten(photo)

mask = norm < 0.50

# Ignore page borders and scanning artifacts.
mask[:, :35] = False
mask[:, -35:] = False
mask[:30, :] = False
mask[-30:, :] = False

# Find connected handwriting components.
labels, count = ndimage.label(
    mask,
    structure=np.ones((3, 3), dtype=bool)
)

objects = ndimage.find_objects(labels)
components = []

for i, sl in enumerate(objects):
    if sl is None:
        continue

    y0, y1 = sl[0].start, sl[0].stop
    x0, x1 = sl[1].start, sl[1].stop

    area = int((labels[sl] == i + 1).sum())
    width = x1 - x0
    height = y1 - y0

    # Remove tiny specks and isolated scanning noise.
    if area < 12 or width < 3 or height < 3:
        continue

    components.append({
        "x": (x0 + x1) / 2,
        "y": (y0 + y1) / 2,
        "width": width,
        "height": height,
        "area": area,
        "box": (x0, y0, x1, y1)
    })

print("Total connected components:", count)
print("Usable components:", len(components))

# Visualize component centers.
fig, ax = plt.subplots(figsize=(12, 14))
ax.imshow(photo, cmap="gray")

xs = [c["x"] for c in components]
ys = [c["y"] for c in components]

ax.scatter(xs, ys, s=5, color="red", alpha=0.7)

ax.set_title("Connected handwriting component centers")
ax.set_xlim(0, photo.width)
ax.set_ylim(photo.height, 0)

plt.tight_layout()
plt.savefig("trocr_components.png", dpi=150)

print("Saved trocr_components.png")
