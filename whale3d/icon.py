"""The app icon: the whale as chunky voxels, matching the art inside."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from . import model, shape


def whale_icon(cells: int = 22, size: int = 256) -> Image.Image:
    xs = np.linspace(-1.04, 1.04, cells * 4)
    gx, gy = np.meshgrid(xs, -xs)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    inside = model.inside_mask(points, shape.all_contours()).reshape(cells, 4, cells, 4)
    filled = inside.mean(axis=(1, 3)) >= 0.45

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=size // 6, fill=(5, 10, 32, 255))
    margin = size / 32
    step = (size - 2 * margin) / cells
    for row, col in zip(*np.nonzero(filled)):
        x, y = margin + col * step, margin + row * step
        light = 1.0 - row / cells
        color = (int(60 + 80 * light), int(90 + 100 * light), 255, 255)
        draw.rectangle((x, y, x + step * 0.86, y + step * 0.86), fill=color)
    return image
