"""The original fixed grayscale mapping and a square letterbox."""

import numpy as np
from PIL import Image


def gray16_to_gray8(pixels):
    if pixels.ndim != 2 or pixels.dtype.kind not in "ui" or pixels.min() < 0 or pixels.max() > 65535:
        raise ValueError("Expected an integer grayscale plane in [0, 65535]")
    return ((pixels.astype(np.uint32) + 128) // 257).astype(np.uint8)


def letterbox(image, size):
    width, height = image.size
    gain = size / max(width, height)
    resized = (max(1, round(width * gain)), max(1, round(height * gain)))
    left, top = (round((size - length) / 2 - 0.1) for length in resized)
    canvas = Image.new("L", (size, size), color=114)
    canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), (left, top))
    return canvas, gain, left, top


def project(box, gain, left, top):
    x1, y1, x2, y2 = box
    return [x1 * gain + left, y1 * gain + top, x2 * gain + left, y2 * gain + top]


def unproject(box, gain, left, top):
    x1, y1, x2, y2 = box
    return [(x1 - left) / gain, (y1 - top) / gain, (x2 - left) / gain, (y2 - top) / gain]
