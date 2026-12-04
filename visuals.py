"""Render reproducible figures and a synthetic 16-bit geometry exercise."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import gray16_to_gray8, letterbox, project, unproject
from metrics import iou


INK = "#142d38"
MUTED = "#526975"
PAPER = "#f4f8f8"
GRID = "#e0eaec"
TEAL = "#08796d"
BLUE = "#375f9b"
ORANGE = "#bd5424"


def label(draw, point, value, size=23, fill=INK):
    draw.text(point, value, fill=fill, font=ImageFont.load_default(size=size))


def figure(title, subtitle, height):
    image = Image.new("RGB", (1240, height), PAPER)
    draw = ImageDraw.Draw(image)
    label(draw, (55, 36), title, 36)
    label(draw, (56, 90), subtitle, 21, MUTED)
    return image, draw


def breakdown_figure(path, counts, patients, views):
    total = sum(counts.values())
    image, draw = figure(
        f"Where were the {total} strict misses?",
        f"Development audit  |  {patients} patients  /  {views} radiographs  |  compared at IoU >= 0.75", 495,
    )
    rows = [
        ("after_score_floor", "P3 candidate survives the score filter", TEAL),
        ("before_score_floor_only", "Qualifying P3 candidate only before filtering", BLUE),
        ("no_qualifying_p3", "No qualifying P3 candidate before filtering", ORANGE),
    ]
    for i, (key, caption, color) in enumerate(rows):
        y = 159 + i * 95
        n = counts[key]
        label(draw, (57, y), caption, 23)
        draw.rounded_rectangle((57, y + 38, 1020, y + 52), radius=7, fill=GRID)
        draw.rounded_rectangle((57, y + 38, 57 + 963 * n / total, y + 52), radius=7, fill=color)
        label(draw, (1060, y + 26), f"{n} / {total}", 24, color)
    label(draw, (57, 447), "A surviving candidate is evidence of geometry, not evidence of a recovered detection.", 20, MUTED)
    image.save(path)


def case_figure(path, case):
    image, draw = figure(
        "One real miss, shown with boxes only",
        "Development case  |  the same reference box is outlined in teal in every panel", 530,
    )
    panels = [
        ("01  Reference", None, TEAL, "Reference annotation"),
        ("02  After score filter", case["p3"]["box"], BLUE, f"Best P3 IoU  {iou(case['truth'], case['p3']['box']):.3f}"),
        ("03  Final working point", case["final"]["box"], ORANGE,
         f"Best final IoU  {iou(case['truth'], case['final']['box']):.3f}"),
    ]
    boxes = [case["truth"], case["p3"]["box"], case["final"]["box"]]
    xmin, ymin = min(b[0] for b in boxes), min(b[1] for b in boxes)
    xmax, ymax = max(b[2] for b in boxes), max(b[3] for b in boxes)
    gain = min(233 / (xmax - xmin), 146 / (ymax - ymin))
    for i, (title, predicted, color, caption) in enumerate(panels):
        x = 54 + 382 * i
        draw.rounded_rectangle((x, 146, x + 368, 453), radius=18, fill="white", outline=GRID, width=2)
        label(draw, (x + 25, 169), title, 23)
        draw.rounded_rectangle((x + 24, 219, x + 344, 394), radius=13, fill=PAPER)
        offset_x = x + 184 - gain * (xmax + xmin) / 2
        offset_y = 305 - gain * (ymax + ymin) / 2
        draw.rectangle(project(case["truth"], gain, offset_x, offset_y), outline=TEAL, width=4)
        if predicted:
            draw.rectangle(project(predicted, gain, offset_x, offset_y), outline=color, width=3)
        label(draw, (x + 25, 411), caption, 20, color)
    label(draw, (55, 479), "Strict match requires IoU >= 0.75. The final panel shows the closest surviving output.", 20, MUTED)
    image.save(path)


def synthetic_demo(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:430, :278]
    background = 3100 + 5000 * np.exp(-((x - 135)**2 / 10200 + (y - 213)**2 / 30500))
    bone = 26000 * np.exp(-((x - 111 - 0.038 * (y - 210))**2 / 390 + (y - 209)**2 / 18000))
    neighbor = 17000 * np.exp(-((x - 164 + 0.018 * (y - 210))**2 / 280 + (y - 214)**2 / 18700))
    defect = 7400 * np.exp(-((x - 112)**2 / 130 + (y - 180 - 0.34 * (x - 112))**2 / 9))
    pixels = np.clip(background + bone + neighbor - defect, 0, 65535).astype(np.uint16)
    raw_path = out / "synthetic16.png"
    Image.fromarray(pixels).save(raw_path)
    with Image.open(raw_path) as raw:
        image = Image.fromarray(gray16_to_gray8(np.asarray(raw)))
    truth = [87, 164, 138, 200]
    results = {}
    for size in (640, 1024):
        canvas, gain, left, top = letterbox(image, size)
        box = project(truth, gain, left, top)
        preview = canvas.convert("RGB")
        draw = ImageDraw.Draw(preview)
        draw.rectangle(box, outline="#45ddd2", width=3)
        draw.rectangle((12, 12, 279, 52), fill="#172d37")
        label(draw, (22, 20), "SYNTHETIC / GEOMETRY ONLY", 16, "white")
        preview.save(out / f"synthetic_{size}.png")
        back = unproject(box, gain, left, top)
        results[size] = {
            "letterbox_xyxy": box, "roundtrip_max_error_px": max(abs(a - b) for a, b in zip(truth, back)),
        }
    return results
