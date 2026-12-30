"""Draws the two images used by the multimodal pattern (run once; the PNGs are committed).

The facts in these images appear nowhere in the text documents, so only a pattern that indexes
images can answer questions about them.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "data" / "images"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def f(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def bar_chart(path, title, labels, values, unit, color, ymax, fmt):
    w, h = 1200, 700
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.text((60, 30), title, font=f(34, True), fill="#1f2328")
    left, right, top, bottom = 110, w - 50, 120, h - 110
    for i in range(0, 6):
        v = ymax * i / 5
        y = bottom - (bottom - top) * i / 5
        d.line([(left, y), (right, y)], fill="#e5e7eb", width=1)
        d.text((left - 15, y), fmt(v), font=f(18), fill="#57606a", anchor="rm")
    n = len(values)
    slot = (right - left) / n
    for i, (lab, v) in enumerate(zip(labels, values)):
        x0 = left + i * slot + slot * 0.18
        x1 = left + (i + 1) * slot - slot * 0.18
        y = bottom - (bottom - top) * v / ymax
        d.rectangle([x0, y, x1, bottom], fill=color)
        d.text(((x0 + x1) / 2, y - 10), f"{fmt(v)}{unit}", font=f(20, True), fill="#1f2328", anchor="ms")
        d.text(((x0 + x1) / 2, bottom + 14), lab, font=f(18), fill="#1f2328", anchor="mt")
    d.line([(left, bottom), (right, bottom)], fill="#1f2328", width=2)
    d.text((60, h - 40), "Nordlys Bank (fictional) - internal data for the RAG lab", font=f(16), fill="#8c959f")
    im.save(path)


OUT.mkdir(parents=True, exist_ok=True)
bar_chart(OUT / "savings-rate-history.png", "Flex Savings interest rate by quarter",
          ["Q1 2025", "Q2 2025", "Q3 2025", "Q4 2025", "Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
          [3.00, 2.90, 2.75, 2.60, 2.45, 2.30, 2.20, 2.10], "%", "#0969da", 3.5, lambda v: f"{v:.2f}")
bar_chart(OUT / "support-wait-times.png", "Average phone wait time by support line (November 2026)",
          ["Card line", "Fraud line", "Mortgage line", "Payments line", "Savings line"],
          [4, 2, 9, 6, 3], " min", "#8250df", 10, lambda v: f"{v:.0f}")
print("ok")
