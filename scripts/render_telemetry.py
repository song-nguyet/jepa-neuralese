"""Render social preview + telemetry chart from committed JSON (PIL only)."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "artifacts" / "telemetry.json").read_text())
M = D["tasks"]

# Social preview 1280x640
W, H = 1280, 640
img = Image.new("RGB", (W, H), (7, 11, 20))
d = ImageDraw.Draw(img)
for y in range(H):
    t = y / H
    d.line([(0, y), (W, y)], fill=(int(11 + 10 * t), int(18 + 14 * t), int(36 + 26 * t)))
d.text((60, 60), "JEPA-NEURALESE  v29.0.0", fill=(56, 189, 248))
d.text((60, 110), "Spectral Latent-Predictive Architectures,", fill=(238, 244, 255))
d.text((60, 150), "Collapse Spectra & Pocket World Models", fill=(238, 244, 255))
t2 = M["T2"]["metrics"]
t4 = M["T4"]["metrics"]
t5 = M["T5"]["metrics"]
cards = [
    ("SJ-1 CCA", "verified"),
    ("SJ-3 Koopman", f"{t4['relative_error_mean']*100:.2f}% err"),
    ("T2 linear probe", f"{t2['linear_probe_mean']:.3f}"),
    ("SJ-5 planner", "not supported"),
]
for i, (k, v) in enumerate(cards):
    x = 60 + i * 295
    d.rounded_rectangle((x, 250, x + 270, 370), radius=14, fill=(15, 22, 40), outline=(37, 53, 92))
    d.text((x + 18, 275), k, fill=(142, 164, 210))
    d.text((x + 18, 310), v, fill=(52, 211, 153))
d.text((60, 430), "Formal-model studio on synthetic systems · 0 external reproductions (2026-12-21)", fill=(142, 164, 210))
d.text((60, 480), "zero-dep Rust · forward-only WASM · seeded telemetry", fill=(142, 164, 210))
img.save(ROOT / "assets" / "social_preview_1280x640.png")

# Telemetry bar chart 1000x520
img2 = Image.new("RGB", (1000, 520), (7, 11, 20))
d2 = ImageDraw.Draw(img2)
vals = [
    ("linear probe", t2["linear_probe_mean"]),
    ("kNN", t2["knn_mean"]),
    ("eff rank /16", t2["effective_rank_mean"] / 16),
    ("collapse entropy", t2["collapse_entropy_mean"] / 3),
    ("T4 rho", t4["rho_leading_mean"]),
    ("oracle H25", t5["Oracle_H25_success_mean"]),
    ("spectral H25", t5["SpectralMpc_H25_success_mean"]),
]
colors = [(52,211,153),(56,189,248),(167,139,250),(251,191,36),(52,211,153),(52,211,153),(248,113,113)]
d2.text((30, 20), "JEPA-NEURALESE — seeded telemetry (5 seeds)", fill=(238,244,255))
for i, ((k, v), c) in enumerate(zip(vals, colors)):
    x = 30 + i * 138
    h = int(max(2, min(1, v)) * 360)
    d2.rectangle((x, 460 - h, x + 110, 460), fill=c)
    d2.text((x, 462), k, fill=(142,164,210))
    d2.text((x, 470 + 14), f"{v:.3f}", fill=(238,244,255))
img2.save(ROOT / "assets" / "telemetry_chart.png")
print("wrote assets/social_preview_1280x640.png, assets/telemetry_chart.png")
