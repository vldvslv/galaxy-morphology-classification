"""Build poster/poster.pdf (one A3 page) from the saved metrics, figures and app screenshots.

The metrics are read from reports/*.json and reports/*.csv, so they always match
the notebooks; the few numbers written in the text (split sizes, McNemar p, the
gain from fine-tuning) are taken from notebooks 01, 02 and 04. Run from the repository root:
    python poster/make_poster.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import qrcode  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import SHORT_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SHOTS = ROOT / "docs" / "screenshots"
APP_URL = sys.argv[1] if len(sys.argv) > 1 else "https://galaxy-classifier-vk.streamlit.app"
REPO_URL = "https://github.com/vldvslv/galaxy-morphology-classification"

AUTHOR = "Vladyslav Kovalenko · UID 48995"
COURSE = "Deep Learning (L4) · Suneet Kumar Gupta · 2026/27"

INK = "#14213d"
ACCENT = "#2b59c3"
PAPER = "#ffffff"
SOFT = "#eef2fb"

mobilenet = json.loads((REPORTS / "mobilenetv2_test_metrics.json").read_text())
vgg = json.loads((REPORTS / "vgg16_test_metrics.json").read_text())
ood = json.loads((REPORTS / "ood_metrics.json").read_text())
other = json.loads((REPORTS / "other_telescope_metrics.json").read_text())
comparison = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model")

# A3 portrait in inches; every position below is in figure fractions (0..1).
fig = plt.figure(figsize=(11.69, 16.54), facecolor=PAPER)


def box(x, y, w, h, colour=SOFT):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor=colour, edgecolor="none", zorder=-1))


def heading(x, y, text):
    fig.text(x, y, text, fontsize=17, fontweight="bold", color=ACCENT, va="top")


def body(x, y, text, size=11.5, **kw):
    fig.text(x, y, text, fontsize=size, color=INK, va="top", linespacing=1.45, **kw)


def picture(path, rect, title=None):
    ax = fig.add_axes(rect)
    ax.imshow(Image.open(path))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, pad=4)
    return ax


def qr_image(url):
    q = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=10, border=4)
    q.add_data(url)
    q.make(fit=True)
    return np.asarray(q.make_image(fill_color="black", back_color="white").convert("RGB"))


# ---------------------------------------------------------------- header
box(0.02, 0.905, 0.96, 0.085, colour=INK)
fig.text(0.04, 0.975, "Galaxy Morphology Classification Using Transfer Learning",
         fontsize=23, fontweight="bold", color="white", va="top")
fig.text(0.04, 0.94, AUTHOR, fontsize=15, color="white", va="top")
fig.text(0.04, 0.918, COURSE, fontsize=12, color="#c9d6ff", va="top")

L, R, W = 0.03, 0.515, 0.455   # left column, right column, column width

# ---------------------------------------------------------------- left column
box(L - 0.005, 0.735, W + 0.01, 0.16)
heading(L, 0.888, "Problem and goals")
body(L, 0.862,
     "Astronomers sort galaxies by shape (morphology): spirals,\n"
     "ellipticals, edge-on discs, mergers. Surveys now image millions\n"
     "of galaxies, far too many to label by hand.\n"
     "Goals:\n"
     "• classify a galaxy image into the 10 Galaxy10 DECaLS classes;\n"
     "• compare two ImageNet networks fine-tuned on galaxies;\n"
     "• deploy a web app with Grad-CAM, an LLM description of\n"
     "  the galaxy type and a refusal of non-galaxy images.", size=11)

box(L - 0.005, 0.505, W + 0.01, 0.222)
heading(L, 0.72, "Data: Galaxy10 DECaLS")
body(L, 0.695,
     "17,736 colour cut-outs (256×256, DESI Legacy Surveys), labels\n"
     "from Galaxy Zoo volunteers. 60 groups of identical images had\n"
     "conflicting labels → all 121 removed; neighbours < 60″ kept in\n"
     "one split. Split 70/15/15: 12,330 / 2,645 / 2,640.", size=10.5)
for k, path in enumerate(sorted((ROOT / "app" / "examples").glob("*.jpg"))):
    cell = W / 5
    ax = fig.add_axes([L + (k % 5) * cell + 0.004, 0.583 - (k // 5) * 0.07, cell - 0.008, 0.055])
    ax.imshow(Image.open(path))
    ax.axis("off")
    ax.set_title(SHORT_NAMES[int(path.name.split("_")[0])], fontsize=8.5, color=INK, pad=2)

box(L - 0.005, 0.245, W + 0.01, 0.252)
heading(L, 0.49, "Method")
steps = ["Image 224×224", "Flips, rotation ±180°,\nzoom (training only)", "MobileNetV2 / VGG16\n(ImageNet weights)",
         "GlobalAvgPool →\nDropout 0.3 → Dense(10)", "Class + confidence\n+ Grad-CAM"]
for i, text in enumerate(steps):
    y = 0.459 - i * 0.034  # top of the box; boxes are 0.022 high, so the arrows get a visible gap
    fig.patches.append(FancyBboxPatch((L + 0.07, y - 0.022), 0.3, 0.022, boxstyle="round,pad=0.003",
                                      transform=fig.transFigure, facecolor="white", edgecolor=ACCENT, lw=1.4))
    fig.text(L + 0.22, y - 0.011, text, ha="center", va="center", fontsize=9.5, color=INK)
    if i < len(steps) - 1:
        fig.patches.append(FancyArrowPatch((L + 0.22, y - 0.0255), (L + 0.22, y - 0.0305),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
                                           color=ACCENT, lw=1.4))
body(L, 0.29,
     "Stage 1: frozen backbone, train the head (Adam 1e-3).\n"
     "Stage 2: fine-tune the top blocks (1e-4 / 1e-5), BatchNorm frozen.\n"
     "Balanced class weights, early stopping on validation loss.", size=10.5)

box(L - 0.005, 0.02, W + 0.01, 0.217)
heading(L, 0.23, "“Not a galaxy” check")
body(L, 0.205,
     "Mahalanobis distance of the 1280 features to the closest galaxy\n"
     "class (threshold = 99.5th pct. of validation galaxies) + a second\n"
     "chance for photos from other telescopes (SVM + dark-sky border).\n"
     f"Test galaxies rejected: {other['test_galaxies_rejected_now']} of {other['test_galaxies']} "
     f"({other['test_galaxies_rejected_rate_now']:.2%}). Non-galaxy: {other['non_galaxy_rejected_now']} of "
     f"{other['non_galaxy_images']}\n"
     f"rejected ({other['non_galaxy_rejected_rate_now']:.2%}) vs {ood['non_galaxy_rejected_rate_confidence_rule']:.2%} "
     "with a confidence threshold.\n"
     f"Hubble/JWST/ground galaxy photos rejected: {other['holdout_galaxy_photos_rejected_rate_before']:.1%} → "
     f"{other['holdout_galaxy_photos_rejected_rate_now']:.1%} ({other['holdout_galaxy_photos']}).", size=10.5)
picture(FIGURES / "ood_distance_histogram.png", [L, 0.025, W, 0.1])

# ---------------------------------------------------------------- right column
box(R - 0.005, 0.66, W + 0.01, 0.235)
heading(R, 0.888, "Results (test set, 2,640 images)")
rows = [("", "MobileNetV2", "VGG16"),
        ("Accuracy", f"{mobilenet['accuracy']:.4f}", f"{vgg['accuracy']:.4f}"),
        ("Macro-F1", f"{mobilenet['macro_f1']:.4f}", f"{vgg['macro_f1']:.4f}"),
        ("Parameters", f"{comparison.loc['MobileNetV2', 'parameters (total)'] / 1e6:.1f} M",
         f"{comparison.loc['VGG16', 'parameters (total)'] / 1e6:.1f} M"),
        ("File size", f"{comparison.loc['MobileNetV2', 'file size (MB)']:.1f} MB",
         f"{comparison.loc['VGG16', 'file size (MB)']:.1f} MB"),
        ("CPU time / image", f"{comparison.loc['MobileNetV2', 'CPU time per image (ms)']:.0f} ms",
         f"{comparison.loc['VGG16', 'CPU time per image (ms)']:.0f} ms")]
for r, row in enumerate(rows):
    for c, cell in enumerate(row):
        fig.text(R + [0.0, 0.2, 0.34][c], 0.862 - r * 0.0165, cell, fontsize=11, color=INK, va="top",
                 fontweight="bold" if r == 0 or c == 0 else "normal")
body(R, 0.762,
     "Not significant (McNemar p = 0.318) → MobileNetV2 in the app:\n"
     "same quality, 6× smaller file, faster on a CPU.", size=10)
picture(FIGURES / "mobilenetv2_training_curves.png", [R, 0.664, W, 0.068])

box(R - 0.005, 0.395, W + 0.01, 0.257)
heading(R, 0.645, "Confusion matrix (MobileNetV2)")
picture(FIGURES / "mobilenetv2_confusion_matrix_normalized.png", [R + 0.03, 0.432, W - 0.06, 0.19])
f1 = {name: mobilenet["report"][name]["f1-score"] for name in ("Disturbed Galaxies", "Unbarred Loose Spiral Galaxies")}
body(R, 0.428, f"Hardest: Disturbed (F1 {f1['Disturbed Galaxies']:.3f}) and Unbarred Loose Spiral "
               f"({f1['Unbarred Loose Spiral Galaxies']:.3f}).", size=10.5)

box(R - 0.005, 0.135, W + 0.01, 0.252)
heading(R, 0.38, "Web app (Streamlit Community Cloud)")
picture(SHOTS / "app_result.jpg", [R, 0.165, W, 0.19])
body(R, 0.163, "Upload or click an example → class, top-3, Grad-CAM and an\n"
               "LLM description (Groq, gpt-oss-120b, from checked notes).", size=10)

box(R - 0.005, 0.02, W + 0.01, 0.107)
heading(R, 0.122, "Conclusion")
body(R, 0.098,
     "Fine-tuning adds ~25 points over frozen\n"
     "ImageNet features; ~75 % accuracy on a\n"
     "clean split. Limits: subtle classes,\n"
     "volunteer labels; other telescopes: rough.", size=10)
for i, (url, label) in enumerate([(APP_URL, "App"), (REPO_URL, "GitHub")]):
    ax = fig.add_axes([R + 0.275 + i * 0.088, 0.03, 0.084, 0.084 * 11.69 / 16.54])
    ax.imshow(qr_image(url), interpolation="nearest")
    ax.axis("off")
    ax.set_title(label, fontsize=10, color=INK, pad=2)

fig.text(0.5, 0.006, "Data: Galaxy10 DECaLS (Leung & Bovy 2024, CC BY 4.0); Galaxy Zoo DECaLS (Walmsley et al. 2022); "
         "DESI Legacy Imaging Surveys (Dey et al. 2019). For academic use only.",
         ha="center", fontsize=8, color="#555555")

out = ROOT / "poster" / "poster.pdf"
fig.savefig(out)
fig.savefig(ROOT / "poster" / "poster_preview.png", dpi=110)
print("saved", out)
