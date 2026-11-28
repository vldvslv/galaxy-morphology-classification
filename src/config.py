"""Project-wide constants: class names, dataset source, image size and paths."""

from pathlib import Path

# Class names in the order of the integer labels stored in the `ans` field of
# Galaxy10_DECals.h5 (label 0 -> CLASS_NAMES[0], ...). Every notebook, the
# prediction code and the web app take the names from this single list.
CLASS_NAMES = [
    "Disturbed Galaxies",                # 0
    "Merging Galaxies",                  # 1
    "Round Smooth Galaxies",             # 2
    "In-between Round Smooth Galaxies",  # 3
    "Cigar Shaped Smooth Galaxies",      # 4
    "Barred Spiral Galaxies",            # 5
    "Unbarred Tight Spiral Galaxies",    # 6
    "Unbarred Loose Spiral Galaxies",    # 7
    "Edge-on Galaxies without Bulge",    # 8
    "Edge-on Galaxies with Bulge",       # 9
]
NUM_CLASSES = len(CLASS_NAMES)

# Short names for plot axes where the full names do not fit.
SHORT_NAMES = [
    "Disturbed",
    "Merging",
    "Round smooth",
    "In-between smooth",
    "Cigar",
    "Barred spiral",
    "Tight spiral",
    "Loose spiral",
    "Edge-on no bulge",
    "Edge-on bulge",
]

# Dataset: Leung & Bovy (2024), Zenodo record 10845026, CC-BY-4.0.
# The authors' University of Toronto mirror hosts the same file and is much
# faster from Colab than Zenodo; the SHA256 check guarantees identical bytes.
DATASET_URLS = (
    "https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5",
    "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5",
)
DATASET_FILENAME = "Galaxy10_DECals.h5"
DATASET_SHA256 = "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"
DATASET_NUM_IMAGES = 17736

# Images are stored as 256x256 RGB uint8 and resized to the ImageNet input size.
IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)

SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test

# Repository layout.
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_seed42.npz"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR = REPO_ROOT / "models"
