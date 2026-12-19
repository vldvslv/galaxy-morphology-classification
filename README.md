# Galaxy Morphology Classification Using Transfer Learning

A deep-learning web app that looks at a colour image of a galaxy and tells which of ten
morphology classes it belongs to (spiral, barred spiral, smooth round, edge-on, merging, ...).
Two ImageNet-pretrained convolutional networks, **MobileNetV2** and **VGG16**, are fine-tuned on
the Galaxy10 DECaLS dataset and compared. The chosen model runs in a **Streamlit** app that also
shows a **Grad-CAM** map of what the network looked at, writes a short **description of the galaxy
type with a language model**, and **refuses images that are not galaxies**. Galaxy photos from other
telescopes (Hubble, JWST, ground-based) are recognised as galaxies too; a warning is shown when only the
second check for such photos accepts them.

**Author:** Vladyslav Kovalenko (UID 48995) · individual project for the Deep Learning course (lab
instructor Suneet Kumar Gupta), 2026/27.

**Live app:** https://galaxy-classifier-vk.streamlit.app

![The app: upload or click an example](docs/screenshots/app_home.jpg)

## Contents

- [Task](#task) · [Dataset](#dataset) · [Method](#method) · [Results](#results)
- [Web app](#web-app) · ["Not a galaxy" check](#not-a-galaxy-check) · [Grad-CAM](#grad-cam) · [LLM description](#llm-description)
- [Installation](#installation) · [Run the app locally](#run-the-app-locally) · [Tests](#tests) · [How to reproduce the training](#how-to-reproduce-the-training)
- [Deployment](#deployment) · [Limitations](#limitations) · [Credits and citation](#credits-and-citation)

## Task

- **Input:** an RGB image of a galaxy (Galaxy10 images are 256×256 px; the models take 224×224).
- **Output:** one of 10 classes, the confidence, the top-3 classes, a Grad-CAM map and a short description;
  or the message *"This does not look like a galaxy image"*.
- **Metrics:** accuracy and **macro-F1** (the classes are imbalanced, so every class should count equally).

## Dataset

[Galaxy10 DECaLS](https://doi.org/10.5281/zenodo.10845026) (Leung & Bovy, 2024) contains
17,736 colour cut-outs from the DESI Legacy Imaging Surveys (g, r, z bands, 256×256 px),
labelled by Galaxy Zoo DECaLS volunteers. The file is 2.7 GB and is **not** stored in this repository;
`src/data.py` downloads it and checks its SHA256.

| label | class | images | after cleaning |
|---:|---|---:|---:|
| 0 | Disturbed Galaxies | 1,081 | 1,051 |
| 1 | Merging Galaxies | 1,853 | 1,839 |
| 2 | Round Smooth Galaxies | 2,645 | 2,635 |
| 3 | In-between Round Smooth Galaxies | 2,027 | 2,021 |
| 4 | Cigar Shaped Smooth Galaxies | 334 | 333 |
| 5 | Barred Spiral Galaxies | 2,043 | 2,038 |
| 6 | Unbarred Tight Spiral Galaxies | 1,829 | 1,819 |
| 7 | Unbarred Loose Spiral Galaxies | 2,628 | 2,595 |
| 8 | Edge-on Galaxies without Bulge | 1,423 | 1,419 |
| 9 | Edge-on Galaxies with Bulge | 1,873 | 1,865 |
| | **total** | **17,736** | **17,615** |

**Cleaning and split** (`notebooks/01_data.ipynb`):

- 60 groups of pixel-identical images were found (61 extra copies). In **every** group the copies have
  different labels, so the correct class is unknown; all 121 images of these groups were removed.
- 153 groups of neighbouring entries closer than 60 arcsec (about one cut-out width, 308 images) show
  overlapping parts of the sky. They were kept, but each group is placed in a single split, so neighbours
  closer than 60 arcsec never appear in both training and test data (wider overlaps: see Limitations).
- Split 70 / 15 / 15, stratified by class, seed 42: **train 12,330 / validation 2,645 / test 2,640**.
  The indices are saved in `data/splits/splits_seed42.npz`, so the split is exactly reproducible.

![Class distribution](reports/figures/class_distribution.png)

![Examples per class](reports/figures/examples_per_class.jpg)

## Method

Both models share the same pipeline (`src/models.py`, `src/training.py`):

```
raw RGB image 224×224 (0..255)
  -> augmentation: random flips (both axes), rotation up to ±180°, zoom ±10%   (training only)
  -> preprocess_input of the backbone (inside the model)
  -> MobileNetV2 or VGG16, ImageNet weights, include_top=False
  -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(10, softmax)
```

- **Transfer learning.** 12,330 training images are too few to train a large network from scratch, so the
  convolutional layers start from ImageNet weights and only learn what is specific to galaxies.
- **Two training stages.** Stage 1 trains only the new head with the backbone frozen (Adam, 1e-3).
  Stage 2 unfreezes the top of the backbone (MobileNetV2 from `block_12_expand`, VGG16 `block5`) and
  fine-tunes it with a small learning rate (1e-4 for MobileNetV2, 1e-5 for VGG16). The BatchNorm layers of
  MobileNetV2 stay frozen (VGG16 has none).
- **Class weights** (`balanced`) compensate for the imbalance (Cigar Shaped has only 233 training images).
- **No leakage:** duplicates removed, neighbours closer than 60 arcsec kept in one split (see above).
- **Callbacks:** EarlyStopping on validation loss (best weights restored), ReduceLROnPlateau,
  ModelCheckpoint and BackupAndRestore on Google Drive, CSVLogger.
- The best epoch and every setting were chosen on the **validation** set; the **test** set was evaluated once per model.

## Results

Both models were evaluated once on the same held-out test set (2,640 images).

| | MobileNetV2 | VGG16 |
|---|---:|---:|
| **test accuracy** | **0.7549** | **0.7633** |
| **test macro-F1** | **0.7361** | **0.7434** |
| validation accuracy (best epoch) | 0.7641 | 0.7675 |
| parameters, total | 2,270,794 | 14,719,818 |
| trainable parameters, stage 1 / stage 2 | 12,810 / 1,791,946 | 5,130 / 7,084,554 |
| model file (`.keras`, no optimizer) | 9.7 MB | 59.0 MB |
| CPU time per image (Colab, 2 cores) | 208 ms | 349 ms |
| epochs, stage 1 + stage 2 | 10 + 28 | 13 + 30 |

- Fine-tuning matters: with a frozen backbone both models reach only about 51–52 % validation accuracy;
  unfreezing the top layers adds about 25 percentage points.
- VGG16 is slightly better, but the difference is not statistically significant (McNemar's exact test on
  the test set, p = 0.318: 232 images only VGG16 gets right vs. 210 only MobileNetV2 gets right).
- **MobileNetV2 is used in the web app**: practically the same quality with a 6× smaller file and faster CPU inference.
- Easiest classes: Round Smooth and both Edge-on classes (F1 0.85–0.90). Hardest: Disturbed (F1 ≈ 0.44)
  and Unbarred Loose Spiral (0.57–0.60), which is often confused with Disturbed, Tight Spiral and Barred Spiral.
- When MobileNetV2 is more than 90 % confident (46 % of test images), it is right 93.6 % of the time.

![MobileNetV2 training curves](reports/figures/mobilenetv2_training_curves.png)

![MobileNetV2 normalised confusion matrix](reports/figures/mobilenetv2_confusion_matrix_normalized.png)

![Per-class F1 of both models](reports/figures/compare_per_class_f1.png)

All figures are in `reports/figures/`; the numbers are in `reports/*_test_metrics.json`,
`reports/model_comparison.csv` and `reports/ood_*`.

## Web app

`app/app.py` (Streamlit). The page has two main blocks, **Result** and **Description**:

1. **Choose an image:** upload a JPG/JPEG/PNG file (16-bit PNGs are scaled to 8 bits) or click one of ten example
   galaxies (one test image per class, `app/examples/`); after an example, *Show my upload* returns to the own file.
2. **Checks:** files over 10 MB are refused by the upload box itself; empty, damaged, non-image, too small or
   too large (in pixels) files are stopped with *"This file cannot be
   used"*, images that are not galaxies with *"This does not look like a galaxy image"*, each with a short reason.
   Galaxy photos work best when the galaxy is small and centred, as in the training cut-outs (for example a
   256×256 cut-out from the Legacy Surveys viewer at 0.262 arcsec per pixel).
3. **Result:** a preview, the predicted class, the confidence in %, the top-3 classes with probability bars,
   a warning when the confidence is below 50 %, a warning when the photo does not look like the training cut-outs
   (for example a photo from another telescope), and the Grad-CAM map.
4. **Description:** the galaxy type and its well-known examples from a language model (or a pre-written text),
   followed by notes about this image and what to look for, added by the app.
5. **About the model:** test metrics and the numbers of the "not a galaxy" check, read from `reports/`;
   a disclaimer that the app is for academic use only.

The app reuses `src/predict.py` for the preprocessing (RGB → centred square → 224×224), so it sees images
exactly as in training.

| Example galaxy | Not a galaxy |
|---|---|
| ![Result](docs/screenshots/app_result.jpg) | ![Rejected dog photo](docs/screenshots/app_rejected.jpg) |

## "Not a galaxy" check

A classifier with ten classes always answers with one of them, even for a photo of a dog, and its
confidence is not a reliable warning (it can be 99 % "sure" about a cat). The app therefore checks the
input first (`src/ood.py`, `notebooks/05_app_assets.ipynb`):

1. **File checks:** the file must be a readable, non-empty image of at least 32×32 pixels and not one flat colour.
2. **Distance in feature space:** the 1,280 numbers after global average pooling describe how the network
   "sees" an image. For the training galaxies we store one mean vector per class and one shared covariance
   matrix (Ledoit–Wolf shrinkage). A new image gets the **Mahalanobis distance** to the closest class mean
   (Lee et al., 2018). Galaxies land close, other pictures far away.
3. **Threshold:** the 99.5th percentile of the distances of the **validation** galaxies (76.1), so about 0.5 %
   of real galaxies are rejected by design. Neither the test galaxies nor the non-galaxy images were used to set it.
4. **Second chance for galaxy photos from other telescopes** (`notebooks/06_other_telescopes.ipynb`).
   Photos from Hubble, JWST or ground-based telescopes look different from the DECaLS cut-outs (resolution,
   colours, framing), so the distance check rejected most of them. An image that fails the distance check is
   still accepted if a support vector machine (RBF kernel) on the same 1,280 features says "galaxy photo"
   **and** at least 30 % of the image border is dark sky. The SVM was trained on 284 galaxy photos against
   196 everyday pictures and 620 other astronomy pictures (nebulae, star clusters, stars, planets); the
   setting was chosen on this tuning half only. Such images are classified with a warning that the class is
   less reliable.

**Evaluation** on images never used for fitting or for choosing a setting:

| images | count | distance check only (notebook 05) | **the app now** | confidence threshold* |
|---|---:|---:|---:|---:|
| Galaxy10 **test galaxies** | 2,640 | 12 (0.45 %) | **3 (0.11 %)** | 19 (0.72 %) |
| dogs, cats (`cats_vs_dogs`) | 600 | 100 % | **100 %** | 12.2 % |
| flowers (`oxford_flowers102`) | 300 | 99.7 % | **99.7 %** | 1.3 % |
| everyday objects (`imagenette`) | 300 | 100 % | **100 %** | 6.7 % |
| Wikimedia Commons: dogs, cats, rooms, chest X-rays, text documents, screenshots, colourful pictures | 191 | 100 % | **100 %** | 6.8 % |
| synthetic: text pages, chart screenshots, noise, colour gradients, flat colours | 250 | 99.6 % | **99.6 %** | 0.8 % |
| **all non-galaxy images** | **1,641** | 1,639 (99.88 %) | **1,639 (99.88 %)** | 112 (6.83 %) |
| new everyday pictures (16 other topics, e.g. hurricanes from space, spiral shells, night sky, latte art) | 191 | 100 % | **100 %** | – |
| other astronomy: nebulae, star clusters, stars, planets | 147 | 95.2 % | **92.5 %** | – |
| **galaxy photos from other telescopes** (rejected; lower is better) | **275** | 75.6 % | **15.3 %** | – |

All numbers are rejection rates. \* reject if the top probability is below its 0.5th percentile on validation
galaxies (0.285).

The galaxy photos were split in half by the catalogue number in the title; photos without a number could not be
grouped, so a few holdout photos show the same galaxy as a tuning photo (for example "Antenna Galaxies" and
NGC 4038). Without these 25 photos (same name after translating common names, or almost identical features),
the **strict holdout of 250 photos** gives 73.6 % rejected before and **14.0 %** now, so the result does not
depend on them.

Galaxy photos from other telescopes by archive (rejected before → now): ESA/Hubble 128 photos, 75.8 % → 15.6 %;
ESA/Webb 25, 100 % → 20 %; ESO 47, 87.2 % → 19.1 %; NOIRLab 75, 60 % → 10.7 %. The groups follow the archive
the image comes from, which occasionally hosts images from another telescope. Still rejected are mostly photos
in which the galaxy fills the whole frame, so there is no dark border.

The second chance did not accept any of the 1,641 non-galaxy images of notebook 05; the two accepted ones are the
same flower and synthetic chart as before (`reports/figures/ood_missed.jpg`). Its price is a few more
accepted astronomy pictures that are not galaxies (7.5 % instead of 4.8 %). The full tables are in
`reports/ood_results.csv` and `reports/other_telescope_metrics.json`; the new images with their sources and
licences (CC BY 4.0 for ESA/Hubble, ESA/Webb, ESO, NOIRLab; Commons licences per file) are listed in
`data/external/sources.csv`.

![Distances of galaxies and other images](reports/figures/ood_distance_histogram.png)

![Galaxy photos from other telescopes: accepted with the second chance (top) and still rejected (bottom)](reports/figures/other_telescope_examples.jpg)

The classes of such photos are much less reliable than on Galaxy10. As a rough check, for accepted holdout
photos whose title names the type, the predicted class was in the right family for 25 of 44 "spiral",
2 of 6 "barred spiral" and 6 of 10 "interacting/merging" photos.

## Grad-CAM

Grad-CAM (Selvaraju et al., 2017) shows which parts of the image pushed the prediction towards the predicted class.
The gradient of the class probability with respect to the last 7×7 feature map of MobileNetV2 gives a weight for
each of its 1,280 channels; the weighted sum of the channels, with negative values cut off, is scaled up and
drawn over the image (`src/explain.py`). Red and yellow mean strong influence, blue little. For a sensible
prediction the warm colours lie on the galaxy, not on the empty sky or on neighbouring stars. The map is coarse
(7×7 cells), so it shows regions, not single pixels.

![Grad-CAM for the example images](reports/figures/gradcam_examples.jpg)

## LLM description

After the classification the app shows a description (`src/llm.py`). A language model writes only the general
part: two short paragraphs on what this type of galaxy is and how it is built, and its well-known examples.
Everything about the uploaded image is added by the app itself, so the model cannot invent details of the image
or reasons for the prediction.

- **Provider and model:** [Groq](https://groq.com) API (free tier), model `openai/gpt-oss-120b`
  (set in the Streamlit secrets as `GROQ_MODEL`).
- **Grounding:** the request contains only the predicted class and short reference notes about it
  (`src/galaxy_info.py`), checked against the Galaxy Zoo DECaLS paper, NASA and ESA/Hubble pages (listed in
  `SOURCES` there). The model is told to use only these facts and not to write about any image, the classifier or
  Grad-CAM. An answer that still mentions the image, the classifier, the prediction, the confidence, Grad-CAM,
  greyscale or the notes themselves is not used (`OFF_TOPIC` check): the model is asked again, up to three times
  in total, and only then the pre-written text of the class is shown.
- **Added by the app:** when the confidence is below 50 %, a first sentence says that the classifier is unsure
  and names the other likely classes; a note when the photo seems to come from another telescope; a paragraph
  *About this image* with a few coarse notes (`image_notes`): the confidence level in four buckets (below 50 %,
  50–70 %, 70–90 %, 90 % or more), the second most likely class if its probability is at least 15 %, whether the
  Grad-CAM map is strongest in the central part (the middle third) or away from it, and whether the image is greyscale; and finally what
  to look for in an image of this class (from the pre-written texts).
- **Caching:** the request depends only on the class, so each general text is generated once per class and cached
  (`st.cache_data`), which keeps the free API limit safe. The cache key also contains the instructions, the model
  name and the reference notes, so a changed prompt or model never reuses old texts.
- **Fallback:** without an API key, without network, when the rate limit is reached or when the answer is not
  used, the app shows the pre-written description of the class with the same added parts and a note. The app
  therefore always works.
- **Key handling:** the key is read with `st.secrets` (Streamlit Cloud secrets or the local
  `.streamlit/secrets.toml`, which is in `.gitignore`), or from the `GROQ_API_KEY` environment variable. It is never stored in the repository;
  `tests/test_secrets.py` checks this.

## Repository structure

```
├── app/
│   ├── app.py                 Streamlit web app
│   ├── examples/              one test image per class (clickable examples)
│   └── requirements.txt       packages for the app only (used by Streamlit Cloud)
├── notebooks/
│   ├── 01_data.ipynb          download, duplicates, split, figures
│   ├── 02_mobilenetv2.ipynb   training and evaluation of MobileNetV2
│   ├── 03_vgg16.ipynb         training and evaluation of VGG16
│   ├── 04_compare.ipynb       comparison table and choice of the model
│   ├── 05_app_assets.ipynb    "not a galaxy" detector and its evaluation, app examples, Grad-CAM
│   └── 06_other_telescopes.ipynb  second chance for galaxy photos from other telescopes and its evaluation
├── src/
│   ├── config.py              class names, dataset URL and checksum, image size, paths
│   ├── data.py                download, HDF5 loading, duplicate search, split, tf.data pipeline
│   ├── models.py              model builder, in-model preprocessing, fine-tuning helpers
│   ├── training.py            seeds, class weights, callbacks, one training stage
│   ├── evaluation.py          metrics, top confusions, CPU timing
│   ├── plots.py               all training figures
│   ├── predict.py             prediction for one PIL image
│   ├── explain.py             probabilities, features and Grad-CAM in one pass
│   ├── ood.py                 upload checks, the Mahalanobis "not a galaxy" detector, the other-telescope check
│   ├── galaxy_info.py         checked notes and fallback descriptions for the ten classes
│   └── llm.py                 Groq request with fallback
├── tests/                     unit tests (pytest) and small test images
├── data/                      split indices and data/external/sources.csv (new images, sources, licences)
├── models/                    mobilenetv2.keras (app model), galaxy_detector.npz, other_telescope_check.npz
├── reports/                   metrics (.json, .csv) and figures
├── poster/                    poster.pdf and the script that builds it
├── docs/screenshots/          app screenshots
├── .streamlit/config.toml     app theme (secrets.toml is local only and ignored by git)
├── requirements.txt           full environment (training, notebooks, tests)
└── LICENSE
```

## Installation

Python 3.12 or 3.13. The pinned versions in `requirements.txt` are those of the Google Colab runtime the notebooks
were run on (Python 3.13, TensorFlow 2.21, Keras 3.13, T4 GPU); the app and the tests were also checked locally
with Python 3.12 on Windows.

```bash
git clone https://github.com/vldvslv/galaxy-morphology-classification.git
cd galaxy-morphology-classification
pip install -r requirements.txt
```

For the app alone, `pip install -r app/requirements.txt` is enough.

## Run the app locally

```bash
streamlit run app/app.py
```

The app opens at http://localhost:8501. To get descriptions from the language model, create a free key at
https://console.groq.com/keys and put it into `.streamlit/secrets.toml` (never commit this file):

```toml
GROQ_API_KEY = "your-key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Without the file the app still works and shows the pre-written descriptions.

## Tests

```bash
python -m pytest -q
```

133 tests (about 0.5–2 minutes on a laptop CPU):

- `tests/test_predict.py` – output format, probabilities sum to 1, top-k order, greyscale/RGBA/non-square
  inputs, clear errors for wrong types and too small images, the trained model loads and gives valid output;
- `tests/test_data.py` – duplicate groups, dropping conflicting copies, the group-aware split keeps
  neighbours together, has the right sizes and is reproducible;
- `tests/test_inputs.py` – empty, non-image, damaged, too small and too large files, EXIF rotation, 16-bit PNGs, flat images, the detector
  (threshold, save/load), the Grad-CAM pass gives the same probabilities as the model,
  **every example galaxy is accepted and classified correctly**, **real pictures (dog, cat, room, painting, chest X-ray,
  text document, screenshot) and synthetic images are rejected**;
- `tests/test_other_telescopes.py` – the dark-border rule, the NumPy SVM decision equals scikit-learn,
  save/load, the second chance is used only after the distance check fails, **five galaxy photos from
  ESA/Hubble, ESA/Webb, ESO and NOIRLab are accepted** (`tests/data/other_telescopes/`, CC BY 4.0),
  **the real non-galaxy photos are still rejected with the second chance**, RGBA/greyscale/palette PNGs;
- `tests/test_llm.py` – fallback without a key, on rate limit, network errors and empty answers; the prompt
  contains the reference notes; the uncertainty warning is added by the app; the low-confidence threshold; the bucketed notes about the image
  (confidence level, second class, Grad-CAM focus, other telescope, greyscale) are added to the description and
  the fallback; the request contains only the class and its notes; answers about the image or the classifier are
  not used;
- `tests/test_secrets.py` – no Groq key in any file git would commit, `.streamlit/secrets.toml` is ignored,
  the app reads the key only through `get_secret` (secrets, then the environment).

The tests that need the trained model are skipped if `models/*.keras` or `models/galaxy_detector.npz` is missing.

## How to reproduce the training

1. Open the notebooks in Google Colab and choose a **T4 GPU** runtime. The first cell mounts Google Drive
   and uses (or clones) the repository in `MyDrive/Galaxy Project/galaxy-morphology-classification`.
2. Run them in order with *Runtime → Restart session and run all*:
   1. `01_data.ipynb` downloads `Galaxy10_DECals.h5` (from the authors' mirror at the University of Toronto,
      falling back to [Zenodo](https://zenodo.org/records/10845026)), verifies SHA256
      `19aefc47…5c1571` and writes the split; it reproduces `data/splits/splits_seed42.npz` exactly.
   2. `02_mobilenetv2.ipynb` and `03_vgg16.ipynb` train the models (about 40 and 70 minutes on a T4).
      Checkpoints go to `MyDrive/Galaxy Project/checkpoints`; after a disconnect, run the notebook again and
      training continues from the last finished epoch.
   3. `04_compare.ipynb` builds the comparison table and copies the chosen model to `models/`.
   4. `05_app_assets.ipynb` fits the "not a galaxy" detector, evaluates it and exports the app examples
      (about 15 minutes, most of it for downloading the comparison datasets).
   5. `06_other_telescopes.ipynb` downloads the images listed in `data/external/sources.csv`, chooses and fits
      the second chance for galaxy photos from other telescopes and evaluates it (about 15 minutes; it clones
      the repository into the Colab session and does not need Google Drive).

GPU results can differ slightly between runs because some cuDNN operations are not deterministic,
even with all seeds fixed.

Using the model from Python:

```python
from PIL import Image
from src.predict import load_model, predict_image

model = load_model("models/mobilenetv2.keras")
result = predict_image(model, Image.open("galaxy.jpg"))
print(result.class_name, result.confidence, result.top_k)
```

## Deployment

The app runs on **Streamlit Community Cloud**: https://galaxy-classifier-vk.streamlit.app
(free tier, deployed from this repository, branch `main`, entry point `app/app.py`, Python 3.12,
packages from `app/requirements.txt`; the Groq key is stored in the app's secrets).
Streamlit was chosen instead of Hugging Face Spaces because free Gradio and Docker Spaces now require a paid plan.

The free tier puts an app to sleep when nobody has opened it for a while. Before a demo, open the link a few
minutes earlier; if it shows *"This app has gone to sleep"*, click **"Yes, get this app back up!"** and wait
about a minute until the page loads. **If the "Your app is waking up" screen stays for more than 2 minutes,
reload the page (F5):** the app is usually already running behind that screen. The first classification after a restart takes a few extra seconds while
the model loads.

To deploy your own copy: fork the repository, sign in at https://share.streamlit.io with GitHub, choose
*Create app → Deploy a public app from GitHub*, set the main file to `app/app.py`, and paste the two lines of
`secrets.toml` into *Advanced settings → Secrets*.

## Limitations

- **Accuracy is moderate (about 75 %).** Published results on Galaxy10 DECaLS reach 85–95 %, but they often
  use larger inputs, many more epochs, bigger networks or galaxy-specific pre-training, and many of them
  do not remove the duplicated images, which makes the test set easier. The numbers are not directly comparable.
- **Some classes are hard even for people.** Disturbed vs. Merging, Unbarred Loose vs. Tight Spiral vs.
  Barred Spiral, and Edge-on with vs. without Bulge differ by small details. The labels come from volunteer
  votes, so for borderline galaxies the "true" label itself is uncertain.
- **Trained on Galaxy10-like images only.** The model was trained on DESI Legacy Surveys cut-outs with the
  galaxy in the centre. Galaxy photos from other telescopes are now accepted much more often (15.3 % rejected
  instead of 75.6 %), but their class is a rough guess, and photos where the galaxy fills the whole frame are
  still often rejected. Two of 1,641 non-galaxy test images pass the check, and about 7.5 % of other astronomy
  pictures (nebulae, planets, star clusters) are taken for galaxies, so the check is strong but not perfect.
- **The second chance was fitted on a few hundred images.** 284 galaxy photos and about 800 other pictures;
  kinds of pictures that are in none of the sets may behave differently. The new images are downloaded from
  their archives by address, so a re-run depends on those addresses staying online (7 of 1,720 failed already).
- **Grad-CAM is coarse** (7×7) and shows correlation, not a full explanation of the decision.
- **The description comes from a language model.** It is grounded in checked notes, but it can still phrase
  things imprecisely. The language model knows nothing about the picture; the app adds only a few coarse notes
  (confidence level, second class, where Grad-CAM points, other telescope, greyscale), not what the galaxy looks
  like in detail, so similar images get the same text.
- **Neighbour grouping stops at 60 arcsec.** Most cut-outs are 67 arcsec wide (0.262 arcsec/px), but 820 are
  134 arcsec wide (0.524 arcsec/px), and square cut-outs also overlap along the diagonal. 20 pairs about 60–100 arcsec
  apart therefore overlap partly and lie in different splits (11 of them touch the test set, and the two largest
  overlaps have different labels); this concerns well under 1 % of the 2,640 test images.
- **VGG16 was stopped by the epoch limit** (its best epoch was the last one, 43), so it might improve a little
  with more epochs; the limit was the same for both models to keep the comparison fair.
- **Results depend on one split and one run.** No cross-validation; GPU training is not bit-for-bit
  deterministic, so a re-run can give slightly different numbers.

## Credits and citation

- **Dataset:** Leung, H. W., & Bovy, J. (2024). *Galaxy10 DECaLS* [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.10845026. Licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this repository does not redistribute it
  (only ten example cut-outs in `app/examples/`). Documentation: https://astronn.readthedocs.io/en/latest/galaxy10.html
- **Labels:** Walmsley, M. et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from
  volunteers and deep learning for 314 000 galaxies. *MNRAS* 509(3), 3966–3988.
  https://doi.org/10.1093/mnras/stab2093
- **Images:** Dey, A. et al. (2019). Overview of the DESI Legacy Imaging Surveys. *AJ* 157(5), 168.
  https://doi.org/10.3847/1538-3881/ab089d
- **Galaxy Zoo:** Lintott, C. et al. (2008), *MNRAS* 389, 1179; Lintott, C. et al. (2011), *MNRAS* 410, 166.
- **Pretrained weights:** MobileNetV2 (Sandler et al., 2018) and VGG16 (Simonyan & Zisserman, 2015)
  ImageNet weights loaded through `keras.applications`.
- **Methods:** Grad-CAM – Selvaraju, R. R. et al. (2017), ICCV; Mahalanobis out-of-distribution score –
  Lee, K. et al. (2018), NeurIPS; covariance shrinkage – Ledoit, O. & Wolf, M. (2004).
- **Language model:** `openai/gpt-oss-120b` served by the Groq API (https://console.groq.com).
- **Images for testing the "not a galaxy" check:** TensorFlow Datasets `cats_vs_dogs`, `oxford_flowers102`,
  `imagenette`; freely licensed photos from Wikimedia Commons (authors and licences in
  `reports/ood_wikimedia_sources.csv` and `tests/data/not_galaxies/sources.csv`).
- **Galaxy photos from other telescopes and other astronomy pictures** (testing and fitting the second chance;
  not redistributed except five small test copies in `tests/data/other_telescopes/`): ESA/Hubble & NASA,
  ESA/Webb (NASA, ESA, CSA), ESO and NOIRLab/NSF/AURA, all under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the full credit line of each image is on its page,
  linked in `data/external/sources.csv`. Everyday pictures from Wikimedia Commons, licences per file in the same list.
- **Support vector machine:** scikit-learn `SVC` (Pedregosa, F. et al., 2011, *JMLR* 12, 2825–2830).
- **Class notes:** sources listed in `src/galaxy_info.py` (Galaxy Zoo DECaLS paper, NASA Science, ESA/Hubble, ESO).

Acknowledgement text requested by the dataset authors:

> Galaxy10 dataset classification labels come from Galaxy Zoo. Galaxy10 dataset images come from DESI Legacy Imaging Surveys.
> Galaxy Zoo is described in Lintott et al. 2008, the GalaxyZoo Data Release 2 is described in Lintott et al. 2011, Galaxy Zoo DECaLS Campaign is described in Walmsley M. et al. 2021, DESI Legacy Imaging Surveys is described in Dey A. et al., 2019
>
> The Legacy Surveys consist of three individual and complementary projects: the Dark Energy Camera Legacy Survey (DECaLS; Proposal ID #2014B-0404; PIs: David Schlegel and Arjun Dey), the Beijing-Arizona Sky Survey (BASS; NOAO Prop. ID #2015A-0801; PIs: Zhou Xu and Xiaohui Fan), and the Mayall z-band Legacy Survey (MzLS; Prop. ID #2016A-0453; PI: Arjun Dey). DECaLS, BASS and MzLS together include data obtained, respectively, at the Blanco telescope, Cerro Tololo Inter-American Observatory, NSF's NOIRLab; the Bok telescope, Steward Observatory, University of Arizona; and the Mayall telescope, Kitt Peak National Observatory, NOIRLab. The Legacy Surveys project is honored to be permitted to conduct astronomical research on Iolkam Du'ag (Kitt Peak), a mountain with particular significance to the Tohono O'odham Nation.

## License

The code is released under the [MIT License](LICENSE). The Galaxy10 DECaLS data are licensed separately
under CC BY 4.0 by their authors (see above); the Wikimedia Commons test images keep their own licences, and the
five test images from ESA/Hubble, ESA/Webb, ESO and NOIRLab are under CC BY 4.0 with the credits in
`tests/data/other_telescopes/sources.csv`.
