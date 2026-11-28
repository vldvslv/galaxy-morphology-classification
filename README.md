# Galaxy Morphology Classification Using Transfer Learning

A deep-learning model that looks at a colour image of a galaxy and tells which of ten
morphology classes it belongs to (spiral, barred spiral, smooth round, edge-on, merging, ...).
Two ImageNet-pretrained convolutional networks, **MobileNetV2** and **VGG16**, are fine-tuned on
the Galaxy10 DECaLS dataset and compared; the better trade-off between accuracy and speed
will be served in a web app that also writes a short description of the predicted galaxy type.

## Task

- **Input:** an RGB image of a galaxy (Galaxy10 images are 256×256 px; the models take 224×224).
- **Output:** one of 10 classes, the confidence, and the top-3 classes.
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
  overlapping parts of the sky. They were kept, but each group is placed in a single split, so strongly
  overlapping pictures never appear in both training and test data.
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

- **Two training stages.** Stage 1 trains only the new head with the backbone frozen (Adam, 1e-3).
  Stage 2 unfreezes the top of the backbone (MobileNetV2 from `block_12_expand`, VGG16 `block5`) and
  fine-tunes it with a small learning rate (1e-4 for MobileNetV2, 1e-5 for VGG16). The BatchNorm layers of
  MobileNetV2 stay frozen (VGG16 has none).
- **Class weights** (`balanced`) compensate for the imbalance (Cigar Shaped has only 233 training images).
- **Callbacks:** EarlyStopping on validation loss (best weights restored), ReduceLROnPlateau,
  ModelCheckpoint and BackupAndRestore on Google Drive, CSVLogger.
- The best epoch and every setting were chosen on the **validation** set; the **test** set was evaluated once per model.

## Results

Both models were evaluated once on the same held-out test set (2,640 images).

| | MobileNetV2 | VGG16 |
|---|---:|---:|
| **test accuracy** | 0.7549 | 0.7633 |
| **test macro-F1** | 0.7361 | 0.7434 |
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
- **MobileNetV2 is used for the web app**: practically the same quality with a 6× smaller file and faster CPU inference.
- Easiest classes: Round Smooth and both Edge-on classes (F1 0.85–0.90). Hardest: Disturbed (F1 ≈ 0.44)
  and Unbarred Loose Spiral (0.57–0.60), which is often confused with Disturbed, Tight Spiral and Barred Spiral.
- When MobileNetV2 is more than 90 % confident (46 % of test images), it is right 93.6 % of the time.

![MobileNetV2 training curves](reports/figures/mobilenetv2_training_curves.png)

![MobileNetV2 normalised confusion matrix](reports/figures/mobilenetv2_confusion_matrix_normalized.png)

![Per-class F1 of both models](reports/figures/compare_per_class_f1.png)

All figures are in `reports/figures/`; the numbers are in `reports/*_test_metrics.json` and
`reports/model_comparison.csv`.

## Repository structure

```
├── notebooks/
│   ├── 01_data.ipynb          download, duplicates, split, figures
│   ├── 02_mobilenetv2.ipynb   training and evaluation of MobileNetV2
│   ├── 03_vgg16.ipynb         training and evaluation of VGG16
│   └── 04_compare.ipynb       comparison table and choice of the model
├── src/
│   ├── config.py              class names, dataset URL and checksum, image size, paths
│   ├── data.py                download, HDF5 loading, duplicate search, split, tf.data pipeline
│   ├── models.py              model builder, in-model preprocessing, fine-tuning helpers
│   ├── training.py            seeds, class weights, callbacks, one training stage
│   ├── evaluation.py          metrics, top confusions, CPU timing
│   ├── plots.py               all figures
│   └── predict.py             prediction for one PIL image (used by the tests and the app)
├── tests/test_predict.py      unit tests for src/predict.py
├── data/splits/               saved split indices (small .npz)
├── models/                    trained model used by the app (.keras)
├── reports/                   metrics (.json, .csv) and figures
├── app/                       web app (coming next)
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.13 is recommended: the pinned versions are the ones of the Google Colab runtime the notebooks were run on (Python 3.13, TensorFlow 2.21, Keras 3.13, T4 GPU).

```bash
git clone https://github.com/vldvslv/galaxy-morphology-classification.git
cd galaxy-morphology-classification
pip install -r requirements.txt
```

## How to reproduce

1. Open the notebooks in Google Colab (*File → Open notebook → GitHub*, or upload them) and choose a
   **T4 GPU** runtime. The first cell mounts Google Drive and clones this repository to
   `MyDrive/Galaxy Project/galaxy-morphology-classification` (or uses an existing copy there).
2. Run them in order with *Runtime → Restart session and run all*:
   1. `01_data.ipynb` downloads `Galaxy10_DECals.h5` (from the authors' mirror at the University of Toronto,
      falling back to [Zenodo](https://zenodo.org/records/10845026)), verifies SHA256
      `19aefc47…5c1571` and writes the split. Because the split depends only on the file and seed 42,
      it reproduces `data/splits/splits_seed42.npz` exactly.
   2. `02_mobilenetv2.ipynb` and `03_vgg16.ipynb` train the models (about 40 minutes and 70 minutes on a T4).
      Checkpoints go to `MyDrive/Galaxy Project/checkpoints`; if Colab disconnects, run the notebook again
      and training continues from the last finished epoch.
   3. `04_compare.ipynb` builds the comparison table and copies the chosen model to `models/`.

GPU results can differ slightly between runs because some cuDNN operations are not deterministic,
even with all seeds fixed.

## Using the trained model

```python
from PIL import Image
from src.predict import load_model, predict_image

model = load_model("models/mobilenetv2.keras")
result = predict_image(model, Image.open("galaxy.jpg"))
print(result.class_name, result.confidence, result.top_k)
```

The model contains its own pixel scaling (`preprocess_input`), so it expects raw RGB pixels in 0..255;
`predict_image` converts any PIL image to RGB, crops it to a centred square and resizes it to 224×224
exactly as in training.

## Tests

```bash
python -m pytest -q
```

`tests/test_predict.py` checks the output format, that probabilities sum to 1, the top-k order,
greyscale/RGBA/non-square inputs, clear errors for wrong input types and too small images,
and (if `models/*.keras` exists) the trained model itself. The last cell of `04_compare.ipynb` runs the tests on Colab.

## Web app

Coming next: a Streamlit app where a user uploads a galaxy image and gets the class, the confidence and the top-3 classes.

## LLM description

Coming next: a language model will write a short description of the predicted galaxy type for the user.

## Deployment

Coming next.

## Limitations

- **Accuracy is moderate (about 75 %).** Published results on Galaxy10 DECaLS reach 85–95 %, but they often
  use larger inputs, many more epochs, bigger networks or galaxy-specific pre-training, and many of them
  do not remove the duplicated images, which makes the test set easier. The numbers are not directly comparable.
- **Some classes are hard even for people.** Disturbed vs. Merging, Unbarred Loose vs. Tight Spiral vs.
  Barred Spiral, and Edge-on with vs. without Bulge differ by small details. The labels come from volunteer
  votes, so for borderline galaxies the "true" label itself is uncertain.
- **Only Galaxy10-like images.** The model was trained on 256×256 DESI Legacy Surveys cut-outs with the
  galaxy in the centre. Photos from other telescopes, other colour mappings, screenshots or non-galaxy
  images will still get one of the ten classes; low confidence is the only warning sign.
- **Neighbour grouping stops at 60 arcsec.** A cut-out is 67 arcsec wide, so the few pairs 60–67 arcsec
  apart overlap by a thin edge and may still land in different splits.
- **Ten fixed classes.** There is no "other" or "not a galaxy" class.
- **Results depend on one split and one run.** No cross-validation; GPU training is not bit-for-bit
  deterministic, so a re-run can give slightly different numbers.

## Credits and citation

- **Dataset:** Leung, H. W., & Bovy, J. (2024). *Galaxy10 DECaLS* [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.10845026. Licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this repository does not redistribute it.
  Documentation: https://astronn.readthedocs.io/en/latest/galaxy10.html
- **Labels:** Walmsley, M. et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from
  volunteers and deep learning for 314 000 galaxies. *MNRAS* 509(3), 3966–3988.
  https://doi.org/10.1093/mnras/stab2093
- **Images:** Dey, A. et al. (2019). Overview of the DESI Legacy Imaging Surveys. *AJ* 157(5), 168.
  https://doi.org/10.3847/1538-3881/ab089d
- **Galaxy Zoo:** Lintott, C. et al. (2008), *MNRAS* 389, 1179; Lintott, C. et al. (2011), *MNRAS* 410, 166.
- **Pretrained weights:** MobileNetV2 (Sandler et al., 2018) and VGG16 (Simonyan & Zisserman, 2015)
  ImageNet weights loaded through `keras.applications`.

Acknowledgement text requested by the dataset authors:

> Galaxy10 dataset classification labels come from Galaxy Zoo. Galaxy10 dataset images come from DESI Legacy Imaging Surveys.
> Galaxy Zoo is described in Lintott et al. 2008, the GalaxyZoo Data Release 2 is described in Lintott et al. 2011, Galaxy Zoo DECaLS Campaign is described in Walmsley M. et al. 2021, DESI Legacy Imaging Surveys is described in Dey A. et al., 2019
>
> The Legacy Surveys consist of three individual and complementary projects: the Dark Energy Camera Legacy Survey (DECaLS; Proposal ID #2014B-0404; PIs: David Schlegel and Arjun Dey), the Beijing-Arizona Sky Survey (BASS; NOAO Prop. ID #2015A-0801; PIs: Zhou Xu and Xiaohui Fan), and the Mayall z-band Legacy Survey (MzLS; Prop. ID #2016A-0453; PI: Arjun Dey). DECaLS, BASS and MzLS together include data obtained, respectively, at the Blanco telescope, Cerro Tololo Inter-American Observatory, NSF's NOIRLab; the Bok telescope, Steward Observatory, University of Arizona; and the Mayall telescope, Kitt Peak National Observatory, NOIRLab. The Legacy Surveys project is honored to be permitted to conduct astronomical research on Iolkam Du'ag (Kitt Peak), a mountain with particular significance to the Tohono O'odham Nation.

## License

The code is released under the [MIT License](LICENSE). The Galaxy10 DECaLS data are licensed separately
under CC BY 4.0 by their authors (see above).
