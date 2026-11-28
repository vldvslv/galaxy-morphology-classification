# Trained model

`mobilenetv2.keras` (9.7 MB) is the model chosen in `notebooks/04_compare.ipynb` for the web app.

- **Input:** a batch of RGB images, shape `(N, 224, 224, 3)`, float32, raw pixel values 0–255.
  Augmentation and `preprocess_input` are layers inside the model (augmentation is inactive at inference).
- **Output:** shape `(N, 10)`, softmax probabilities in the order of `CLASS_NAMES` in `src/config.py`.
- **Loading:** `src.predict.load_model(path)` (it imports `src.models`, which registers the custom
  `ImageNetPreprocess` layer). For a single PIL image use `src.predict.predict_image`.
- Saved without optimizer state; test accuracy 0.7549, macro-F1 0.7361 (see `reports/mobilenetv2_test_metrics.json`).

The VGG16 model (59.0 MB, test accuracy 0.7633) is not stored here; it is kept on Google Drive
(`MyDrive/Galaxy Project/models/vgg16.keras`) and can be recreated with `notebooks/03_vgg16.ipynb`.
