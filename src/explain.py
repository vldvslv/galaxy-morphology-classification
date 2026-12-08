"""One forward pass that returns the probabilities, the pooled features and a Grad-CAM map.

The trained model is  input -> augmentation -> ImageNetPreprocess -> backbone
-> GlobalAveragePooling2D -> Dropout -> Dense(10, softmax).  At inference the
augmentation and dropout do nothing, so running the remaining layers by hand
gives exactly the same probabilities as model(batch), and on the way we can
keep two intermediate results:

- the 1280-number feature vector after global average pooling (used by
  src/ood.py to decide whether the image looks like a Galaxy10 galaxy);
- the last 7x7 feature map of the backbone and its gradient (Grad-CAM).
"""

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from keras import layers

from src.models import ImageNetPreprocess


@dataclass
class Analysis:
    probabilities: np.ndarray  # shape (10,)
    features: np.ndarray       # shape (C,), C = 1280 for MobileNetV2
    heatmap: np.ndarray        # shape (h, w) in 0..1, h = w = 7 for 224x224 inputs


def split_model(model):
    """Return (preprocess, backbone, pooling, classifier) layers of a trained model."""
    preprocess = next(l for l in model.layers if isinstance(l, ImageNetPreprocess))
    pooling = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D))
    classifier = model.layers[-1]
    # The backbone is the nested model with the most weights (the augmentation
    # block is a nested Sequential model too, but has none).
    nested = [l for l in model.layers if hasattr(l, "layers") and l.count_params() > 0]
    backbone = max(nested, key=lambda l: l.count_params())
    return preprocess, backbone, pooling, classifier


def extract_features(model, batch):
    """Pooled backbone features for a (N, 224, 224, 3) batch of raw pixels."""
    preprocess, backbone, pooling, _ = split_model(model)
    return np.asarray(pooling(backbone(preprocess(batch), training=False)))


def analyse(model, batch, class_id=None):
    """Probabilities, features and Grad-CAM heatmap for a batch with one image.

    Grad-CAM (Selvaraju et al., 2017): the gradient of the class probability with
    respect to the last feature map tells how important each of its channels
    is for that class. The channels are averaged with these importances as
    weights; negative values are cut off (ReLU), because they speak against
    the class. Bright areas of the heatmap are the parts of the image that
    pushed the prediction towards the class most.

    class_id defaults to the predicted class.
    """
    preprocess, backbone, pooling, classifier = split_model(model)
    x = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        feature_map = backbone(preprocess(x), training=False)
        tape.watch(feature_map)
        features = pooling(feature_map)
        probs = classifier(features)
        if class_id is None:
            class_id = int(tf.argmax(probs[0]))
        score = probs[:, class_id]
    grads = tape.gradient(score, feature_map)[0]           # (7, 7, C)
    channel_weights = tf.reduce_mean(grads, axis=(0, 1))   # (C,)
    cam = tf.nn.relu(tf.reduce_sum(feature_map[0] * channel_weights, axis=-1)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return Analysis(
        probabilities=np.asarray(probs[0], dtype=np.float64),
        features=np.asarray(features[0], dtype=np.float64),
        heatmap=cam,
    )


def overlay_heatmap(image, heatmap, alpha=0.45):
    """Blend a 0..1 heatmap (any size) over an RGB uint8 image of shape (H, W, 3).

    Uses the 'jet' colour map: blue = little influence, red = strong influence.
    """
    import matplotlib

    height, width = image.shape[:2]
    resized = tf.image.resize(heatmap[..., np.newaxis], (height, width), method="bilinear").numpy()[..., 0]
    coloured = matplotlib.colormaps["jet"](np.clip(resized, 0, 1))[..., :3] * 255
    blended = (1 - alpha) * image.astype(np.float32) + alpha * coloured
    return np.clip(blended, 0, 255).astype(np.uint8)
