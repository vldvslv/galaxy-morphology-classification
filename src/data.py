"""Loading Galaxy10 DECaLS, removing duplicates, splitting and tf.data pipelines."""

import hashlib
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_FILENAME,
    DATASET_SHA256,
    DATASET_URLS,
    IMG_SIZE,
    NUM_CLASSES,
    SEED,
    SPLIT_RATIOS,
)


# ---------------------------------------------------------------------------
# Download and checksum
# ---------------------------------------------------------------------------

def sha256sum(path, chunk_size=1 << 20):
    """Return the SHA256 hex digest of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(dest_dir, urls=DATASET_URLS, expected_sha256=DATASET_SHA256):
    """Download Galaxy10_DECals.h5 into `dest_dir` (skipped if a valid copy exists).

    The file is about 2.7 GB, so it is meant to be downloaded on Colab, not
    committed to the repository. The URLs are tried in order; a download only
    counts if its SHA256 matches the published checksum.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / DATASET_FILENAME

    if path.exists() and sha256sum(path) == expected_sha256:
        print(f"Found verified copy: {path}")
        return path

    tmp_path = path.with_suffix(".part")
    for url in urls:
        print(f"Downloading {url} ...")
        try:
            urllib.request.urlretrieve(url, tmp_path)
        except OSError as err:
            print(f"  failed: {err}")
            continue
        actual = sha256sum(tmp_path)
        if actual == expected_sha256:
            tmp_path.replace(path)
            print(f"Saved and verified: {path} ({path.stat().st_size:,} bytes)")
            return path
        print(f"  SHA256 mismatch: got {actual}")
        tmp_path.unlink()
    raise RuntimeError("Could not download a file with the expected SHA256")


# ---------------------------------------------------------------------------
# Reading the HDF5 file
# ---------------------------------------------------------------------------

def describe_h5(path):
    """Return {field name: (shape, dtype)} for every dataset in the file."""
    with h5py.File(path, "r") as f:
        return {key: (f[key].shape, str(f[key].dtype)) for key in f.keys()}


def load_galaxy10(path):
    """Load all images (uint8, N x 256 x 256 x 3), labels and sky coordinates.

    The images stay uint8 (about 3.5 GB in RAM). Converting the whole array to
    float32 would need about 14 GB and crash a standard Colab runtime, so the
    conversion happens per batch inside the tf.data pipeline instead.
    """
    with h5py.File(path, "r") as f:
        images = f["images"][:]
        labels = f["ans"][:].astype(np.int64)
        meta = {key: f[key][:] for key in ("ra", "dec", "redshift") if key in f}
    if images.dtype != np.uint8:
        raise TypeError(f"Expected uint8 images, got {images.dtype}")
    return images, labels, meta


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def pixel_hashes(images):
    """MD5 hash of the raw pixel bytes of every image (identical images -> same hash)."""
    return np.array([hashlib.md5(img.tobytes()).hexdigest() for img in images])


def exact_duplicate_pairs(hashes):
    """Pairs (i, j), i < j, of images whose pixels are byte-for-byte identical."""
    groups = {}
    for idx, h in enumerate(hashes):
        groups.setdefault(h, []).append(idx)
    pairs = []
    for members in groups.values():
        for k in range(1, len(members)):
            pairs.append((members[0], members[k]))
    return pairs


def angular_separation_arcsec(ra1, dec1, ra2, dec2):
    """Angular distance in arcseconds between sky positions given in degrees."""
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    # Haversine formula, numerically stable for small angles.
    a = (np.sin((dec2 - dec1) / 2) ** 2
         + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600


def positional_duplicate_pairs(ra, dec, radius_arcsec):
    """Pairs (i, j), i < j, of catalogue entries closer than `radius_arcsec` on the sky.

    Most Galaxy10 cut-outs are 256 px * 0.262 arcsec/px = 67 arcsec wide (820
    have 0.524 arcsec/px, i.e. 134 arcsec), so two entries closer than about
    67 arcsec show overlapping parts of the sky (the same
    galaxy, or two neighbours that appear in each other's image). The search
    sorts by declination, so only neighbours inside the declination window
    are compared.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    order = np.argsort(dec)
    dec_sorted = dec[order]
    window_deg = radius_arcsec / 3600.0
    pairs = []
    for pos, i in enumerate(order):
        stop = np.searchsorted(dec_sorted, dec_sorted[pos] + window_deg, side="right")
        for j in order[pos + 1:stop]:
            if angular_separation_arcsec(ra[i], dec[i], ra[j], dec[j]) <= radius_arcsec:
                pairs.append((int(min(i, j)), int(max(i, j))))
    return pairs


def group_pairs(n_items, pairs):
    """Merge pairs into groups (connected components) with a union-find.

    Returns a list of groups with at least two members, each a sorted list.
    """
    parent = list(range(n_items))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)

    groups = {}
    for idx in range(n_items):
        groups.setdefault(find(idx), []).append(idx)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def deduplicate(labels, groups):
    """Decide which indices to keep given groups of identical images.

    - all copies have the same label: keep the first copy, drop the rest;
    - copies disagree on the label: drop the whole group, because we cannot
      tell which label is right.

    Returns (keep_indices, dropped_indices, n_conflicting_groups).
    """
    drop = set()
    n_conflicting = 0
    for group in groups:
        if len(set(labels[group])) == 1:
            drop.update(group[1:])
        else:
            drop.update(group)
            n_conflicting += 1
    keep = np.array([i for i in range(len(labels)) if i not in drop], dtype=np.int64)
    dropped = np.array(sorted(drop), dtype=np.int64)
    return keep, dropped, n_conflicting


# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------

def stratified_split(indices, labels, ratios=SPLIT_RATIOS, seed=SEED):
    """Split `indices` into train / val / test, stratified by class.

    Two steps with scikit-learn: first the test part is taken from all data,
    then the validation part from the rest. With ratios (0.70, 0.15, 0.15)
    the second split takes 0.15 / 0.85 of the remaining images.
    """
    train_ratio, val_ratio, test_ratio = ratios
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"Ratios must sum to 1, got {ratios}")
    indices = np.asarray(indices)
    y = labels[indices]

    rest_idx, test_idx = train_test_split(
        indices, test_size=test_ratio, stratify=y, random_state=seed)
    train_idx, val_idx = train_test_split(
        rest_idx, test_size=val_ratio / (train_ratio + val_ratio),
        stratify=labels[rest_idx], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def stratified_group_split(indices, labels, groups, ratios=SPLIT_RATIOS, seed=SEED):
    """Like `stratified_split`, but all members of a group end up in the same part.

    Used for neighbouring galaxies whose cut-outs overlap: one representative
    (the smallest index) of each group is split with `stratified_split`, and
    the other members follow their representative. Images outside any group
    are their own representative, so for them this is a plain stratified split.
    """
    indices = np.asarray(indices)
    index_set = set(indices.tolist())
    representative = {int(i): int(i) for i in indices}
    for group in groups:
        members = [i for i in group if i in index_set]
        if len(members) > 1:
            for m in members:
                representative[m] = members[0]

    reps = np.array(sorted(set(representative.values())), dtype=np.int64)
    parts = stratified_split(reps, labels, ratios, seed)
    part_of = {int(r): k for k, part in enumerate(parts) for r in part}
    result = [[], [], []]
    for i in indices:
        result[part_of[representative[int(i)]]].append(int(i))
    return tuple(np.array(sorted(p), dtype=np.int64) for p in result)


def save_splits(path, train_idx, val_idx, test_idx, dropped_idx, dataset_sha256, seed=SEED):
    """Save split indices (positions in the original h5 file) to a small .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, train=train_idx, val=val_idx, test=test_idx, dropped=dropped_idx,
        seed=np.array(seed), dataset_sha256=np.array(dataset_sha256))


def load_splits(path):
    """Load the split file written by `save_splits` and check that parts do not overlap."""
    with np.load(path) as f:
        splits = {key: f[key] for key in ("train", "val", "test", "dropped")}
        splits["seed"] = int(f["seed"])
        splits["dataset_sha256"] = str(f["dataset_sha256"])
    check_disjoint(splits["train"], splits["val"], splits["test"])
    return splits


def check_disjoint(*parts):
    """Raise AssertionError if any index appears in more than one part."""
    seen = set()
    for part in parts:
        part_set = set(part.tolist())
        overlap = seen & part_set
        if overlap:
            raise AssertionError(f"{len(overlap)} indices appear in more than one split")
        seen |= part_set


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------

def resize_images(images):
    """Resize a batch (or one image) to IMG_SIZE and return float32 in 0..255.

    Used both by the training pipeline and by `src.predict`, so an uploaded
    image goes through exactly the same resizing as the training images.
    """
    import tensorflow as tf

    images = tf.cast(images, tf.float32)
    return tf.image.resize(images, IMG_SIZE, method="bilinear", antialias=True)


def make_dataset(images, labels, indices, batch_size=64, shuffle=False, seed=SEED):
    """Build a tf.data pipeline that reads uint8 images from RAM batch by batch.

    Only indices go into the dataset. Each batch of indices is turned into
    pixels with numpy indexing, then resized to 224x224 and cast to float32,
    so at most one batch exists in float32 at a time. Labels are one-hot
    because the macro-F1 metric in Keras expects one-hot targets.
    Pixel scaling (preprocess_input) and augmentation are inside the model.
    """
    import tensorflow as tf

    indices = np.asarray(indices, dtype=np.int64)
    ds = tf.data.Dataset.from_tensor_slices(indices)
    if shuffle:
        ds = ds.shuffle(len(indices), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    def gather(batch_idx):
        return images[batch_idx], labels[batch_idx]

    def load(batch_idx):
        x, y = tf.numpy_function(gather, [batch_idx], [tf.uint8, tf.int64])
        x.set_shape([None, *images.shape[1:]])
        y.set_shape([None])
        return resize_images(x), tf.one_hot(y, NUM_CLASSES)

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
