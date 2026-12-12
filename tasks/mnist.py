"""MNIST dataset loader supporting 8x8, 14x14, and full 28x28 resolutions + stratified mini-batches."""

from __future__ import annotations

from dataclasses import dataclass
import os
import numpy as np

from .benchmarks import TaskData

_DEFAULT_MNIST_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "mnist.npz",
)


def _downsample_images(imgs: np.ndarray, size: int, crop_margin: int = 2) -> np.ndarray:
    """Downsample (N, 28, 28) uint8 images to (N, size*size) float64 in [0, 1].

    For size=8 with crop_margin=2: crops 28x28 -> 24x24 (removes mostly empty border)
    and averages exact 3x3 blocks -> crisp 8x8 digit representation!
    """
    if size == 28:
        return (imgs.reshape(len(imgs), -1).astype(np.float64)) / 255.0

    if crop_margin > 0:
        c = crop_margin
        imgs = imgs[:, c : 28 - c, c : 28 - c]

    h = imgs.shape[1]
    if h % size == 0:
        f = h // size
        # Fast exact block-average pooling
        out = imgs.reshape(len(imgs), size, f, size, f).mean(axis=(2, 4))
        return (out.reshape(len(imgs), -1).astype(np.float64)) / 255.0

    from PIL import Image

    out = np.empty((len(imgs), size * size), dtype=np.float64)
    for i in range(len(imgs)):
        im = Image.fromarray(imgs[i], mode="L").resize((size, size), Image.Resampling.BOX)
        out[i] = np.asarray(im, dtype=np.float64).reshape(-1) / 255.0
    return out


@dataclass
class MNISTDataset:
    name: str
    x_train: np.ndarray       # (N_tr, D) float64 in [0, 1]
    y_train: np.ndarray       # (N_tr,) int64 in [0, C-1]
    x_test: np.ndarray        # (N_te, D) float64 in [0, 1]
    y_test: np.ndarray        # (N_te,) int64 in [0, C-1]
    n_in: int
    n_out: int
    img_size: int
    classes: tuple[int, ...]
    class_train_idx: tuple[np.ndarray, ...]
    class_test_idx: tuple[np.ndarray, ...]
    ratiometric_inputs: bool = True
    require_all_inputs: bool = False  # Not every pixel needs to wire up on image tasks

    def sample_stratified_batch(
        self,
        rng: np.random.Generator,
        per_class: int,
        split: str = "train",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw a balanced stratified mini-batch with `per_class` samples per class."""
        x_src = self.x_train if split == "train" else self.x_test
        y_src = self.y_train if split == "train" else self.y_test
        idx_by_c = self.class_train_idx if split == "train" else self.class_test_idx
        chosen = []
        for c_idx in idx_by_c:
            replace = per_class > len(c_idx)
            chosen.append(rng.choice(c_idx, size=per_class, replace=replace))
        all_idx = np.concatenate(chosen)
        return x_src[all_idx], y_src[all_idx]

    def to_task_data(self, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> TaskData:
        return TaskData(
            name=self.name,
            x_train=x_tr,
            y_train=y_tr,
            x_test=x_te,
            y_test=y_te,
            n_in=self.n_in,
            n_out=self.n_out,
            ratiometric_inputs=self.ratiometric_inputs,
            require_all_inputs=self.require_all_inputs,
        )


def load_mnist(
    img_size: int = 8,
    classes: tuple[int, ...] | None = None,
    path: str = _DEFAULT_MNIST_PATH,
    crop_margin: int = 2,
) -> MNISTDataset:
    """Load real MNIST at resolution `img_size x img_size`, optionally filtering to a subset of digits."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"MNIST archive not found at {path}")
    d = np.load(path)
    x_tr_raw, y_tr_raw = d["x_train"], d["y_train"].astype(np.int64)
    x_te_raw, y_te_raw = d["x_test"], d["y_test"].astype(np.int64)

    if classes is None:
        classes = tuple(range(10))
    else:
        classes = tuple(classes)

    if len(classes) < 10:
        tr_m = np.isin(y_tr_raw, classes)
        te_m = np.isin(y_te_raw, classes)
        x_tr_raw, y_tr_raw = x_tr_raw[tr_m], y_tr_raw[tr_m]
        x_te_raw, y_te_raw = x_te_raw[te_m], y_te_raw[te_m]
        # Remap class labels to 0..C-1
        remap = {c: i for i, c in enumerate(classes)}
        y_tr = np.array([remap[int(y)] for y in y_tr_raw], dtype=np.int64)
        y_te = np.array([remap[int(y)] for y in y_te_raw], dtype=np.int64)
    else:
        y_tr = y_tr_raw
        y_te = y_te_raw

    cm = crop_margin if img_size < 28 else 0
    x_tr = _downsample_images(x_tr_raw, size=img_size, crop_margin=cm)
    x_te = _downsample_images(x_te_raw, size=img_size, crop_margin=cm)

    n_out = len(classes)
    tr_idx = tuple(np.flatnonzero(y_tr == c) for c in range(n_out))
    te_idx = tuple(np.flatnonzero(y_te == c) for c in range(n_out))

    return MNISTDataset(
        name=f"mnist_{img_size}x{img_size}_{n_out}c",
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_in=img_size * img_size,
        n_out=n_out,
        img_size=img_size,
        classes=classes,
        class_train_idx=tr_idx,
        class_test_idx=te_idx,
    )
