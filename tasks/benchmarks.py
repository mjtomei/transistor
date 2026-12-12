"""Stage 0 inference benchmarks: Digital XOR, Continuous 2D XOR, and Concentric Circles."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TaskData:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_in: int
    n_out: int
    ratiometric_inputs: bool = True
    require_all_inputs: bool = True


def make_xor_task() -> TaskData:
    """Classic 2-input digital XOR (4 rail-to-rail patterns)."""
    x = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    y = np.array([0, 1, 1, 0], dtype=np.int64)
    return TaskData(
        name="xor",
        x_train=x,
        y_train=y,
        x_test=x.copy(),
        y_test=y.copy(),
        n_in=2,
        n_out=1,
        ratiometric_inputs=True,
        require_all_inputs=True,
    )


def make_analog_xor_task(
    n_train: int = 32,
    n_test: int = 128,
    margin: float = 0.12,
    seed: int = 0,
) -> TaskData:
    """Continuous 2D quadrant XOR with analog voltages in [0.05, 0.95]^2."""
    rng = np.random.default_rng(seed)

    def sample_pts(n: int) -> tuple[np.ndarray, np.ndarray]:
        pts = []
        labels = []
        per_quad = max(1, n // 4)
        quads = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        for qx, qy, lab in quads:
            lo_x, hi_x = (0.05, 0.5 - margin) if qx == 0 else (0.5 + margin, 0.95)
            lo_y, hi_y = (0.05, 0.5 - margin) if qy == 0 else (0.5 + margin, 0.95)
            xs = rng.uniform(lo_x, hi_x, size=per_quad)
            ys = rng.uniform(lo_y, hi_y, size=per_quad)
            pts.append(np.stack([xs, ys], axis=1))
            labels.append(np.full(per_quad, lab, dtype=np.int64))
        return np.concatenate(pts, axis=0), np.concatenate(labels, axis=0)

    x_tr, y_tr = sample_pts(n_train)
    x_te, y_te = sample_pts(n_test)
    return TaskData(
        name="xor_analog",
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_in=2,
        n_out=1,
        ratiometric_inputs=True,
        require_all_inputs=True,
    )


def make_circle_task(
    n_train: int = 40,
    n_test: int = 160,
    r_in: float = 0.22,
    r_out_min: float = 0.34,
    r_out_max: float = 0.46,
    seed: int = 0,
) -> TaskData:
    """Continuous 2D concentric circles (inner disk = 1, outer ring = 0)."""
    rng = np.random.default_rng(seed)

    def sample_pts(n: int) -> tuple[np.ndarray, np.ndarray]:
        half = n // 2
        # Inner disk
        ang1 = rng.uniform(0.0, 2.0 * np.pi, size=half)
        rad1 = r_in * np.sqrt(rng.uniform(0.0, 1.0, size=half))
        x1 = np.stack([0.5 + rad1 * np.cos(ang1), 0.5 + rad1 * np.sin(ang1)], axis=1)
        y1 = np.ones(half, dtype=np.int64)

        # Outer ring
        ang0 = rng.uniform(0.0, 2.0 * np.pi, size=half)
        rad0 = np.sqrt(rng.uniform(r_out_min**2, r_out_max**2, size=half))
        x0 = np.stack([0.5 + rad0 * np.cos(ang0), 0.5 + rad0 * np.sin(ang0)], axis=1)
        y0 = np.zeros(half, dtype=np.int64)

        return np.concatenate([x1, x0], axis=0), np.concatenate([y1, y0], axis=0)

    x_tr, y_tr = sample_pts(n_train)
    x_te, y_te = sample_pts(n_test)
    return TaskData(
        name="circle",
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_in=2,
        n_out=1,
        ratiometric_inputs=True,
        require_all_inputs=True,
    )


def get_task(name: str, seed: int = 0) -> TaskData:
    if name == "xor":
        return make_xor_task()
    if name == "xor_analog":
        return make_analog_xor_task(seed=seed)
    if name == "circle":
        return make_circle_task(seed=seed)
    raise ValueError(f"Unknown Stage 0 task: {name!r}")
