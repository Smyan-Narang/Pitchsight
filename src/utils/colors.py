"""Shared colour helpers."""
import numpy as np

# Heat ramp: navy -> telestrator yellow -> white. Stops are (position, RGB).
_STOPS = [(0.0, (27, 58, 107)), (0.55, (255, 210, 31)), (1.0, (255, 255, 255))]


def heat_lut() -> np.ndarray:
    """256x1x3 BGR lookup table for cv2.applyColorMap."""
    xs = np.linspace(0.0, 1.0, 256)
    pos = [p for p, _ in _STOPS]
    rgb = np.array([c for _, c in _STOPS], dtype=np.float64)
    out = np.stack([np.interp(xs, pos, rgb[:, k]) for k in range(3)], axis=1)
    return out[:, ::-1].reshape(256, 1, 3).astype(np.uint8)
