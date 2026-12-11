"""Shared colour helpers."""
import numpy as np

# Heat ramp (RGB): navy -> purple -> pink -> orange -> pale cream.
# Brighter always means more time spent in that area.
_STOPS = [
    (0.00, (30, 58, 138)),    # #1E3A8A navy
    (0.30, (139, 92, 246)),   # #8B5CF6 purple
    (0.55, (236, 72, 153)),   # #EC4899 pink
    (0.80, (249, 115, 22)),   # #F97316 orange
    (1.00, (254, 243, 199)),  # #FEF3C7 cream
]


def heat_lut() -> np.ndarray:
    """256x1x3 BGR lookup table for cv2.applyColorMap."""
    xs = np.linspace(0.0, 1.0, 256)
    pos = [p for p, _ in _STOPS]
    rgb = np.array([c for _, c in _STOPS], dtype=np.float64)
    out = np.stack([np.interp(xs, pos, rgb[:, k]) for k in range(3)], axis=1)
    return out[:, ::-1].reshape(256, 1, 3).astype(np.uint8)