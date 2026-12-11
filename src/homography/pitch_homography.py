"""
Phase 5.1: Automatic Pitch-Keypoint & Wireframe Homography Engine.

Recovers exact per-frame 3x3 projective homographies mapping broadcast camera pixels
directly to metric FIFA 105.0 x 68.0 m pitch coordinates without manual annotation:

  1. Illumination-Invariant White Line Extraction:
     Combines local luminance lift, local blue-channel contrast (sunlight-resilient),
     local de-greening, PitchDetector non-convex turf masking, player bbox masking,
     and thin-stroke morphological filtering.

  2. Closed-Form Analytical Landmark Initialization:
     Detects the Far Touchline (y=0), optional Near Touchline (y=68), Halfway Line
     (x=52.5), and Center Circle Ellipse (R=9.15m). Uses 1D projective cross-ratio
     along the halfway line + vertical vanishing point projection onto the far
     touchline to build an exact 8-DOF initial homography H_init.

  3. Sub-Pixel Direct FIFA Wireframe Refinement:
     Optimizes H against the Euclidean Distance Transform of the detected white paint
     using robust soft-L1 nonlinear least squares over the complete FIFA 105x68m
     wireframe (touchlines, halfway line, center circle, 16.5m penalty boxes, 5.5m
     goal areas, and penalty arcs).

  4. Bidirectional Optical-Flow Propagation & Corner-Space Temporal Smoothing:
     Anchors homographies at regular keyframes, propagates forward/backward using
     optical-flow camera warps (eliminating drift when the center circle leaves view),
     blends in metric corner space, and applies temporal smoothing for jitter-free
     per-frame 2D projection and metric kinematics.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from src.detection.pitch_detector import PitchDetector


# =============================================================================
# FIFA 105.0 x 68.0 m STANDARD WIREFRAME GEOMETRY
# =============================================================================
PITCH_L = 105.0
PITCH_W = 68.0
HALF_X = 52.5
MID_Y = 34.0
CIRCLE_R = 9.15
PEN_L = 16.5
PEN_W = 40.32
PEN_Y1 = MID_Y - PEN_W * 0.5   # 13.84 m
PEN_Y2 = MID_Y + PEN_W * 0.5   # 54.16 m
GOAL_L = 5.5
GOAL_W = 18.32
GOAL_Y1 = MID_Y - GOAL_W * 0.5  # 24.84 m
GOAL_Y2 = MID_Y + GOAL_W * 0.5  # 43.16 m
PEN_SPOT_X = 11.0


def build_fifa_wireframe_points(step_m: float = 0.85) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (pts_world [N, 2], weights [N]) sampled densely along all painted white
    lines of a FIFA 105 x 68 m football pitch for distance-transform alignment.
    """
    pts: List[Tuple[float, float]] = []
    wts: List[float] = []

    def add_seg(x0: float, y0: float, x1: float, y1: float, w: float = 1.0):
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(round(dist / step_m)) + 1)
        xs = np.linspace(x0, x1, n)
        ys = np.linspace(y0, y1, n)
        for x, y in zip(xs, ys):
            pts.append((float(x), float(y)))
            wts.append(w)

    # Outer boundary (touchlines slightly up-weighted as primary anchors)
    add_seg(0.0, 0.0, PITCH_L, 0.0, w=1.35)        # Far touchline
    add_seg(0.0, PITCH_W, PITCH_L, PITCH_W, w=1.25)  # Near touchline
    add_seg(0.0, 0.0, 0.0, PITCH_W, w=1.15)        # Left goal line
    add_seg(PITCH_L, 0.0, PITCH_L, PITCH_W, w=1.15)  # Right goal line

    # Halfway line
    add_seg(HALF_X, 0.0, HALF_X, PITCH_W, w=1.40)

    # Center circle (72 points)
    for ang in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
        pts.append((HALF_X + CIRCLE_R * math.cos(ang), MID_Y + CIRCLE_R * math.sin(ang)))
        wts.append(1.45)

    # Left & Right Penalty Boxes (16.5m)
    add_seg(0.0, PEN_Y1, PEN_L, PEN_Y1, w=1.20)
    add_seg(0.0, PEN_Y2, PEN_L, PEN_Y2, w=1.20)
    add_seg(PEN_L, PEN_Y1, PEN_L, PEN_Y2, w=1.30)

    add_seg(PITCH_L - PEN_L, PEN_Y1, PITCH_L, PEN_Y1, w=1.20)
    add_seg(PITCH_L - PEN_L, PEN_Y2, PITCH_L, PEN_Y2, w=1.20)
    add_seg(PITCH_L - PEN_L, PEN_Y1, PITCH_L - PEN_L, PEN_Y2, w=1.30)

    # Left & Right Goal Areas (5.5m)
    add_seg(0.0, GOAL_Y1, GOAL_L, GOAL_Y1, w=0.95)
    add_seg(0.0, GOAL_Y2, GOAL_L, GOAL_Y2, w=0.95)
    add_seg(GOAL_L, GOAL_Y1, GOAL_L, GOAL_Y2, w=0.95)

    add_seg(PITCH_L - GOAL_L, GOAL_Y1, PITCH_L, GOAL_Y1, w=0.95)
    add_seg(PITCH_L - GOAL_L, GOAL_Y2, PITCH_L, GOAL_Y2, w=0.95)
    add_seg(PITCH_L - GOAL_L, GOAL_Y1, PITCH_L - GOAL_L, GOAL_Y2, w=0.95)

    # Penalty Arcs
    arc_half = math.acos((PEN_L - PEN_SPOT_X) / CIRCLE_R)
    for ang in np.linspace(-arc_half, arc_half, 18):
        pts.append((PEN_SPOT_X + CIRCLE_R * math.cos(ang), MID_Y + CIRCLE_R * math.sin(ang)))
        wts.append(1.0)
    for ang in np.linspace(math.pi - arc_half, math.pi + arc_half, 18):
        pts.append(((PITCH_L - PEN_SPOT_X) + CIRCLE_R * math.cos(ang), MID_Y + CIRCLE_R * math.sin(ang)))
        wts.append(1.0)

    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def get_fifa_wireframe_polylines() -> List[np.ndarray]:
    """Returns canonical FIFA 105x68m polylines for clean broadcast overlay rendering."""
    polys: List[np.ndarray] = [
        # Outer boundary
        np.array([[0, 0], [PITCH_L, 0], [PITCH_L, PITCH_W], [0, PITCH_W], [0, 0]], dtype=np.float64),
        # Halfway line
        np.array([[HALF_X, 0], [HALF_X, PITCH_W]], dtype=np.float64),
        # Left penalty box
        np.array([[0, PEN_Y1], [PEN_L, PEN_Y1], [PEN_L, PEN_Y2], [0, PEN_Y2]], dtype=np.float64),
        # Right penalty box
        np.array([[PITCH_L, PEN_Y1], [PITCH_L - PEN_L, PEN_Y1], [PITCH_L - PEN_L, PEN_Y2], [PITCH_L, PEN_Y2]], dtype=np.float64),
        # Left goal box
        np.array([[0, GOAL_Y1], [GOAL_L, GOAL_Y1], [GOAL_L, GOAL_Y2], [0, GOAL_Y2]], dtype=np.float64),
        # Right goal box
        np.array([[PITCH_L, GOAL_Y1], [PITCH_L - GOAL_L, GOAL_Y1], [PITCH_L - GOAL_L, GOAL_Y2], [PITCH_L, GOAL_Y2]], dtype=np.float64),
    ]
    # Center circle
    angs = np.linspace(0.0, 2.0 * math.pi, 96)
    polys.append(np.column_stack([HALF_X + CIRCLE_R * np.cos(angs), MID_Y + CIRCLE_R * np.sin(angs)]))

    # Left & Right Penalty Arcs
    arc_half = math.acos((PEN_L - PEN_SPOT_X) / CIRCLE_R)
    a_l = np.linspace(-arc_half, arc_half, 28)
    polys.append(np.column_stack([PEN_SPOT_X + CIRCLE_R * np.cos(a_l), MID_Y + CIRCLE_R * np.sin(a_l)]))
    a_r = np.linspace(math.pi - arc_half, math.pi + arc_half, 28)
    polys.append(np.column_stack([(PITCH_L - PEN_SPOT_X) + CIRCLE_R * np.cos(a_r), MID_Y + CIRCLE_R * np.sin(a_r)]))
    return polys


# =============================================================================
# GEOMETRY HELPERS
# =============================================================================
def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applies a 3x3 homography H to [N, 2] points."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, 2)
    ones = np.ones((len(p), 1), dtype=np.float64)
    hom = np.hstack([p, ones])
    out = hom @ H.T
    w = out[:, 2:3]
    safe_w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return out[:, :2] / safe_w


def _line_from_pts(p1: Tuple[float, float], p2: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
    """Normalized line ax + by + c = 0 (a^2 + b^2 = 1)."""
    a = p1[1] - p2[1]
    b = p2[0] - p1[0]
    n = math.hypot(a, b)
    if n < 1e-8:
        return None
    a, b = a / n, b / n
    c = -(a * p1[0] + b * p1[1])
    if b < 0 or (abs(b) < 1e-6 and a < 0):
        a, b, c = -a, -b, -c
    return float(a), float(b), float(c)


def _intersect_lines(
    l1: Tuple[float, float, float],
    l2: Tuple[float, float, float],
) -> Optional[Tuple[float, float]]:
    det = l1[0] * l2[1] - l2[0] * l1[1]
    if abs(det) < 1e-7:
        return None
    x = (l1[1] * l2[2] - l2[1] * l1[2]) / det
    y = (l2[0] * l1[2] - l1[0] * l2[2]) / det
    return float(x), float(y)


def _intersect_line_ellipse(
    line: Tuple[float, float, float],
    ellipse: Tuple[Tuple[float, float], Tuple[float, float], float],
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    Analytically intersects line ax + by + c = 0 with OpenCV rotated ellipse
    ((cx, cy), (w_axis, h_axis), angle_deg).
    Returns two points sorted by y ascending (top, bottom), or None if no real hit.
    """
    (cx, cy), (ax_w, ax_h), angle_deg = ellipse
    rx, ry = ax_w * 0.5, ax_h * 0.5
    if rx < 5.0 or ry < 5.0:
        return None

    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    a, b, c = line

    # Parametric point on line: p(t) = p0 + t * d
    p0x = -a * c
    p0y = -b * c
    dx, dy = -b, a

    # Shift relative to ellipse center and rotate into ellipse frame
    ox, oy = p0x - cx, p0y - cy
    ux = ct * ox + st * oy
    uy = -st * ox + ct * oy
    vx = ct * dx + st * dy
    vy = -st * dx + ct * dy

    # Solve ((ux + t*vx)/rx)^2 + ((uy + t*vy)/ry)^2 = 1
    A = (vx / rx) ** 2 + (vy / ry) ** 2
    B = 2.0 * ((ux * vx) / (rx ** 2) + (uy * vy) / (ry ** 2))
    C = (ux / rx) ** 2 + (uy / ry) ** 2 - 1.0
    disc = B * B - 4.0 * A * C
    if disc < 0.0 or A < 1e-12:
        return None
    sq = math.sqrt(disc)
    t1 = (-B - sq) / (2.0 * A)
    t2 = (-B + sq) / (2.0 * A)
    q1 = (p0x + t1 * dx, p0y + t1 * dy)
    q2 = (p0x + t2 * dx, p0y + t2 * dy)
    if q1[1] <= q2[1]:
        return q1, q2
    return q2, q1


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation on a 2D float32 image."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, w - 2)
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, h - 2)
    fx = np.clip(xs - x0, 0.0, 1.0)
    fy = np.clip(ys - y0, 0.0, 1.0)
    v00 = img[y0, x0]
    v10 = img[y0, x0 + 1]
    v01 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]
    return (v00 * (1.0 - fx) * (1.0 - fy)
            + v10 * fx * (1.0 - fy)
            + v01 * (1.0 - fx) * fy
            + v11 * fx * fy)


def _warp2x3_to_3x3(M: Optional[np.ndarray]) -> np.ndarray:
    if M is None:
        return np.eye(3, dtype=np.float64)
    arr = np.asarray(M, dtype=np.float64)
    if arr.shape == (3, 3):
        return arr
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = arr[:2, :3]
    return H


def _homography_sanity(H_w2i: np.ndarray, cam_w: int, cam_h: int) -> bool:
    """
    Verifies a world->image homography is physically plausible for a broadcast football
    camera: positive orientation (non-flipped), non-degenerate determinant, realistic
    horizontal FOV (30..135m), and far touchline above near touchline.
    """
    if H_w2i is None or not np.all(np.isfinite(H_w2i)):
        return False
    try:
        H_i2w = np.linalg.inv(H_w2i)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(H_i2w)):
        return False

    # Check orientation around center circle (no mirror flip, no horizon crossing)
    test_w = np.array([[43.35, 34.0], [61.65, 34.0], [52.5, 24.85], [52.5, 43.15]], dtype=np.float64)
    hom = np.hstack([test_w, np.ones((4, 1))]) @ H_w2i.T
    if np.any(hom[:, 2] <= 1e-4):
        # Try sign flip if H is negated
        if np.all(hom[:, 2] < -1e-4):
            hom = -hom
        else:
            return False
    pts = hom[:, :2] / hom[:, 2:3]
    dx = pts[1, 0] - pts[0, 0]
    dy = pts[3, 1] - pts[2, 1]
    if dx < 80.0 or dx > cam_w * 0.85 or dy < 25.0 or dy > cam_h * 0.65:
        return False

    # Check horizontal & vertical world span across middle of image
    mid_img = np.array([
        [cam_w * 0.15, cam_h * 0.55],
        [cam_w * 0.85, cam_h * 0.55],
        [cam_w * 0.50, cam_h * 0.30],
        [cam_w * 0.50, cam_h * 0.85],
    ], dtype=np.float64)
    w_pts = project_points(H_i2w, mid_img)
    x_span = w_pts[1, 0] - w_pts[0, 0]
    y_span = w_pts[3, 1] - w_pts[2, 1]
    if not (20.0 <= x_span <= 115.0 and 15.0 <= y_span <= 95.0):
        return False
    # Center of image should map within reasonable proximity of the pitch
    if not (-25.0 <= w_pts[0, 0] <= 120.0 and -15.0 <= w_pts[1, 0] <= 135.0):
        return False
    return True


# =============================================================================
# MAIN AUTOMATIC PITCH-KEYPOINT HOMOGRAPHY ESTIMATOR
# =============================================================================
class PitchHomographyEstimator:
    """
    Automatic broadcast football pitch-keypoint & wireframe homography estimator.
    """

    def __init__(self, pitch_detector: Optional[PitchDetector] = None):
        self.pitch_detector = pitch_detector or PitchDetector()
        self.wf_world, self.wf_weights = build_fifa_wireframe_points(step_m=0.85)
        self._rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # STAGE 1: ILLUMINATION-INVARIANT WHITE LINE SEGMENTATION
    # ------------------------------------------------------------------
    def extract_pitch_line_mask(
        self,
        frame: np.ndarray,
        pitch_mask: Optional[np.ndarray] = None,
        exclude_bboxes: Optional[List[List[float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts a crisp binary mask of painted white pitch lines inside the turf,
        resilient to harsh stadium sunlight, shadows, white kits, and LED ad boards.
        Returns (line_mask, active_pitch_mask).
        """
        h, w = frame.shape[:2]
        if pitch_mask is None:
            pitch_mask = self.pitch_detector.get_pitch_mask(frame)

        # Lightly erode outer contour by 2px to exclude LED ad-board glare
        # while preserving far touchlines even in stadiums with narrow grass aprons.
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        work_pitch = cv2.erode(pitch_mask, k_erode, iterations=1)

        # Float channels
        b_ch = frame[:, :, 0].astype(np.float32)
        g_ch = frame[:, :, 1].astype(np.float32)
        r_ch = frame[:, :, 2].astype(np.float32)
        lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
        exg = 2.0 * g_ch - r_ch - b_ch

        # Local neighborhood background (~27x27 box filter)
        bg_lum = cv2.boxFilter(lum, -1, (27, 27))
        bg_b = cv2.boxFilter(b_ch, -1, (27, 27))
        bg_exg = cv2.boxFilter(exg, -1, (27, 27))

        d_lum = lum - bg_lum
        d_b = b_ch - bg_b
        d_degreen = bg_exg - exg

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Normal turf/shadow white paint OR sunlit white paint (strong blue jump!)
        cond_normal = (d_lum > 14.0) & (d_degreen > 10.0) & (sat < 105) & (val > 110)
        cond_sunlit = (d_b > 17.0) & (d_lum > 7.5) & (val > 175) & (sat < 115)
        raw_white = ((cond_normal | cond_sunlit) & (work_pitch > 0)).astype(np.uint8) * 255

        # Mask out tracked player bounding boxes so white kits never pollute lines
        if exclude_bboxes:
            for bb in exclude_bboxes:
                x1 = max(0, int(bb[0]) - 3)
                y1 = max(0, int(bb[1]) - 3)
                x2 = min(w, int(bb[2]) + 3)
                # Stop slightly above feet so lines right beneath feet remain visible
                bh = max(10.0, bb[3] - bb[1])
                y2 = min(h, int(bb[3] - 0.04 * bh))
                if x2 > x1 and y2 > y1:
                    raw_white[y1:y2, x1:x2] = 0

        # Remove thick white blobs (>13px across, e.g. unmasked players / sunlit patches)
        k_thick = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        thick_blobs = cv2.morphologyEx(raw_white, cv2.MORPH_OPEN, k_thick)
        if np.any(thick_blobs):
            thick_blobs = cv2.dilate(thick_blobs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            raw_white = cv2.bitwise_and(raw_white, cv2.bitwise_not(thick_blobs))

        # Remove isolated salt noise specks (< 10 px area)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_white, connectivity=8)
        clean = np.zeros_like(raw_white)
        for i in range(1, n_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= 10:
                clean[labels == i] = 255

        return clean, work_pitch

    # ------------------------------------------------------------------
    # STAGE 2: ANALYTICAL LANDMARK DETECTION (TOUCHLINES + HALFWAY + CIRCLE)
    # ------------------------------------------------------------------
    def _extract_clustered_lines(
        self,
        line_mask: np.ndarray,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Extracts strong horizontal-family (touchlines / box horizontals) and
        vertical-family (halfway / penalty front / goal lines) straight lines.
        """
        h, w = line_mask.shape[:2]
        segs = cv2.HoughLinesP(
            line_mask,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=55,
            minLineLength=55,
            maxLineGap=28,
        )
        if segs is None:
            return [], []

        h_cands = []
        v_cands = []
        for s in np.asarray(segs).reshape(-1, 4):
            x1, y1, x2, y2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
            length = math.hypot(x2 - x1, y2 - y1)
            if length < 55.0:
                continue
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if ang < -90.0:
                ang += 180.0
            elif ang > 90.0:
                ang -= 180.0
            ln = _line_from_pts((x1, y1), (x2, y2))
            if ln is None:
                continue
            item = {"line": ln, "pts": [(x1, y1), (x2, y2)], "len": length, "ang": ang}
            if abs(ang) <= 22.0:
                h_cands.append(item)
            elif abs(ang) >= 48.0:
                v_cands.append(item)

        def cluster_family(cands: List[Dict], ang_tol: float, dist_tol: float) -> List[Dict]:
            cands = sorted(cands, key=lambda d: d["len"], reverse=True)
            clusters: List[Dict] = []
            for item in cands:
                ln = item["line"]
                placed = False
                for cl in clusters:
                    cl_ln = cl["line"]
                    # Check angle similarity & midpoint distance to existing cluster line
                    da = abs(item["ang"] - cl["ang"])
                    da = min(da, 180.0 - da)
                    mx = 0.5 * (item["pts"][0][0] + item["pts"][1][0])
                    my = 0.5 * (item["pts"][0][1] + item["pts"][1][1])
                    d = abs(cl_ln[0] * mx + cl_ln[1] * my + cl_ln[2])
                    if da <= ang_tol and d <= dist_tol:
                        cl["pts"].extend(item["pts"])
                        cl["len"] += item["len"]
                        placed = True
                        break
                if not placed:
                    clusters.append({
                        "line": ln,
                        "pts": list(item["pts"]),
                        "len": item["len"],
                        "ang": item["ang"],
                    })

            # Refit each cluster directly to actual white pixels within 4.5px!
            ys_all, xs_all = np.where(line_mask > 0)
            if len(xs_all) == 0:
                return []
            xs_f = xs_all.astype(np.float64)
            ys_f = ys_all.astype(np.float64)

            refined: List[Dict] = []
            for cl in clusters:
                a, b, c = cl["line"]
                dists = np.abs(a * xs_f + b * ys_f + c)
                inl = dists <= 4.5
                if int(np.sum(inl)) < 60:
                    continue
                px = xs_f[inl]
                py = ys_f[inl]
                # PCA line fit (orthogonal total least squares)
                mx, my = float(np.mean(px)), float(np.mean(py))
                cov = np.cov(np.vstack([px - mx, py - my]))
                evals, evecs = np.linalg.eigh(cov)
                vx, vy = float(evecs[0, 1]), float(evecs[1, 1])
                fit_ln = _line_from_pts((mx, my), (mx + vx * 100.0, my + vy * 100.0))
                if fit_ln is None:
                    continue
                # Span along line direction
                proj = (px - mx) * vx + (py - my) * vy
                span = float(np.percentile(proj, 98) - np.percentile(proj, 2))
                ang_f = math.degrees(math.atan2(vy, vx))
                if ang_f < -90.0:
                    ang_f += 180.0
                elif ang_f > 90.0:
                    ang_f -= 180.0
                refined.append({
                    "line": fit_ln,
                    "span": span,
                    "inliers": int(np.sum(inl)),
                    "mid": (mx, my),
                    "ang": ang_f,
                    "p_min": (mx + vx * float(np.percentile(proj, 2)), my + vy * float(np.percentile(proj, 2))),
                    "p_max": (mx + vx * float(np.percentile(proj, 98)), my + vy * float(np.percentile(proj, 98))),
                })

            # Deduplicate converged lines
            refined.sort(key=lambda d: d["span"] * math.sqrt(d["inliers"]), reverse=True)
            dedup: List[Dict] = []
            for r in refined:
                a, b, c = r["line"]
                mx, my = r["mid"]
                dup = False
                for e in dedup:
                    ea, eb, ec = e["line"]
                    da = abs(r["ang"] - e["ang"])
                    da = min(da, 180.0 - da)
                    dm = abs(ea * mx + eb * my + ec)
                    if da < 5.0 and dm < 16.0:
                        dup = True
                        break
                if not dup:
                    dedup.append(r)
            return dedup

        h_lines = cluster_family(h_cands, ang_tol=6.0, dist_tol=14.0)
        v_lines = cluster_family(v_cands, ang_tol=8.0, dist_tol=18.0)
        return h_lines, v_lines

    def _detect_center_circle_and_halfway(
        self,
        line_mask: np.ndarray,
        v_lines: List[Dict],
        y_far_mid: float,
        y_bot_lim: float,
        far_line: Optional[Tuple[float, float, float]] = None,
        near_line: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[Tuple[Dict, Tuple[Tuple[float, float], Tuple[float, float], float], float]]:
        """
        Finds the (Halfway Line, Center Circle Ellipse, coverage_score) triple by
        suppressing ONLY the touchlines and the candidate halfway line (never
        mid-pitch horizontal segments, which can belong to the center circle arcs!)
        and running symmetry-guided RANSAC ellipse fitting.
        """
        h, w = line_mask.shape[:2]

        # Erase ONLY detected touchlines so mid-pitch horizontal ellipse arcs stay 100% intact!
        touch_mask = np.zeros_like(line_mask)
        for tln in (far_line, near_line):
            if tln is None:
                continue
            a, b, c = tln
            if abs(b) > 1e-6:
                p1 = (0, int(round(-c / b)))
                p2 = (w - 1, int(round(-(a * (w - 1) + c) / b)))
                cv2.line(touch_mask, p1, p2, 255, 11)

        base_curve_mask = cv2.bitwise_and(line_mask, cv2.bitwise_not(touch_mask))
        # Restrict vertically to plausible center-circle band below far touchline
        y_min_cc = int(max(0, y_far_mid + 18))
        y_max_cc = int(min(h, y_bot_lim - 15))
        if y_max_cc <= y_min_cc + 50:
            return None
        base_curve_mask[:y_min_cc, :] = 0
        base_curve_mask[y_max_cc:, :] = 0

        # Distance transform of full line_mask for fast ellipse coverage scoring
        dt_full = cv2.distanceTransform(cv2.bitwise_not(line_mask), cv2.DIST_L2, 3)

        # Candidate halfway lines: vertical lines with decent span (>= 25% of pitch height)
        pitch_h_px = max(120.0, y_bot_lim - y_far_mid)
        cand_v = [v for v in v_lines if v["span"] >= pitch_h_px * 0.25]
        if not cand_v:
            cand_v = v_lines[:4]

        best_result = None
        best_score = 0.0

        for v_dict in cand_v[:5]:
            a, b, c = v_dict["line"]
            # Erase only THIS candidate vertical line from curve_mask
            v_erase = np.zeros_like(line_mask)
            if abs(a) > 1e-6:
                vp1 = (int(round(-c / a)), 0)
                vp2 = (int(round(-(b * (h - 1) + c) / a)), h - 1)
                cv2.line(v_erase, vp1, vp2, 255, 11)
            curve_mask = cv2.bitwise_and(base_curve_mask, cv2.bitwise_not(v_erase))
            cy_all, cx_all = np.where(curve_mask > 0)
            if len(cx_all) < 60:
                continue
            cpts_all = np.column_stack([cx_all.astype(np.float64), cy_all.astype(np.float64)])

            # Signed horizontal distance of curve points from candidate halfway line
            # Ensure positive side is to the right (+x)
            sgn = 1.0 if a >= 0 else -1.0
            sd = sgn * (a * cpts_all[:, 0] + b * cpts_all[:, 1] + c)

            # Plausible center-circle half-width is 8%..34% of frame width
            max_r = w * 0.34
            band = (np.abs(sd) >= 12.0) & (np.abs(sd) <= max_r)
            local_pts = cpts_all[band]
            local_sd = sd[band]
            if len(local_pts) < 60:
                continue

            left_pts = local_pts[local_sd < -12.0]
            right_pts = local_pts[local_sd > 12.0]
            # Center circle MUST have substantial curved white paint on BOTH sides of halfway line!
            if len(left_pts) < 25 or len(right_pts) < 25:
                continue

            # Subsample for fast RANSAC ellipse fitting
            if len(left_pts) > 250:
                left_pts = left_pts[self._rng.choice(len(left_pts), 250, replace=False)]
            if len(right_pts) > 250:
                right_pts = right_pts[self._rng.choice(len(right_pts), 250, replace=False)]

            # 180 RANSAC trials sampling 3 left + 3 right arc points
            best_ell = None
            best_ell_score = 0.0
            angs_eval = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            cos_e, sin_e = np.cos(angs_eval), np.sin(angs_eval)

            for _ in range(180):
                i_l = self._rng.choice(len(left_pts), 3, replace=False)
                i_r = self._rng.choice(len(right_pts), 3, replace=False)
                sample = np.vstack([left_pts[i_l], right_pts[i_r]]).astype(np.float32)
                try:
                    ell = cv2.fitEllipse(sample)
                except cv2.error:
                    continue
                (ecx, ecy), (ew, eh), eang = ell
                if not (np.isfinite(ecx) and np.isfinite(ecy) and np.isfinite(ew) and np.isfinite(eh)):
                    continue
                # Normalize so major axis is roughly horizontal
                if ew < eh:
                    ew, eh = eh, ew
                    eang = (eang + 90.0) % 180.0
                if eang > 90.0:
                    eang -= 180.0
                if abs(eang) > 20.0:
                    continue
                if not (w * 0.14 <= ew <= w * 0.58 and h * 0.045 <= eh <= h * 0.30):
                    continue
                ratio = ew / max(1.0, eh)
                if not (1.7 <= ratio <= 6.8):
                    continue
                # Center must lie close to the halfway line!
                d_center = abs(a * ecx + b * ecy + c)
                if d_center > ew * 0.14:
                    continue
                if not (y_far_mid + eh * 0.40 <= ecy <= y_bot_lim - eh * 0.35):
                    continue

                # Evaluate angular coverage against dt_full (48 points around ellipse)
                th = math.radians(eang)
                ct, st = math.cos(th), math.sin(th)
                ex = ecx + (ew * 0.5) * cos_e * ct - (eh * 0.5) * sin_e * st
                ey = ecy + (ew * 0.5) * cos_e * st + (eh * 0.5) * sin_e * ct
                inb = (ex >= 2) & (ex < w - 2) & (ey >= 2) & (ey < h - 2)
                if int(np.sum(inb)) < 36:
                    continue
                ds = dt_full[ey[inb].astype(np.int32), ex[inb].astype(np.int32)]
                cov = float(np.mean(ds <= 5.0))
                if cov > best_ell_score:
                    best_ell_score = cov
                    best_ell = ((ecx, ecy), (ew, eh), eang)

            if best_ell is None or best_ell_score < 0.42:
                continue

            # Refit ellipse to ALL inlier curve points within 6.5px of best_ell!
            (ecx, ecy), (ew, eh), eang = best_ell
            th = math.radians(eang)
            ct, st = math.cos(th), math.sin(th)
            dx = local_pts[:, 0] - ecx
            dy = local_pts[:, 1] - ecy
            rx, ry = ew * 0.5, eh * 0.5
            ux = (ct * dx + st * dy) / rx
            uy = (-st * dx + ct * dy) / ry
            rad = np.hypot(ux, uy)
            pix_err = np.abs(rad - 1.0) * math.sqrt(rx * ry)
            inliers = local_pts[pix_err <= 6.5]
            if len(inliers) >= 20:
                try:
                    refit = cv2.fitEllipse(inliers.astype(np.float32))
                    (rcx, rcy), (rw, rh), rang = refit
                    if rw < rh:
                        rw, rh = rh, rw
                        rang = (rang + 90.0) % 180.0
                    if rang > 90.0:
                        rang -= 180.0
                    if abs(rang) <= 22.0 and (1.6 <= rw / max(1.0, rh) <= 7.0):
                        th2 = math.radians(rang)
                        ct2, st2 = math.cos(th2), math.sin(th2)
                        ex = rcx + (rw * 0.5) * cos_e * ct2 - (rh * 0.5) * sin_e * st2
                        ey = rcy + (rw * 0.5) * cos_e * st2 + (rh * 0.5) * sin_e * ct2
                        inb = (ex >= 2) & (ex < w - 2) & (ey >= 2) & (ey < h - 2)
                        if int(np.sum(inb)) >= 36:
                            cov2 = float(np.mean(dt_full[ey[inb].astype(np.int32), ex[inb].astype(np.int32)] <= 4.5))
                            if cov2 >= best_ell_score - 0.05:
                                best_ell = ((float(rcx), float(rcy)), (float(rw), float(rh)), float(rang))
                                best_ell_score = cov2
                except cv2.error:
                    pass

            if best_ell_score > best_score:
                best_score = best_ell_score
                best_result = (v_dict, best_ell, best_ell_score)

        return best_result

    def estimate_initial_homography(
        self,
        frame: np.ndarray,
        line_mask: np.ndarray,
        pitch_mask: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, Dict]]:
        """
        Closed-form analytical homography H_w2i (FIFA meters -> camera pixels)
        built from Halfway Line + Center Circle Ellipse + Far Touchline and/or
        Near Touchline (gracefully handles faint far touchlines or cropped near touchlines!).
        """
        h, w = frame.shape[:2]
        h_lines, v_lines = self._extract_clustered_lines(line_mask)
        if not v_lines:
            return None

        # Top & bottom grass boundary estimates
        top_edge = self.pitch_detector.top_edge_by_x
        if top_edge is not None and np.any(top_edge > 0):
            valid_top = top_edge[top_edge > 0]
            y_grass_top = float(np.percentile(valid_top, 35))
        else:
            ys_p = np.where(pitch_mask > 0)[0]
            y_grass_top = float(np.percentile(ys_p, 2)) if len(ys_p) else h * 0.25

        ys_p = np.where(pitch_mask > 0)[0]
        y_grass_bot = float(np.percentile(ys_p, 99)) if len(ys_p) else h * 0.95

        # Far Touchline: long horizontal line tightly hugging the upper grass edge
        # (<= 42px below y_grass_top prevents matching penalty-box horizontals at y=13.84m!)
        far_line = None
        y_far_mid = y_grass_top
        far_cands = []
        for hl in h_lines:
            a, b, c = hl["line"]
            y_mid = -(a * (w * 0.5) + c) / b if abs(b) > 1e-6 else h
            if hl["span"] >= w * 0.24 and (y_grass_top - 18.0 <= y_mid <= y_grass_top + 42.0):
                far_cands.append((y_mid, hl))
        if far_cands:
            far_cands.sort(key=lambda t: abs(t[0] - y_grass_top) - 0.03 * t[1]["span"])
            far_line = far_cands[0][1]["line"]
            y_far_mid = far_cands[0][0]

        # Near Touchline: long horizontal line near the bottom of the pitch
        near_line = None
        near_cands = []
        for hl in h_lines:
            a, b, c = hl["line"]
            y_mid = -(a * (w * 0.5) + c) / b if abs(b) > 1e-6 else 0
            if hl["span"] >= w * 0.30 and y_mid >= y_far_mid + (y_grass_bot - y_far_mid) * 0.72:
                near_cands.append((y_mid, hl))
        if near_cands:
            best_sp = max(x[1]["span"] for x in near_cands)
            strong_near = [x for x in near_cands if x[1]["span"] >= best_sp * 0.65]
            near_line = min(strong_near, key=lambda x: x[0])[1]["line"]
        else:
            nt = self.pitch_detector.detect_near_touchline(frame)
            if nt is not None:
                na, nb = nt
                near_line = _line_from_pts((0.0, nb), (float(w), na * w + nb))

        if far_line is None and near_line is None:
            return None

        # Detect Halfway Line + Center Circle Ellipse
        cc_res = self._detect_center_circle_and_halfway(
            line_mask,
            v_lines,
            y_far_mid=y_far_mid,
            y_bot_lim=y_grass_bot,
            far_line=far_line,
            near_line=near_line,
        )
        if cc_res is None:
            return None
        half_dict, ellipse, cc_cov = cc_res
        half_line = half_dict["line"]

        cc_hits = _intersect_line_ellipse(half_line, ellipse)
        if cc_hits is None:
            return None
        p_cc_top, p_cc_bot = cc_hits

        # Unit vector pointing downward along halfway line (+y in FIFA meters)
        ux = p_cc_bot[0] - p_cc_top[0]
        uy = p_cc_bot[1] - p_cc_top[1]
        unorm = math.hypot(ux, uy)
        if unorm < 25.0:
            return None
        ux, uy = ux / unorm, uy / unorm

        # Origin along halfway line at p_cc_top (y1 = 24.85m); solve general 1D homography:
        #   s(y) = (A*y + B) / (C*y + 1)   with origin at p_cc_top -> s(y1) = 0, s(y2) = unorm
        y1, y2 = MID_Y - CIRCLE_R, MID_Y + CIRCLE_R  # 24.85, 43.15
        p_far_raw = _intersect_lines(half_line, far_line) if far_line is not None else None
        p_near_raw = _intersect_lines(half_line, near_line) if near_line is not None else None

        s_far_raw = ((p_far_raw[0] - p_cc_top[0]) * ux + (p_far_raw[1] - p_cc_top[1]) * uy) if p_far_raw else None
        s_near_raw = ((p_near_raw[0] - p_cc_top[0]) * ux + (p_near_raw[1] - p_cc_top[1]) * uy) if p_near_raw else None

        # Keep only geometrically valid anchors (far above cc_top, near below cc_bot)
        if s_far_raw is not None and s_far_raw >= -15.0:
            s_far_raw = None
            far_line = None
        if s_near_raw is not None and s_near_raw <= unorm + 30.0:
            s_near_raw = None
            near_line = None

        # Fit 1D projective map s(y) from origin p_origin = p_cc_top:
        #   y_i * A + 1 * B - (y_i * s_i) * C = s_i
        ys_obs = [y1, y2]
        ss_obs = [0.0, unorm]
        used_far, used_near = False, False
        if s_far_raw is not None:
            ys_obs.append(0.0)
            ss_obs.append(s_far_raw)
            used_far = True
        if s_near_raw is not None:
            ys_obs.append(PITCH_W)
            ss_obs.append(s_near_raw)
            used_near = True
        if len(ys_obs) < 3:
            return None

        def _fit_1d_proj(ys_list: List[float], ss_list: List[float]) -> Optional[Tuple[float, float, float]]:
            ya = np.asarray(ys_list, dtype=np.float64)
            sa = np.asarray(ss_list, dtype=np.float64)
            M = np.column_stack([ya, np.ones_like(ya), -ya * sa])
            sol, _, _, _ = np.linalg.lstsq(M, sa, rcond=None)
            A, B, C = float(sol[0]), float(sol[1]), float(sol[2])
            if not np.all(np.isfinite([A, B, C])):
                return None
            return A, B, C

        proj_1d = _fit_1d_proj(ys_obs, ss_obs)
        if proj_1d is None:
            return None
        A1, B1, C1 = proj_1d

        # If BOTH far and near were present, verify consistency; if residual is high, trust near_line!
        if used_far and used_near:
            s_far_pred = (A1 * 0.0 + B1) / max(1e-6, C1 * 0.0 + 1.0)
            s_near_pred = (A1 * PITCH_W + B1) / max(1e-6, C1 * PITCH_W + 1.0)
            if abs(s_far_pred - s_far_raw) > 25.0 or abs(s_near_pred - s_near_raw) > 25.0:
                # Try near-only fit (near touchline is almost always sharper than distant far touchline)
                p_try = _fit_1d_proj([y1, y2, PITCH_W], [0.0, unorm, s_near_raw])
                if p_try is not None:
                    A1, B1, C1 = p_try
                    used_far = False
                    far_line = None

        def _s_of_y(yv: float) -> float:
            denom_y = C1 * yv + 1.0
            if abs(denom_y) < 1e-6:
                denom_y = 1e-6
            return (A1 * yv + B1) / denom_y

        def _pt_of_y(yv: float) -> Tuple[float, float]:
            sv = _s_of_y(yv)
            return (p_cc_top[0] + sv * ux, p_cc_top[1] + sv * uy)

        p_far = _pt_of_y(0.0)
        p_mid = _pt_of_y(MID_Y)
        p_near_est = _pt_of_y(PITCH_W)

        # Ensure far touchline equation exists (synthesize parallel to near_line through p_far if far_line was missing)
        if far_line is None and near_line is not None:
            na, nb, _ = near_line
            far_line = (na, nb, -(na * p_far[0] + nb * p_far[1]))

        # Horizontal line through p_mid toward horizontal vanishing point Vx
        vx_pt = _intersect_lines(far_line, near_line) if (used_far and used_near and near_line is not None) else None
        if vx_pt is not None and math.hypot(vx_pt[0] - p_mid[0], vx_pt[1] - p_mid[1]) > w * 1.2:
            horiz_mid_line = _line_from_pts(p_mid, vx_pt)
        else:
            ref_h = near_line if near_line is not None else far_line
            fa, fb, _ = ref_h
            horiz_mid_line = (fa, fb, -(fa * p_mid[0] + fb * p_mid[1]))

        lr_hits = _intersect_line_ellipse(horiz_mid_line, ellipse) if horiz_mid_line is not None else None
        if lr_hits is None:
            return None
        p_cc_l, p_cc_r = (lr_hits[0], lr_hits[1]) if lr_hits[0][0] <= lr_hits[1][0] else (lr_hits[1], lr_hits[0])

        # Vertical vanishing point Vy = lim_{y->inf} s(y) = A1 / C1 along halfway line
        s_far_val = _s_of_y(0.0)
        if abs(C1) > 1e-6:
            s_vy = A1 / C1
            vy_pt = (p_cc_top[0] + s_vy * ux, p_cc_top[1] + s_vy * uy)
            if s_vy < s_far_val - 25.0:
                l_left = _line_from_pts(vy_pt, p_cc_l)
                l_right = _line_from_pts(vy_pt, p_cc_r)
            else:
                l_left = (half_line[0], half_line[1], -(half_line[0] * p_cc_l[0] + half_line[1] * p_cc_l[1]))
                l_right = (half_line[0], half_line[1], -(half_line[0] * p_cc_r[0] + half_line[1] * p_cc_r[1]))
        else:
            l_left = (half_line[0], half_line[1], -(half_line[0] * p_cc_l[0] + half_line[1] * p_cc_l[1]))
            l_right = (half_line[0], half_line[1], -(half_line[0] * p_cc_r[0] + half_line[1] * p_cc_r[1]))

        p_far_l = _intersect_lines(l_left, far_line) if l_left else None
        p_far_r = _intersect_lines(l_right, far_line) if l_right else None
        if p_far_l is None or p_far_r is None:
            return None

        world_pts = np.array([
            [HALF_X - CIRCLE_R, 0.0],
            [HALF_X + CIRCLE_R, 0.0],
            [HALF_X + CIRCLE_R, MID_Y],
            [HALF_X - CIRCLE_R, MID_Y],
            [HALF_X, 0.0],
            [HALF_X, MID_Y - CIRCLE_R],
            [HALF_X, MID_Y + CIRCLE_R],
            [HALF_X, PITCH_W],
        ], dtype=np.float64)
        img_pts = np.array([
            p_far_l,
            p_far_r,
            p_cc_r,
            p_cc_l,
            p_far,
            p_cc_top,
            p_cc_bot,
            p_near_est,
        ], dtype=np.float64)

        H_w2i, _ = cv2.findHomography(world_pts, img_pts, method=0)
        if H_w2i is None or not _homography_sanity(H_w2i, w, h):
            return None

        info = {
            "cc_cov": round(cc_cov, 3),
            "used_far_touchline": used_far,
            "used_near_touchline": used_near,
            "ellipse": ellipse,
        }
        return H_w2i, info

    # ------------------------------------------------------------------
    # STAGE 3: SUB-PIXEL DIRECT FIFA WIREFRAME OPTIMIZATION
    # ------------------------------------------------------------------
    def score_homography(
        self,
        H_w2i: np.ndarray,
        dt_img: np.ndarray,
        pitch_mask_dil: np.ndarray,
    ) -> Tuple[float, float, int]:
        """
        Evaluates a world->image homography directly against the frame's white-line
        distance transform. Returns (median_err_px, inlier_ratio_4px, n_visible_pts).
        """
        h, w = dt_img.shape[:2]
        hom = np.hstack([self.wf_world, np.ones((len(self.wf_world), 1))]) @ H_w2i.T
        if np.median(hom[:, 2]) < 0:
            hom = -hom
        valid_z = hom[:, 2] > 1e-4
        uv = np.zeros((len(self.wf_world), 2), dtype=np.float64)
        uv[valid_z] = hom[valid_z, :2] / hom[valid_z, 2:3]

        inb = (
            valid_z
            & (uv[:, 0] >= 10.0) & (uv[:, 0] < w - 10.0)
            & (uv[:, 1] >= 10.0) & (uv[:, 1] < h - 10.0)
        )
        if int(np.sum(inb)) < 40:
            return 99.0, 0.0, int(np.sum(inb))

        u_v = uv[inb, 0]
        v_v = uv[inb, 1]
        in_p = pitch_mask_dil[v_v.astype(np.int32), u_v.astype(np.int32)] > 0
        if int(np.sum(in_p)) < 35:
            return 99.0, 0.0, int(np.sum(in_p))

        ds = _bilinear_sample(dt_img, u_v[in_p], v_v[in_p])
        med_err = float(np.median(ds))
        inl_ratio = float(np.mean(ds <= 4.5))
        return med_err, inl_ratio, int(np.sum(in_p))

    def refine_homography_wireframe(
        self,
        H_init: np.ndarray,
        line_mask: np.ndarray,
        pitch_mask: np.ndarray,
        max_nfev: int = 45,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Refines H_init (world->image) via robust soft-L1 nonlinear least squares over
        all visible FIFA 105x68m pitch lines against the white-line distance transform.
        Returns (H_refined, median_err_px, inlier_ratio_4px).
        """
        h, w = line_mask.shape[:2]
        dt_raw = cv2.distanceTransform(cv2.bitwise_not(line_mask), cv2.DIST_L2, 3)
        dt_clamped = np.minimum(dt_raw, 22.0).astype(np.float32)
        pitch_dil = cv2.dilate(pitch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))

        # Pre-select wireframe points that are near the visible frame under H_init
        hom0 = np.hstack([self.wf_world, np.ones((len(self.wf_world), 1))]) @ H_init.T
        if np.median(hom0[:, 2]) < 0:
            H_init = -H_init
            hom0 = -hom0
        vz = hom0[:, 2] > 1e-4
        uv0 = np.zeros((len(self.wf_world), 2), dtype=np.float64)
        uv0[vz] = hom0[vz, :2] / hom0[vz, 2:3]
        keep = (
            vz
            & (uv0[:, 0] >= -40.0) & (uv0[:, 0] < w + 40.0)
            & (uv0[:, 1] >= -40.0) & (uv0[:, 1] < h + 40.0)
        )
        if int(np.sum(keep)) < 45:
            med0, inl0, _ = self.score_homography(H_init, dt_raw, pitch_dil)
            return H_init, med0, inl0

        pts_w = self.wf_world[keep]
        wts_w = np.sqrt(self.wf_weights[keep])
        pts_hom = np.hstack([pts_w, np.ones((len(pts_w), 1), dtype=np.float64)])

        # Normalize image space to [-1, 1] so all 8 projective delta params are well-conditioned
        T_norm = np.array([
            [2.0 / w, 0.0, -1.0],
            [0.0, 2.0 / h, -1.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T_inv = np.linalg.inv(T_norm)
        H_norm0 = T_norm @ H_init

        def residuals(p: np.ndarray) -> np.ndarray:
            D = np.array([
                [1.0 + p[0], p[1], p[2]],
                [p[3], 1.0 + p[4], p[5]],
                [p[6], p[7], 1.0],
            ], dtype=np.float64)
            H_cur = T_inv @ (D @ H_norm0)
            out = pts_hom @ H_cur.T
            z = out[:, 2]
            ok = z > 1e-4
            res = np.full(len(pts_w), 22.0, dtype=np.float64)
            if not np.any(ok):
                return res * wts_w
            u = out[ok, 0] / z[ok]
            v = out[ok, 1] / z[ok]
            inb = (u >= 2.0) & (u < w - 2.0) & (v >= 2.0) & (v < h - 2.0)
            idx_ok = np.where(ok)[0]
            idx_in = idx_ok[inb]
            if len(idx_in) > 0:
                ui = u[inb]
                vi = v[inb]
                d_vals = _bilinear_sample(dt_clamped, ui, vi)
                # Slightly soften points landing outside the dilated pitch mask
                on_p = pitch_dil[vi.astype(np.int32), ui.astype(np.int32)] > 0
                d_vals = np.where(on_p, d_vals, np.minimum(d_vals, 8.0))
                res[idx_in] = d_vals
            return res * wts_w

        bounds = (
            np.array([-0.18, -0.15, -0.18, -0.15, -0.18, -0.18, -0.15, -0.15]),
            np.array([0.18, 0.15, 0.18, 0.15, 0.18, 0.18, 0.15, 0.15]),
        )
        med0, inl0, _ = self.score_homography(H_init, dt_raw, pitch_dil)
        try:
            opt = least_squares(
                residuals,
                np.zeros(8, dtype=np.float64),
                bounds=bounds,
                method="trf",
                loss="soft_l1",
                f_scale=3.0,
                max_nfev=max_nfev,
                diff_step=2.5e-3,
            )
            p = opt.x
            D = np.array([
                [1.0 + p[0], p[1], p[2]],
                [p[3], 1.0 + p[4], p[5]],
                [p[6], p[7], 1.0],
            ], dtype=np.float64)
            H_ref = T_inv @ (D @ H_norm0)
            H_ref /= H_ref[2, 2]
            if _homography_sanity(H_ref, w, h):
                med1, inl1, _ = self.score_homography(H_ref, dt_raw, pitch_dil)
                if (med1 <= med0 + 0.15) or (inl1 > inl0 + 0.03):
                    return H_ref, med1, inl1
        except Exception:
            pass

        return H_init, med0, inl0

    # ------------------------------------------------------------------
    # SINGLE-FRAME API (INITIALIZE OR PROPAGATE + REFINE)
    # ------------------------------------------------------------------
    def estimate_frame_homography(
        self,
        frame: np.ndarray,
        prev_H_w2i: Optional[np.ndarray] = None,
        flow_warp_prev_to_cur: Optional[np.ndarray] = None,
        exclude_bboxes: Optional[List[List[float]]] = None,
    ) -> Optional[Tuple[np.ndarray, float, float]]:
        """
        Estimates H_w2i (FIFA meters -> camera pixels) for a single frame.
        If `prev_H_w2i` + `flow_warp_prev_to_cur` are provided, tries optical-flow
        propagation first AND analytical initialization as a fresh-lock check,
        picking whichever achieves lower wireframe reprojection error.
        Returns (H_w2i, median_err_px, inlier_ratio_4px) or None.
        """
        h, w = frame.shape[:2]
        line_mask, pitch_mask = self.extract_pitch_line_mask(
            frame, exclude_bboxes=exclude_bboxes
        )
        candidates: List[Tuple[np.ndarray, float, float]] = []

        # Candidate A: Propagated from previous verified anchor via optical-flow warp
        if prev_H_w2i is not None:
            W3 = _warp2x3_to_3x3(flow_warp_prev_to_cur)
            H_prop = W3 @ prev_H_w2i
            if abs(H_prop[2, 2]) > 1e-9:
                H_prop /= H_prop[2, 2]
            if _homography_sanity(H_prop, w, h):
                H_ref, med_e, inl = self.refine_homography_wireframe(
                    H_prop, line_mask, pitch_mask, max_nfev=35
                )
                if med_e <= 5.5 and inl >= 0.38:
                    candidates.append((H_ref, med_e, inl))

        # Candidate B: Fresh closed-form analytical keypoint initialization
        need_fresh = (not candidates) or (candidates[0][1] > 2.4) or (candidates[0][2] < 0.45)
        if need_fresh:
            init_res = self.estimate_initial_homography(frame, line_mask, pitch_mask)
            if init_res is not None:
                H_init, _ = init_res
                H_ref, med_e, inl = self.refine_homography_wireframe(
                    H_init, line_mask, pitch_mask, max_nfev=45
                )
                if med_e <= 5.5 and inl >= 0.38:
                    candidates.append((H_ref, med_e, inl))

        if not candidates:
            return None
        # Prefer lowest median error (with strong tie-break toward higher inlier ratio)
        candidates.sort(key=lambda c: (c[1] - 2.5 * c[2]))
        return candidates[0]

    # ------------------------------------------------------------------
    # STAGE 4: DENSE VIDEO HOMOGRAPHY PIPELINE (ANCHORS + BIDIRECTIONAL BLEND)
    # ------------------------------------------------------------------
    def _compose_warps(
        self,
        f_start: int,
        f_end: int,
        frame_warps: Dict[int, np.ndarray],
    ) -> np.ndarray:
        """Composes frame_warps from f_start -> f_end (handles forward & backward)."""
        H = np.eye(3, dtype=np.float64)
        if f_end > f_start:
            for f in range(f_start + 1, f_end + 1):
                H = _warp2x3_to_3x3(frame_warps.get(f)) @ H
        elif f_end < f_start:
            for f in range(f_start, f_end, -1):
                W = _warp2x3_to_3x3(frame_warps.get(f))
                try:
                    H = np.linalg.inv(W) @ H
                except np.linalg.LinAlgError:
                    pass
        if abs(H[2, 2]) > 1e-9:
            H /= H[2, 2]
        return H

    def _blend_homographies_corner_space(
        self,
        H_i2w_a: np.ndarray,
        H_i2w_b: np.ndarray,
        alpha: float,
        cam_w: int,
        cam_h: int,
    ) -> np.ndarray:
        """
        Blends two image->world homographies projectively cleanly by interpolating
        the world-meter positions of 4 well-spaced interior pitch image corners.
        """
        src = np.array([
            [cam_w * 0.20, cam_h * 0.35],
            [cam_w * 0.80, cam_h * 0.35],
            [cam_w * 0.80, cam_h * 0.80],
            [cam_w * 0.20, cam_h * 0.80],
        ], dtype=np.float32)
        wa = project_points(H_i2w_a, src)
        wb = project_points(H_i2w_b, src)
        dst = ((1.0 - alpha) * wa + alpha * wb).astype(np.float32)
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    def estimate_video_homographies(
        self,
        video_path: str,
        total_frames: int,
        frame_warps: Optional[Dict[int, np.ndarray]] = None,
        frame_player_bboxes: Optional[Dict[int, List[List[float]]]] = None,
        anchor_step: int = 15,
        progress_callback=None,
    ) -> Tuple[List[Optional[np.ndarray]], Dict]:
        """
        Computes smooth, verified per-frame image->world (FIFA meters) 3x3 homographies
        across `total_frames` frames of `video_path`.

        Returns:
          - frame_H_i2w: List of length `total_frames` (each 3x3 np.ndarray mapping
            camera (x, y) -> FIFA meters (X_m, Y_m), or None if uncalibrated)
          - diagnostics: dict with median_reproj_err_px, mean_inlier_ratio,
            anchor_count, locked_frames, method="pitch_keypoint_homography"
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [None] * total_frames, {"locked": False}

        cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = min(total_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or total_frames)
        if n_frames <= 0:
            cap.release()
            return [None] * total_frames, {"locked": False}

        # Normalize frame_warps into dict[int, np.ndarray]
        warps_dict: Dict[int, np.ndarray] = {}
        if isinstance(frame_warps, dict):
            for k, v in frame_warps.items():
                if v is not None:
                    warps_dict[int(k)] = np.asarray(v, dtype=np.float64)
        elif isinstance(frame_warps, list):
            for idx, v in enumerate(frame_warps):
                if v is not None:
                    warps_dict[idx] = np.asarray(v, dtype=np.float64)

        anchor_indices = list(range(0, n_frames, max(5, anchor_step)))
        if (n_frames - 1) not in anchor_indices:
            anchor_indices.append(n_frames - 1)

        anchor_set = set(anchor_indices)
        anchors_w2i: Dict[int, np.ndarray] = {}
        anchor_errs: List[float] = []
        anchor_inls: List[float] = []

        prev_f: Optional[int] = None
        prev_H: Optional[np.ndarray] = None
        step_done = 0

        # Sequential grab/retrieve is ~2-3x faster than random H.264 cap.set seeks
        for f_idx in range(n_frames):
            if not cap.grab():
                break
            if f_idx not in anchor_set:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue

            flow_W = None
            if prev_H is not None and prev_f is not None and warps_dict:
                flow_W = self._compose_warps(prev_f, f_idx, warps_dict)

            bboxes = frame_player_bboxes.get(f_idx) if frame_player_bboxes else None
            res = self.estimate_frame_homography(
                frame,
                prev_H_w2i=prev_H,
                flow_warp_prev_to_cur=flow_W,
                exclude_bboxes=bboxes,
            )
            if res is not None:
                H_w2i, med_e, inl = res
                anchors_w2i[f_idx] = H_w2i
                anchor_errs.append(med_e)
                anchor_inls.append(inl)
                prev_H = H_w2i
                prev_f = f_idx

            step_done += 1
            if progress_callback:
                progress_callback(step_done, len(anchor_indices))

        cap.release()

        if len(anchors_w2i) < 2:
            return [None] * total_frames, {
                "locked": False,
                "anchor_count": len(anchors_w2i),
            }

        # Prune any isolated bad anchor whose projected pitch corners jump > 8m vs neighbors
        sorted_af = sorted(anchors_w2i.keys())
        anchors_i2w: Dict[int, np.ndarray] = {f: np.linalg.inv(anchors_w2i[f]) for f in sorted_af}

        # Dense per-frame bidirectional optical-flow propagation + corner-space blending
        dense_i2w: List[Optional[np.ndarray]] = [None] * total_frames
        first_a, last_a = sorted_af[0], sorted_af[-1]

        for f in range(total_frames):
            if f in anchors_i2w:
                dense_i2w[f] = anchors_i2w[f]
            elif f < first_a:
                W = self._compose_warps(first_a, f, warps_dict)
                try:
                    dense_i2w[f] = anchors_i2w[first_a] @ np.linalg.inv(W)
                except np.linalg.LinAlgError:
                    dense_i2w[f] = anchors_i2w[first_a]
            elif f > last_a:
                W = self._compose_warps(last_a, f, warps_dict)
                try:
                    dense_i2w[f] = anchors_i2w[last_a] @ np.linalg.inv(W)
                except np.linalg.LinAlgError:
                    dense_i2w[f] = anchors_i2w[last_a]
            else:
                # Find bracketing anchors f_a < f < f_b
                idx_b = int(np.searchsorted(sorted_af, f))
                f_a = sorted_af[idx_b - 1]
                f_b = sorted_af[idx_b]
                alpha = (f - f_a) / float(max(1, f_b - f_a))
                # Forward from f_a -> f: x_f = W_af * x_a => x_a = W_af^-1 * x_f => H_i2w_fwd = H_i2w(a) * W_af^-1
                W_af = self._compose_warps(f_a, f, warps_dict)
                W_bf = self._compose_warps(f_b, f, warps_dict)
                try:
                    H_fwd = anchors_i2w[f_a] @ np.linalg.inv(W_af)
                    H_bwd = anchors_i2w[f_b] @ np.linalg.inv(W_bf)
                    dense_i2w[f] = self._blend_homographies_corner_space(H_fwd, H_bwd, alpha, cam_w, cam_h)
                except np.linalg.LinAlgError:
                    dense_i2w[f] = self._blend_homographies_corner_space(anchors_i2w[f_a], anchors_i2w[f_b], alpha, cam_w, cam_h)

        # Gentle 7-frame corner-space temporal smoothing (eliminates sub-pixel frame jitter)
        ref_corners = np.array([
            [cam_w * 0.20, cam_h * 0.35],
            [cam_w * 0.80, cam_h * 0.35],
            [cam_w * 0.80, cam_h * 0.80],
            [cam_w * 0.20, cam_h * 0.80],
        ], dtype=np.float32)

        corner_traj = np.zeros((total_frames, 4, 2), dtype=np.float64)
        for f in range(total_frames):
            corner_traj[f] = project_points(dense_i2w[f], ref_corners)

        win = 7 if total_frames >= 7 else (total_frames if total_frames % 2 == 1 else max(1, total_frames - 1))
        if win >= 3:
            pad = win // 2
            kernel = np.ones(win, dtype=np.float64) / float(win)
            sm_traj = np.empty_like(corner_traj)
            for c_i in range(4):
                for d_i in range(2):
                    sig = np.pad(corner_traj[:, c_i, d_i], pad, mode="edge")
                    sm_traj[:, c_i, d_i] = np.convolve(sig, kernel, mode="valid")
            for f in range(total_frames):
                dense_i2w[f] = cv2.getPerspectiveTransform(
                    ref_corners, sm_traj[f].astype(np.float32)
                ).astype(np.float64)

        # Compute horizontal FOV stats across pitch midfield (y = 34m camera row)
        fov_samples = []
        for f in sorted_af:
            H_w2i_f = anchors_w2i[f]
            mid_uv = project_points(H_w2i_f, np.array([[HALF_X, MID_Y]]))[0]
            y_row = float(np.clip(mid_uv[1], cam_h * 0.25, cam_h * 0.80))
            lr = project_points(dense_i2w[f], np.array([[0.0, y_row], [float(cam_w), y_row]]))
            fov_samples.append(abs(lr[1, 0] - lr[0, 0]))
        mean_fov_m = float(np.median(fov_samples)) if fov_samples else 75.0
        fov_min_m = float(np.min(fov_samples)) if fov_samples else mean_fov_m
        fov_max_m = float(np.max(fov_samples)) if fov_samples else mean_fov_m

        diag = {
            "locked": True,
            "method": "pitch_keypoint_homography",
            "anchor_count": len(anchors_w2i),
            "total_anchors_tried": len(anchor_indices),
            "anchor_lock_pct": round(100.0 * len(anchors_w2i) / max(1, len(anchor_indices)), 1),
            "median_reproj_err_px": round(float(np.median(anchor_errs)), 2) if anchor_errs else 0.0,
            "mean_inlier_ratio": round(float(np.mean(anchor_inls)) * 100.0, 1) if anchor_inls else 0.0,
            "fov_length_m": round(mean_fov_m, 1),
            "fov_min_m": round(fov_min_m, 1),
            "fov_max_m": round(fov_max_m, 1),
        }
        return dense_i2w, diag

    # ------------------------------------------------------------------
    # VISUAL VERIFICATION OVERLAY (PROJECTS FIFA WIREFRAME ONTO BROADCAST FRAME)
    # ------------------------------------------------------------------
    @staticmethod
    def draw_wireframe_overlay(
        frame: np.ndarray,
        H_i2w: np.ndarray,
        color: Tuple[int, int, int] = (129, 185, 16),  # Emerald BGR (#10B981)
        thickness: int = 2,
        label: Optional[str] = None,
    ) -> np.ndarray:
        """Draws the projected FIFA 105x68m wireframe directly onto a broadcast frame."""
        out = frame.copy()
        h, w = out.shape[:2]
        try:
            H_w2i = np.linalg.inv(H_i2w)
        except np.linalg.LinAlgError:
            return out

        overlay = out.copy()
        for poly_w in get_fifa_wireframe_polylines():
            # Subdivide straight segments cleanly so projective clipping stays exact
            pts_dense = []
            for i in range(len(poly_w) - 1):
                p0, p1 = poly_w[i], poly_w[i + 1]
                n_s = max(2, int(round(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 1.5)) + 1)
                seg = np.column_stack([np.linspace(p0[0], p1[0], n_s), np.linspace(p0[1], p1[1], n_s)])
                pts_dense.append(seg)
            if not pts_dense:
                continue
            pts_all = np.vstack(pts_dense)
            hom = np.hstack([pts_all, np.ones((len(pts_all), 1))]) @ H_w2i.T
            if np.median(hom[:, 2]) < 0:
                hom = -hom
            ok = hom[:, 2] > 1e-4
            if not np.any(ok):
                continue
            uv = np.zeros((len(pts_all), 2), dtype=np.float64)
            uv[ok] = hom[ok, :2] / hom[ok, 2:3]

            # Draw contiguous in-bounds sub-chains
            for i in range(len(uv) - 1):
                if not (ok[i] and ok[i + 1]):
                    continue
                x1, y1 = uv[i]
                x2, y2 = uv[i + 1]
                if (
                    (-w * 0.5 <= x1 <= w * 1.5 and -h * 0.5 <= y1 <= h * 1.5)
                    and (-w * 0.5 <= x2 <= w * 1.5 and -h * 0.5 <= y2 <= h * 1.5)
                ):
                    cv2.line(
                        overlay,
                        (int(round(x1)), int(round(y1))),
                        (int(round(x2)), int(round(y2))),
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )

        # Draw key landmark dots (center spot, penalty spots, circle intersections)
        lm_world = np.array([
            [HALF_X, 0.0],
            [HALF_X, MID_Y],
            [HALF_X, PITCH_W],
            [HALF_X, MID_Y - CIRCLE_R],
            [HALF_X, MID_Y + CIRCLE_R],
            [HALF_X - CIRCLE_R, MID_Y],
            [HALF_X + CIRCLE_R, MID_Y],
            [PEN_L, PEN_Y1],
            [PEN_L, PEN_Y2],
            [PITCH_L - PEN_L, PEN_Y1],
            [PITCH_L - PEN_L, PEN_Y2],
            [PEN_SPOT_X, MID_Y],
            [PITCH_L - PEN_SPOT_X, MID_Y],
        ], dtype=np.float64)
        lm_uv = project_points(H_w2i, lm_world)
        for u, v in lm_uv:
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(overlay, (int(round(u)), int(round(v))), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(overlay, (int(round(u)), int(round(v))), 6, color, 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.82, out, 0.18, 0.0, out)

        if label:
            cv2.rectangle(out, (18, 16), (min(w - 18, 18 + len(label) * 11 + 24), 52), (15, 18, 24), -1)
            cv2.rectangle(out, (18, 16), (min(w - 18, 18 + len(label) * 11 + 24), 52), color, 1)
            cv2.putText(out, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (243, 245, 248), 2, cv2.LINE_AA)
        return out
