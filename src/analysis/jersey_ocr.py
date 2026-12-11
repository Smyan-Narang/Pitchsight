"""
Phase 5.2: Multi-Frame Broadcast Jersey-Number OCR & Temporal Voting Engine.

Links anonymous per-clip tracker IDs (#1..#22) to real matchday squad numbers
(1..99) directly from wide broadcast footage using PARSeq (ECCV 2022 Scene Text
Recognition backbone, standard in SoccerNet Jersey Number Recognition):

  1. Local-Turf Torso-Trunk Centering:
     Estimates local turf color in CIE Lab directly beside each player bbox and
     locates the dense vertical torso column peak — cleanly stripping outstretched
     arms, adjacent grass, shorts, and head from every back crop.

  2. Sharpness & Contrast-Guided Multi-Frame Sampling:
     Scans non-overlapping frames across the full clip per player, ranking torso
     crops by pixel height, Laplacian sharpness, and internal bimodal back-number
     contrast, then selects temporally spaced top-K crops.

  3. Batched PARSeq Scene-Text Recognition (2 tight back views per crop):
     Runs batched PyTorch PARSeq (`32x128`) on tight-back and mid-back crops,
     strictly accepting pure 1-2 digit squad numbers (1..99) with high minimum
     per-character confidence (automatically rejecting sponsor logos & letters).

  4. Quality-Weighted Temporal Voting & Per-Team Hungarian Uniqueness:
     Aggregates votes across independent frames weighted by confidence, multi-view
     consensus, and crop height, enforces strict confidence & dominance gates, and
     solves team-level unique squad-number assignment via `linear_sum_assignment`.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
import sys
import types
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

try:
    import torch
    from torchvision import transforms as T
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    T = None  # type: ignore
    HAS_TORCH = False


_PURE_DIGITS_RE = re.compile(r"^\d{1,2}$")


def _ensure_nltk_shim() -> None:
    """Allows loading baudm/parseq via torch.hub even if optional `nltk` is absent."""
    if "nltk" in sys.modules:
        return
    try:
        import nltk  # noqa: F401
    except ImportError:
        stub = types.ModuleType("nltk")
        stub.edit_distance = lambda a, b: 0  # only imported by training base class
        sys.modules["nltk"] = stub


def _parse_squad_number(
    raw_text: str,
    is_gk: bool = False,
    min_char_conf: float = 0.0,
    crop_contrast: float = 0.0,
) -> Optional[int]:
    """
    Strictly accepts pure 1- or 2-digit football squad numbers (1..99).
    Rejects strings with letters (e.g. front-of-shirt sponsor logos like 'flatex', 'REWE').
    Special exception: classic serifed goalkeeper '#1' occasionally reads as single 'I'
    at very high confidence (>= 0.92) AND high internal back contrast (>= 110) on GK tracks only.
    """
    cleaned = raw_text.strip()
    if is_gk and cleaned == "I" and min_char_conf >= 0.92 and crop_contrast >= 110.0:
        return 1
    if not _PURE_DIGITS_RE.match(cleaned):
        return None
    if len(cleaned) == 2 and cleaned[0] == "0":
        return None
    val = int(cleaned)
    return val if 1 <= val <= 99 else None


class JerseyNumberRecognizer:
    """
    Broadcast-grade multi-frame jersey-number recognizer powered by PARSeq,
    torso-trunk centering, temporal voting, and per-team Hungarian uniqueness.
    """

    def __init__(
        self,
        variant: str = "parseq",
        min_bbox_h: float = 42.0,
        max_crops_per_player: int = 24,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        self.variant = variant
        self.min_bbox_h = float(min_bbox_h)
        self.max_crops_per_player = int(max_crops_per_player)
        self.batch_size = max(1, int(batch_size))
        self.model = None
        self.transform = None
        self.device = "cpu"

        if HAS_TORCH:
            if device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = device
            try:
                _ensure_nltk_shim()
                self.model = torch.hub.load(
                    "baudm/parseq",
                    self.variant,
                    pretrained=True,
                    trust_repo=True,
                    verbose=False,
                ).eval().to(self.device)
                img_size = tuple(self.model.hparams.img_size)  # (32, 128)
                self.transform = T.Compose([
                    T.Resize(img_size, T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(0.5, 0.5),
                ])
            except Exception:
                self.model = None
                self.transform = None

    @property
    def available(self) -> bool:
        return self.model is not None and self.transform is not None

    # ------------------------------------------------------------------
    # TORSO-TRUNK CENTERING (ELIMINATES OUTSTRETCHED ARMS & GRASS)
    # ------------------------------------------------------------------
    @staticmethod
    def crop_torso_trunk(
        frame: np.ndarray,
        bbox: List[float],
        y_start_frac: float = 0.16,
        y_end_frac: float = 0.52,
    ) -> np.ndarray:
        """
        Locates the dense vertical torso trunk inside `bbox` using local CIE Lab
        turf contrast so outstretched arms and side grass are cleanly stripped.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        ty1 = max(0, int(round(y1 + y_start_frac * bh)))
        ty2 = min(fh, int(round(y1 + y_end_frac * bh)))
        tx1 = max(0, int(round(x1)))
        tx2 = min(fw, int(round(x2)))
        band = frame[ty1:ty2, tx1:tx2]
        if band.size == 0 or band.shape[0] < 8 or band.shape[1] < 8:
            return band

        # Sample local turf directly left/right of player bbox in CIE Lab
        gx1 = max(0, tx1 - 12)
        gx2 = min(fw, tx2 + 12)
        left_b = frame[ty1:ty2, gx1:tx1]
        right_b = frame[ty1:ty2, tx2:gx2]
        borders = [b for b in (left_b, right_b) if b.size > 0]
        if borders:
            border_cat = np.hstack(borders)
            b_lab = cv2.cvtColor(border_cat, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
            turf_lab = np.median(b_lab, axis=0)
            band_lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB).astype(np.float32)
            fg = np.linalg.norm(band_lab - turf_lab, axis=2) > 18.0
        else:
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
            fg = ~((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 58) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] < 165))

        col_fill = fg.mean(axis=0)
        win = max(5, int(round(bh * 0.27)))
        if win >= len(col_fill):
            return band

        # Tall trunk columns (>= 42% vertical occupancy) reject thin horizontal arms
        trunk_score = np.where(col_fill >= 0.42, col_fill, 0.0)
        if float(trunk_score.sum()) < 1.0:
            trunk_score = col_fill
        conv = np.convolve(trunk_score, np.ones(win, dtype=np.float64) / float(win), mode="valid")
        best_x0 = int(np.argmax(conv))
        pad_x = max(1, int(round(win * 0.14)))
        cx1 = max(0, best_x0 - pad_x)
        cx2 = min(band.shape[1], best_x0 + win + pad_x)
        return band[:, cx1:cx2]

    @staticmethod
    def _score_torso_crop(crop_bgr: np.ndarray, bbox_h: float) -> float:
        """Ranks candidate torso crops by height, Laplacian sharpness, and back contrast."""
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 10 or crop_bgr.shape[1] < 8:
            return 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        core = gray[
            int(h * 0.12):max(int(h * 0.88), int(h * 0.12) + 4),
            int(w * 0.12):max(int(w * 0.88), int(w * 0.12) + 4),
        ]
        if core.size < 16:
            return 0.0
        lap_var = float(cv2.Laplacian(core, cv2.CV_64F).var())
        contrast = float(np.percentile(core, 92) - np.percentile(core, 8))
        if contrast < 20.0:
            return 0.0
        return float(bbox_h * math.sqrt(max(1.0, lap_var)) * min(2.0, contrast / 70.0))

    @staticmethod
    def _enhance_rgb(crop_bgr: np.ndarray) -> np.ndarray:
        """Mild unsharp + RGB conversion preserving natural stroke contrast for PARSeq."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        # Upscale small crops slightly before mild unsharp so strokes stay clean
        h, w = rgb.shape[:2]
        if h < 40:
            sc = 48.0 / max(1.0, float(h))
            rgb = cv2.resize(rgb, (max(12, int(round(w * sc))), 48), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(rgb, (0, 0), 0.9)
        return cv2.addWeighted(rgb, 1.30, blur, -0.30, 0)

    def _infer_batch(self, rgb_list: List[np.ndarray]) -> List[Tuple[str, float, float]]:
        """
        Runs batched PARSeq inference.
        Returns list of (raw_label, mean_char_conf, min_char_conf).
        """
        if not self.available or not rgb_list:
            return []
        results: List[Tuple[str, float, float]] = []
        with torch.no_grad():
            for i in range(0, len(rgb_list), self.batch_size):
                chunk = rgb_list[i:i + self.batch_size]
                tensors = [self.transform(Image.fromarray(im)) for im in chunk]
                batch = torch.stack(tensors).to(self.device)
                probs = self.model(batch).softmax(-1)
                labels, confs = self.model.tokenizer.decode(probs)
                for lbl, c_t in zip(labels, confs):
                    c_arr = c_t.detach().cpu().numpy()
                    # Last entry in PARSeq decode is EOS token; character probs precede it
                    ch_probs = c_arr[:-1] if len(c_arr) > 1 else c_arr
                    mean_c = float(np.mean(ch_probs)) if len(ch_probs) else 0.0
                    min_c = float(np.min(ch_probs)) if len(ch_probs) else 0.0
                    results.append((str(lbl), mean_c, min_c))
        return results

    # ------------------------------------------------------------------
    # FULL-CLIP MULTI-FRAME RECOGNITION & TEAM-UNIQUE ASSIGNMENT
    # ------------------------------------------------------------------
    def recognize_players_in_video(
        self,
        video_path: str,
        player_tracks: Dict[int, Dict[int, List[float]]],
        player_teams: Dict[int, int],
        goalkeeper_ids: Optional[Set[int]] = None,
        sample_stride: int = 4,
        progress_callback=None,
    ) -> Tuple[Dict[int, int], Dict[int, Dict]]:
        """
        Recognizes matchday squad jersey numbers across an entire video clip.

        Returns:
          (confirmed_jerseys: Dict[pid -> jersey_int],
           details: Dict[pid -> {jersey, confidence, max_confidence, frames_agreed,
                                 crops_evaluated, best_frame, status}])
        """
        if not self.available or not player_tracks:
            return {}, {}

        gk_set = set(goalkeeper_ids or ())

        # 1. Build per-frame lookup to reject overlapping / occluded players
        frame_all_bbs: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
        for pid, fmap in player_tracks.items():
            for fi, bb in fmap.items():
                frame_all_bbs[int(fi)].append((pid, bb))

        # 2. Gather clean non-overlapping candidate frames per player
        frame_to_tasks: Dict[int, List[Tuple[int, List[float], float]]] = defaultdict(list)
        needed_frames: Set[int] = set()

        for pid, fmap in player_tracks.items():
            frames_sorted = sorted(fmap.keys())
            for fi in frames_sorted[::max(1, sample_stride)]:
                bb = fmap[fi]
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                if bh < self.min_bbox_h or bw < 14.0:
                    continue
                area = bw * bh
                overlapped = False
                for opid, ob in frame_all_bbs.get(int(fi), []):
                    if opid == pid:
                        continue
                    ix1, iy1 = max(bb[0], ob[0]), max(bb[1], ob[1])
                    ix2, iy2 = min(bb[2], ob[2]), min(bb[3], ob[3])
                    if ix2 > ix1 and iy2 > iy1:
                        if ((ix2 - ix1) * (iy2 - iy1)) > 0.12 * area:
                            overlapped = True
                            break
                if not overlapped:
                    frame_to_tasks[int(fi)].append((pid, bb, bh))
                    needed_frames.add(int(fi))

        if not needed_frames:
            return {}, {}

        # 3. Single sequential video pass: extract & score centered torso-trunk crops
        scored_crops: Dict[int, List[Tuple[float, int, float, np.ndarray, np.ndarray]]] = defaultdict(list)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}, {}
        max_f = max(needed_frames)
        for fi in range(max_f + 1):
            if not cap.grab():
                break
            tasks = frame_to_tasks.get(fi)
            if not tasks:
                continue
            ok, fr = cap.retrieve()
            if not ok or fr is None:
                continue
            for pid, bb, bh in tasks:
                # View 1: tight upper-back number window (17%..50% height)
                v_tight = self.crop_torso_trunk(fr, bb, y_start_frac=0.17, y_end_frac=0.50)
                sc = self._score_torso_crop(v_tight, bh)
                if sc <= 0.0:
                    continue
                # View 2: mid-back window (13%..55% height, catches leaning backs)
                v_mid = self.crop_torso_trunk(fr, bb, y_start_frac=0.13, y_end_frac=0.55)
                if v_mid.size == 0:
                    v_mid = v_tight
                scored_crops[pid].append((sc, fi, bh, v_tight.copy(), v_mid.copy()))
        cap.release()

        # 4. Select top-K temporally spaced crops per player and run ONE global batched PARSeq pass!
        all_pids = sorted(player_tracks.keys())
        batch_rgbs: List[np.ndarray] = []
        # Each entry tracks (pid, frame_idx, bh, view_idx)
        batch_meta: List[Tuple[int, int, float, int]] = []
        crops_evaluated: Dict[int, int] = defaultdict(int)

        for pid in all_pids:
            pool = sorted(scored_crops.get(pid, []), key=lambda x: x[0], reverse=True)
            selected = []
            for item in pool:
                if all(abs(item[1] - s[1]) >= 5 for s in selected):
                    selected.append(item)
                if len(selected) >= self.max_crops_per_player:
                    break
            if len(selected) < min(12, len(pool)):
                for item in pool:
                    if item in selected:
                        continue
                    if all(abs(item[1] - s[1]) >= 3 for s in selected):
                        selected.append(item)
                    if len(selected) >= self.max_crops_per_player:
                        break

            for _sc, fi, bh, v_tight, v_mid in selected:
                crops_evaluated[pid] += 1
                gray_t = cv2.cvtColor(v_tight, cv2.COLOR_BGR2GRAY)
                c_ctr = float(np.percentile(gray_t, 94) - np.percentile(gray_t, 6)) if gray_t.size else 0.0
                batch_rgbs.append(self._enhance_rgb(v_tight))
                batch_meta.append((pid, fi, bh, 0, c_ctr))
                batch_rgbs.append(self._enhance_rgb(v_mid))
                batch_meta.append((pid, fi, bh, 1, c_ctr))

        if not batch_rgbs:
            return {}, {}

        raw_preds = self._infer_batch(batch_rgbs)

        # Group paired views per (pid, frame_idx)
        frame_view_votes: Dict[Tuple[int, int], List[Tuple[int, float, float, float]]] = defaultdict(list)
        for (pid, fi, bh, _vidx, c_ctr), (lbl, mean_c, min_c) in zip(batch_meta, raw_preds):
            is_gk = pid in gk_set
            num = _parse_squad_number(lbl, is_gk=is_gk, min_char_conf=min_c, crop_contrast=c_ctr)
            if num is None:
                continue
            # Require crisp per-character certainty (prevents blurry 23->25 confusion!)
            min_req = 0.68 if num >= 10 else 0.78
            if min_c < min_req or mean_c < (min_req + 0.05):
                continue
            frame_view_votes[(pid, fi)].append((num, mean_c, min_c, bh))

        # 5. Aggregate temporal quality-weighted votes per player
        vote_weights: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        vote_frames: Dict[int, Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))
        vote_mv_frames: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        vote_confs: Dict[int, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        best_frame_for: Dict[Tuple[int, int], Tuple[float, int]] = {}

        for (pid, fi), entries in frame_view_votes.items():
            # Merge views for this frame
            per_num: Dict[int, List[Tuple[float, float, float]]] = defaultdict(list)
            for num, mc, minc, bh in entries:
                per_num[num].append((mc, minc, bh))
            # Pick highest-support number on this frame
            best_num, vals = max(per_num.items(), key=lambda kv: (len(kv[1]) * 0.35 + sum(x[0] for x in kv[1])))
            n_views = len(vals)
            best_mc = max(x[0] for x in vals)
            best_minc = max(x[1] for x in vals)
            bh = vals[0][2]

            # Strong reward when BOTH tight-back and mid-back views agree on the exact same number
            mv_bonus = 1.45 if n_views >= 2 else 0.85
            size_w = min(1.5, max(0.55, bh / 72.0))
            w_vote = (best_mc * best_minc) * size_w * mv_bonus
            vote_weights[pid][best_num] += w_vote
            vote_frames[pid][best_num].add(fi)
            if n_views >= 2:
                vote_mv_frames[pid][best_num] += 1
            vote_confs[pid][best_num].append(best_mc)
            key = (pid, best_num)
            if key not in best_frame_for or w_vote > best_frame_for[key][0]:
                best_frame_for[key] = (w_vote, fi)

        if progress_callback:
            progress_callback(len(all_pids), len(all_pids))

        # 6. Strict Confidence Gating + Per-Team Hungarian Uniqueness Assignment
        confirmed: Dict[int, int] = {}
        details: Dict[int, Dict] = {}

        for tid in (0, 1):
            t_pids = [pid for pid in all_pids if player_teams.get(pid) == tid]
            viable: Dict[int, Dict[int, float]] = {}

            for pid in t_pids:
                vw = vote_weights.get(pid, {})
                if not vw:
                    continue
                total_w = sum(vw.values())
                is_gk = pid in gk_set

                cand_scores: Dict[int, float] = {}
                for num, w_sum in vw.items():
                    n_frs = len(vote_frames[pid][num])
                    n_mv = int(vote_mv_frames[pid][num])
                    confs = vote_confs[pid][num]
                    max_c = max(confs)
                    mean_c = float(np.mean(confs))
                    dom = w_sum / max(1e-6, total_w)

                    if num >= 10:
                        # Require multi-view agreement on >=1 frame (eliminates sleeve-edge artifacts!)
                        ok = (
                            (n_frs >= 2 and n_mv >= 1 and max_c >= 0.84 and mean_c >= 0.78 and dom >= 0.35 and w_sum >= 1.50)
                            or (n_frs >= 4 and max_c >= 0.90 and mean_c >= 0.85 and dom >= 0.45 and w_sum >= 2.80)
                        )
                    else:
                        if is_gk and num == 1:
                            ok = (n_frs >= 2 and mean_c >= 0.94 and max_c >= 0.95 and dom >= 0.50)
                        else:
                            ok = (
                                (n_frs >= 3 and n_mv >= 1 and max_c >= 0.86 and mean_c >= 0.82 and dom >= 0.45 and w_sum >= 2.20)
                                or (n_frs >= 2 and n_mv >= 2 and max_c >= 0.90 and mean_c >= 0.87 and dom >= 0.55 and w_sum >= 2.00)
                            )
                    if ok:
                        cand_scores[num] = w_sum

                if cand_scores:
                    viable[pid] = cand_scores

            if not viable:
                continue

            v_pids = sorted(viable.keys())
            all_nums = sorted({num for cs in viable.values() for num in cs.keys()})
            cost = np.full((len(v_pids), len(all_nums)), 1e6, dtype=np.float64)
            for ri, pid in enumerate(v_pids):
                for ci, num in enumerate(all_nums):
                    if num in viable[pid]:
                        cost[ri, ci] = -viable[pid][num]

            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, ci in zip(row_ind, col_ind):
                if cost[ri, ci] < 0.0:
                    confirmed[v_pids[ri]] = int(all_nums[ci])

        # Build full diagnostic dictionary for UI transparency & auditing
        for pid in all_pids:
            if pid in confirmed:
                num = confirmed[pid]
                confs = vote_confs[pid][num]
                details[pid] = {
                    "jersey": int(num),
                    "confidence": round(float(np.mean(confs)), 3),
                    "max_confidence": round(float(max(confs)), 3),
                    "frames_agreed": len(vote_frames[pid][num]),
                    "crops_evaluated": int(crops_evaluated.get(pid, 0)),
                    "best_frame": int(best_frame_for.get((pid, num), (0.0, 0))[1]),
                    "status": "confirmed",
                }
            else:
                vw = vote_weights.get(pid, {})
                top_cand = max(vw.items(), key=lambda kv: kv[1])[0] if vw else None
                details[pid] = {
                    "jersey": None,
                    "top_unconfirmed": int(top_cand) if top_cand is not None else None,
                    "confidence": round(float(max(vote_confs[pid][top_cand])), 3) if top_cand is not None else 0.0,
                    "frames_agreed": len(vote_frames[pid][top_cand]) if top_cand is not None else 0,
                    "crops_evaluated": int(crops_evaluated.get(pid, 0)),
                    "best_frame": int(best_frame_for.get((pid, top_cand), (0.0, 0))[1]) if top_cand is not None else None,
                    "status": "unverified",
                }

        return confirmed, details

    # ------------------------------------------------------------------
    # OBSIDIAN VERIFICATION CONTACT SHEET (VISUAL AUDIT OF CONFIRMED JERSEYS)
    # ------------------------------------------------------------------
    @staticmethod
    def render_verification_sheet(
        video_path: str,
        player_tracks: Dict[int, Dict[int, List[float]]],
        player_teams: Dict[int, int],
        details: Dict[int, Dict],
        match_title: str = "Match Jersey OCR Verification",
    ) -> Optional[np.ndarray]:
        """Renders a sleek Obsidian-themed visual verification grid of all confirmed jersey numbers."""
        confirmed_pids = sorted(
            [pid for pid, d in details.items() if d.get("status") == "confirmed" and d.get("jersey") is not None],
            key=lambda pid: (player_teams.get(pid, 0), int(details[pid]["jersey"])),
        )
        if not confirmed_pids:
            return None

        needed = {int(details[pid]["best_frame"]) for pid in confirmed_pids}
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fr_map: Dict[int, np.ndarray] = {}
        max_f = max(needed)
        for fi in range(max_f + 1):
            if not cap.grab():
                break
            if fi in needed:
                ok, fr = cap.retrieve()
                if ok and fr is not None:
                    fr_map[fi] = fr
        cap.release()

        n = len(confirmed_pids)
        cols = min(4, n) if n <= 4 else min(4, int(math.ceil(n / 2.0)))
        rows = int(math.ceil(n / float(max(1, cols))))
        card_w, card_h = 232, 246
        pad_x, pad_top, pad_bot, gap = 24, 78, 24, 16
        grid_w = cols * card_w + max(0, cols - 1) * gap
        W = max(680, pad_x * 2 + grid_w)
        H = pad_top + rows * card_h + max(0, rows - 1) * gap + pad_bot

        # OpenCV Hershey fonts are ASCII-only: sanitize Unicode punctuation cleanly
        clean_title = (
            str(match_title)
            .replace("\u2014", "-")
            .replace("\u2013", "-")
            .replace("\u00b7", "|")
            .encode("ascii", "ignore")
            .decode("ascii")
            .strip()
        )
        noun = "squad number" if n == 1 else "squad numbers"

        canvas = np.full((H, W, 3), (15, 11, 9), dtype=np.uint8)  # #090B0F BGR
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            canvas,
            "MULTI-FRAME JERSEY-NUMBER OCR VERIFICATION  |  PARSEQ VIT-S",
            (pad_x, 28),
            font,
            0.44,
            (129, 185, 16),  # #10B981 BGR
            1,
            cv2.LINE_AA,
        )
        hdr_txt = f"{clean_title}  ({n} {noun} verified)"
        hdr_scale = 0.62
        while hdr_scale > 0.42:
            (hw, _), _ = cv2.getTextSize(hdr_txt, font, hdr_scale, 2)
            if hw <= (W - pad_x * 2):
                break
            hdr_scale -= 0.04
        cv2.putText(
            canvas,
            hdr_txt,
            (pad_x, 54),
            font,
            hdr_scale,
            (243, 245, 248),
            2,
            cv2.LINE_AA,
        )
        cv2.line(canvas, (pad_x, 66), (W - pad_x, 66), (42, 36, 30), 1)

        # Center cards horizontally if W was expanded to minimum width
        start_x = (W - grid_w) // 2

        for idx, pid in enumerate(confirmed_pids):
            r, c = idx // cols, idx % cols
            x0 = start_x + c * (card_w + gap)
            y0 = pad_top + r * (card_h + gap)
            d = details[pid]
            tid = int(player_teams.get(pid, 0))
            fi = int(d["best_frame"])
            bb = player_tracks.get(pid, {}).get(fi)
            fr = fr_map.get(fi)

            # Obsidian surface card (#0F1218 BGR = 24, 18, 15)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), (24, 18, 15), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), (48, 40, 34), 1)

            t_col = (77, 72, 229) if tid == 0 else (246, 130, 59)  # Home red / Away blue BGR
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + 3), t_col, -1)

            if fr is not None and bb is not None:
                bx1, by1, bx2, by2 = bb
                bw, bh = bx2 - bx1, by2 - by1
                ty1 = max(0, int(by1 + 0.08 * bh))
                ty2 = min(fr.shape[0], int(by1 + 0.68 * bh))
                tx1 = max(0, int(bx1 - 0.06 * bw))
                tx2 = min(fr.shape[1], int(bx2 + 0.06 * bw))
                crop = fr[ty1:ty2, tx1:tx2]
                if crop.size:
                    sc = min(176.0 / max(1, crop.shape[1]), 148.0 / max(1, crop.shape[0]))
                    up = cv2.resize(
                        crop,
                        (max(1, int(round(crop.shape[1] * sc))), max(1, int(round(crop.shape[0] * sc)))),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    px = x0 + (card_w - up.shape[1]) // 2
                    py = y0 + 16 + (150 - up.shape[0]) // 2
                    canvas[py:py + up.shape[0], px:px + up.shape[1]] = up
                    cv2.rectangle(canvas, (px - 1, py - 1), (px + up.shape[1], py + up.shape[0]), (55, 48, 40), 1)

            team_tag = "HOME" if tid == 0 else "AWAY"
            cv2.putText(
                canvas,
                f"#{d['jersey']}  ({team_tag})",
                (x0 + 14, y0 + 198),
                font,
                0.62,
                (243, 245, 248),
                2,
                cv2.LINE_AA,
            )
            # Subtle emerald VERIFIED pill on right side of card
            pill_x1, pill_y1, pill_x2, pill_y2 = x0 + card_w - 50, y0 + 181, x0 + card_w - 12, y0 + 200
            cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (32, 48, 22), -1)
            cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (105, 165, 32), 1)
            cv2.putText(canvas, "OCR", (pill_x1 + 8, pill_y2 - 5), font, 0.36, (153, 211, 52), 1, cv2.LINE_AA)

            cv2.putText(
                canvas,
                f"Track T#{pid} | {int(round(d['confidence'] * 100))}% | {d['frames_agreed']}fr | f{fi}",
                (x0 + 14, y0 + 226),
                font,
                0.38,
                (165, 147, 138),
                1,
                cv2.LINE_AA,
            )

        return canvas
