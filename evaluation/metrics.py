"""Metrics for comparing the pipeline's output with hand labels.

Labels use team numbers 1 and 2. The pipeline's teams are 0 and 1 and are arbitrary, so team
accuracy is computed under the better of the two possible mappings (the standard way to score a
two-cluster split).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ------------------------------------------------------------------ passes


def match_by_time(pred_t: Sequence[float], gt_t: Sequence[float], tol: float) -> List[Tuple[int, int, float]]:
    """One-to-one matching of predicted and labelled events, smallest time gap first, within tol seconds."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred_t) for j, g in enumerate(gt_t) if abs(p - g) <= tol)
    used_p, used_g, out = set(), set(), []
    for dt, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, dt))
    return sorted(out)


def _prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def pass_metrics(pred: List[Dict], gt: List[Dict], tol: float = 0.5, team_map: Optional[Dict[int, int]] = None) -> Dict:
    """pred: dicts with time_s, team (pipeline 0/1), completed. gt: time_s, team (1/2), completed.
    team_map converts pipeline teams to label teams; if None the better of the two maps is used."""
    pairs = match_by_time([p["time_s"] for p in pred], [g["time_s"] for g in gt], tol)
    tp = len(pairs)
    fp, fn = len(pred) - tp, len(gt) - tp
    precision, recall, f1 = _prf(tp, fp, fn)
    maps = [team_map] if team_map else [{0: 1, 1: 2}, {0: 2, 1: 1}]
    best_map, best_hits = maps[0], -1
    for m in maps:
        hits = sum(1 for i, j, _ in pairs if m.get(int(pred[i]["team"])) == int(gt[j]["team"]))
        if hits > best_hits:
            best_map, best_hits = m, hits
    outcome_hits = sum(1 for i, j, _ in pairs if bool(pred[i]["completed"]) == bool(gt[j]["completed"]))
    matched_pred = {i for i, _, _ in pairs}
    return {
        "tolerance_s": tol, "predicted": len(pred), "labelled": len(gt), "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "median_abs_time_error_s": float(np.median([dt for _, _, dt in pairs])) if pairs else None,
        "team_accuracy": best_hits / tp if tp else None, "outcome_accuracy": outcome_hits / tp if tp else None,
        "team_map": {int(k): int(v) for k, v in best_map.items()},
        "matches": [{"pred": i, "gt": j, "dt": round(dt, 3)} for i, j, dt in pairs],
        "unmatched_pred": [i for i in range(len(pred)) if i not in matched_pred],
        "unmatched_gt": [j for j in range(len(gt)) if j not in {j for _, j, _ in pairs}],
    }


# ------------------------------------------------------------------ players


def match_by_distance(pred_xy: np.ndarray, gt_xy: np.ndarray, radius: float) -> List[Tuple[int, int, float]]:
    if len(pred_xy) == 0 or len(gt_xy) == 0:
        return []
    d = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
    pairs = sorted((d[i, j], i, j) for i in range(d.shape[0]) for j in range(d.shape[1]) if d[i, j] <= radius)
    used_p, used_g, out = set(), set(), []
    for dist, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, float(dist)))
    return out


def player_metrics(frames: Dict[int, Dict], labels: Dict[int, List[Dict]], radius: float = 60.0) -> Dict:
    """frames[f]: {"xy": (n,2) array, "team": list of pipeline teams (0/1/other), "gk": list of bool}.
    labels[f]: dicts with x, y, label in {"1", "2", "o"}.
    Detection recall counts every labelled player (teams 1 and 2). Detection precision counts a detection as
    right when it sits on any labelled person. A labelled referee or staff member matched to a detection
    that has a team is counted as wrongly included."""
    rows = []                     # (gt_label, pipeline_team or None)
    n_det, n_det_hit = 0, 0
    per_frame = []
    for f, lab in labels.items():
        pred = frames.get(int(f), {"xy": np.zeros((0, 2)), "team": [], "gk": []})
        gt_xy = np.array([[l["x"], l["y"]] for l in lab], dtype=float).reshape(-1, 2)
        pairs = match_by_distance(np.asarray(pred["xy"], dtype=float).reshape(-1, 2), gt_xy, radius)
        by_gt = {j: i for i, j, _ in pairs}
        n_det += len(pred["team"])
        n_det_hit += len(pairs)
        for j, l in enumerate(lab):
            rows.append((str(l["label"]), int(pred["team"][by_gt[j]]) if j in by_gt else None))
        players = [l for l in lab if str(l["label"]) in ("1", "2")]
        found = sum(1 for j, l in enumerate(lab) if str(l["label"]) in ("1", "2") and j in by_gt)
        per_frame.append({"frame": int(f), "players": len(players), "found": found, "detections": len(pred["team"])})

    real = [(g, p) for g, p in rows if g in ("1", "2")]
    found = [(g, p) for g, p in real if p is not None]
    maps = [{0: "1", 1: "2"}, {0: "2", 1: "1"}]
    best_map, best_hits = maps[0], -1
    for m in maps:
        hits = sum(1 for g, p in found if m.get(p) == g)
        if hits > best_hits:
            best_map, best_hits = m, hits
    others = [(g, p) for g, p in rows if g == "o"]
    conf = {gt: {"team_1": 0, "team_2": 0, "other_or_unknown": 0, "missed": 0} for gt in ("1", "2")}
    for g, p in real:
        if p is None:
            conf[g]["missed"] += 1
        elif best_map.get(p) == "1":
            conf[g]["team_1"] += 1
        elif best_map.get(p) == "2":
            conf[g]["team_2"] += 1
        else:
            conf[g]["other_or_unknown"] += 1
    staff_matched = [(g, p) for g, p in others if p is not None]
    staff_wrong = sum(1 for _, p in staff_matched if p in best_map)
    return {
        "frames": len(labels), "radius_px": radius, "labelled_players": len(real), "found": len(found),
        "detection_recall": len(found) / len(real) if real else None,
        "detections": n_det, "detections_on_a_person": n_det_hit,
        "detection_precision": n_det_hit / n_det if n_det else None,
        "team_accuracy": best_hits / len(found) if found else None,
        "team_map": {int(k): int(v) for k, v in best_map.items()},
        "confusion": conf,
        "staff_labelled": len(others), "staff_given_a_team": staff_wrong,
        "per_frame": per_frame,
    }
