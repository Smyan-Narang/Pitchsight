"""Converts SpatialAnalytics into the per-frame structure used by src/tactics (shape board)."""
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from src.tactics import TacticalMetrics, smooth_possession

# team colours as BGR, matching the dashboard (home red, away blue)
_TEAM_BGR = {1: (77, 72, 229), 2: (246, 130, 59)}


def build_shape_data(sa, event_engine, fps: float = 25.0) -> Tuple[Dict, List[int], TacticalMetrics]:
    """Return (tracks, possession, metrics). Teams are numbered 1 and 2 (dashboard team 0 -> 1, team 1 -> 2)."""
    sx = sa.PITCH_LENGTH_M / max(1.0, sa.FIELD_W)
    sy = sa.PITCH_WIDTH_M / max(1.0, sa.FIELD_H)

    def to_m(px, py):
        x = float(np.clip((px - sa.FIELD_X1) * sx, 0.0, sa.PITCH_LENGTH_M))
        y = float(np.clip((py - sa.FIELD_Y1) * sy, 0.0, sa.PITCH_WIDTH_M))
        return x, y

    n = int(max(1, sa.total_processed_frames))
    gks = set(int(g) for g in sa.goalkeeper_ids)
    players = [dict() for _ in range(n)]
    for pid, frames in sa.player_frames.items():
        tid = sa.player_teams.get(pid, -1)
        if tid not in (0, 1):
            continue
        pts = sa.player_tracks_2d.get(pid, [])
        cams = sa.player_tracks.get(pid, [])
        for i, (f, pt) in enumerate(zip(frames, pts)):
            if not 0 <= int(f) < n:
                continue
            if i < len(cams) and abs(cams[i][0] - 100.0) < 1e-3 and abs(cams[i][1] - 100.0) < 1e-3:
                continue      # synthesized placeholder, not a real detection
            players[int(f)][int(pid)] = {
                "position_transformed": to_m(pt[0], pt[1]),
                "team": tid + 1,
                "team_color": _TEAM_BGR[tid + 1],
                "gk": int(pid) in gks,
            }
    ball = [dict() for _ in range(n)]
    for f, bx, by in sa.ball_track_2d:
        if 0 <= int(f) < n:
            ball[int(f)][1] = {"position_transformed": to_m(bx, by)}

    owner = getattr(event_engine, "frame_team_owner", {}) or {}
    raw = [(owner.get(f, -1) + 1) if owner.get(f, -1) in (0, 1) else 0 for f in range(n)]
    possession = smooth_possession(raw, fps, min_seconds=0.8)
    tracks = {"players": players, "ball": ball}
    metrics = TacticalMetrics(tracks, sa.PITCH_LENGTH_M, sa.PITCH_WIDTH_M, fps=fps, possession=possession)
    return tracks, possession, metrics
