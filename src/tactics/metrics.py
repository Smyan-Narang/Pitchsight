"""Team shape and pressing metrics from pitch positions.

The method (own-goal-relative line heights from percentiles of the outfield players,
tertile grouping into defence / midfield / attack, block length and width, nearest
defender to the ball, pressers within 5 m, high-press share at 4.5 m, goalkeepers
excluded, light smoothing) is adapted from TacticalDynamicsEngine in
Footballistic: https://github.com/omerfarukyuce/Footballistic

That project is released under the MIT licence, reproduced here as required:

    MIT License

    Copyright (c) 2026 Ömer Faruk Yüce

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

This version is a re-implementation on our own track format, computed per frame and
smoothed over about half a second (the original samples every few frames).

Caveats for broadcast footage: only players the camera sees are counted, and
"defends left/right" is guessed from where each team stands on average.
"""
import csv
import json
import os

import numpy as np

STD_LENGTH, STD_WIDTH = 105.0, 68.0
HIGH_PRESS_DIST_M = 4.5


def goalkeeper_ids(tracks, min_share=0.3):
    """Track ids flagged as goalkeeper in at least min_share of their frames."""
    seen, flagged = {}, {}
    for frame_players in tracks["players"]:
        for tid, info in frame_players.items():
            seen[tid] = seen.get(tid, 0) + 1
            if info.get("gk"):
                flagged[tid] = flagged.get(tid, 0) + 1
    return {tid for tid, n in flagged.items() if n >= min_share * seen[tid]}


def _smooth_nan(values, win):
    """Moving average that ignores NaN; NaN stays NaN where the whole window is empty."""
    values = np.asarray(values, dtype=float)
    if win <= 1 or len(values) == 0:
        return values
    pad = win // 2
    padded = np.pad(values, pad, mode="edge")
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        w = padded[i:i + win]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = w.mean()
    return np.where(np.isnan(values), np.nan, out)   # never invent values for empty frames


def frame_shape(points_xy, defends_left, length=STD_LENGTH):
    """Shape metrics for one team in one frame. points_xy: outfield players, metres.
    Returns None with fewer than 4 players. Heights are metres from the team's own goal."""
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) < 4:
        return None
    own_x = pts[:, 0] if defends_left else length - pts[:, 0]
    xs = np.sort(own_x)
    n = len(xs)
    d_cut = max(2, n // 3)
    m_cut = max(d_cut + 1, (2 * n) // 3)
    def_grp = xs[:d_cut]
    mid_grp = xs[d_cut:m_cut] if m_cut > d_cut else xs[d_cut:]
    def_line = float(np.percentile(xs, 12))
    att_line = float(np.percentile(xs, 90))
    mid_line = float(np.mean(mid_grp)) if len(mid_grp) else float(np.median(xs))
    return {
        "def_line": def_line,
        "mid_line": mid_line,
        "att_line": att_line,
        "block_len": max(0.0, att_line - def_line),
        "width": float(pts[:, 1].max() - pts[:, 1].min()),
        "gap": max(0.0, mid_line - float(np.mean(def_grp))),
        "n": n,
    }


class TacticalMetrics:
    KEYS = ("def_line", "mid_line", "att_line", "block_len", "width", "gap")

    def __init__(self, tracks, src_length, src_width, fps=25.0, possession=None, smooth_seconds=0.6):
        self.sx = STD_LENGTH / src_length
        self.sy = STD_WIDTH / src_width
        self.fps = float(fps)
        self.n_frames = len(tracks["players"])
        self.gk = goalkeeper_ids(tracks)
        self.tracks = tracks
        self.possession = possession if possession is not None else [0] * self.n_frames
        self.frame_pts = self._collect()
        self.defends_left = self._detect_sides()
        win = max(3, int(round(smooth_seconds * self.fps)) | 1)
        self.series = {t: {k: np.full(self.n_frames, np.nan) for k in self.KEYS + ("n",)} for t in (1, 2)}
        self._compute_shapes(win)
        self.press = self._compute_pressing(win)

    # ---- inputs ------------------------------------------------------------
    def _collect(self):
        """Per frame: {team: [(track_id, x, y), ...]} outfield only, standard metres."""
        out = []
        for frame_players in self.tracks["players"]:
            d = {1: [], 2: []}
            for tid, info in frame_players.items():
                pos = info.get("position_transformed")
                team = info.get("team")
                if pos is None or team not in d or tid in self.gk:
                    continue
                d[team].append((tid, pos[0] * self.sx, pos[1] * self.sy))
            out.append(d)
        return out

    def _detect_sides(self):
        """Team with the lower average x defends the left goal."""
        mean_x = {}
        for t in (1, 2):
            xs = [p[1] for d in self.frame_pts for p in d[t]]
            mean_x[t] = float(np.mean(xs)) if xs else None
        if mean_x[1] is None or mean_x[2] is None:
            return {1: True, 2: False}
        return {1: mean_x[1] <= mean_x[2], 2: mean_x[2] < mean_x[1]}

    # ---- shape ---------------------------------------------------------------
    def _compute_shapes(self, win):
        for t in (1, 2):
            for f, d in enumerate(self.frame_pts):
                m = frame_shape([(p[1], p[2]) for p in d[t]], self.defends_left[t])
                if m is None:
                    continue
                for k in self.KEYS + ("n",):
                    self.series[t][k][f] = m[k]
            for k in self.KEYS:
                self.series[t][k] = _smooth_nan(self.series[t][k], win)

    # ---- pressing -------------------------------------------------------------
    def _compute_pressing(self, win):
        """Per frame: the team without the ball is the pressing team. Distances are
        from its outfield players to the ball."""
        n = self.n_frames
        d_min = np.full(n, np.nan)
        within5 = np.full(n, np.nan)
        pressing_team = np.zeros(n, dtype=int)
        nearest = [[] for _ in range(n)]
        ball_pos = [None] * n
        for f in range(n):
            owner = int(self.possession[f]) if f < len(self.possession) else 0
            ball = None
            for b in self.tracks["ball"][f].values():
                pos = b.get("position_transformed")
                if pos is not None:
                    ball = (pos[0] * self.sx, pos[1] * self.sy)
            ball_pos[f] = ball
            if owner not in (1, 2):
                continue
            team = 3 - owner
            pressing_team[f] = team
            if ball is None or not self.frame_pts[f][team]:
                continue
            ds = sorted((float(np.hypot(x - ball[0], y - ball[1])), (x, y)) for _, x, y in self.frame_pts[f][team])
            d_min[f] = ds[0][0]
            within5[f] = sum(1 for d, _ in ds if d <= 5.0)
            nearest[f] = ds[:3]
        return {"d_min": _smooth_nan(d_min, win), "d_min_raw": d_min, "within5": within5,
                "team": pressing_team, "nearest": nearest, "ball": ball_pos}

    # ---- output ---------------------------------------------------------------
    def abs_x(self, own_goal_x, team):
        """Convert a height measured from the team's own goal back to pitch x for drawing."""
        return own_goal_x if self.defends_left[team] else STD_LENGTH - own_goal_x

    def at(self, frame_num, team):
        """Smoothed metrics for one team at one frame (NaN where unknown)."""
        return {k: float(self.series[team][k][frame_num]) for k in self.KEYS + ("n",)}

    def summary(self):
        out = {"defends_left": {str(t): bool(self.defends_left[t]) for t in (1, 2)}, "teams": {}}
        for t in (1, 2):
            s = self.series[t]
            entry = {k: (round(float(np.nanmean(s[k])), 1) if np.any(~np.isnan(s[k])) else None)
                     for k in self.KEYS}
            d = self.press["d_min_raw"][self.press["team"] == t]
            d = d[~np.isnan(d)]
            entry["avg_press_dist_m"] = round(float(d.mean()), 1) if len(d) else None
            entry["high_press_pct"] = round(100.0 * float((d <= HIGH_PRESS_DIST_M).mean()), 1) if len(d) else None
            entry["press_frames"] = int(len(d))
            out["teams"][str(t)] = entry
        return out

    def export(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "tactics_summary.json"), "w") as f:
            json.dump(self.summary(), f, indent=2)
        cols = ["frame", "seconds", "team", "in_possession", "players_used", "def_line_m", "mid_line_m",
                "att_line_m", "block_length_m", "width_m", "def_mid_gap_m", "nearest_presser_m", "pressers_within_5m"]
        with open(os.path.join(out_dir, "tactics_frames.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for fr in range(self.n_frames):
                for t in (1, 2):
                    m = self.at(fr, t)
                    if np.isnan(m["def_line"]):
                        continue
                    pressing = self.press["team"][fr] == t
                    w.writerow([fr, round(fr / self.fps, 2), t, int(self.possession[fr] == t), int(m["n"]),
                                round(m["def_line"], 1), round(m["mid_line"], 1), round(m["att_line"], 1),
                                round(m["block_len"], 1), round(m["width"], 1), round(m["gap"], 1),
                                "" if not pressing or np.isnan(self.press["d_min"][fr]) else round(float(self.press["d_min"][fr]), 1),
                                "" if not pressing or np.isnan(self.press["within5"][fr]) else int(self.press["within5"][fr])])
