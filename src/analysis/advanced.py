"""Advanced metrics computed from the per-frame pitch positions, the ball and the detected passes.

Everything works on standard 105 x 68 m coordinates, y = 0 at the top touchline of the camera view.
Teams are 1 (home) and 2 (away). Only players the camera can see are used, so every number describes
the visible part of each team.

Metrics
  space control      share of the visible pitch that is closer to one team's players than to the other's
  line-breaking      passes that skip past opponents between the ball and the receiver
  pressing events    spells where the nearest defender is within 4.5 m of the ball
  counter-press      what the team that lost the ball does in the next five seconds
  line speed         how fast each team's defensive line steps up or drops, and how in sync the lines are
  phases of play     where on the pitch each possession happens
  xT                 expected threat added by each pass (grid learned from StatsBomb open data)
"""
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

L, W = 105.0, 68.0
HIGH_PRESS_M = 4.5
MAX_CLOSING_MS = 9.0     # faster than this is a tracking jump, not a defender closing
PHASES = ["Build-up", "Progression", "Final third"]
XT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xt_grid.json")


class AdvancedMetrics:
    def __init__(self, tracks: Dict, possession: List[int], metrics, passes: List[Dict], fps: float = 25.0):
        self.tracks = tracks
        self.poss = np.asarray(possession, dtype=int)
        self.m = metrics
        self.fps = float(fps)
        self.n = len(tracks["players"])
        self.passes = [p for p in passes]
        self.defends_left = metrics.defends_left
        self.xt = self._load_xt()
        self.space = self._space_control()
        self.pass_table = self._pass_table()
        self.press_events = self._press_events()
        self.counter = self._counter_press()
        self.line_speed = self._line_speed()
        self.phases = self._phases()

    # ------------------------------------------------------------------ helpers
    def attack_x(self, x: float, team: int) -> float:
        """x measured in the team's attacking direction (0 = own goal line, 105 = opponent's)."""
        return x if self.defends_left[team] else L - x

    def _all_players(self, f: int) -> List[Tuple[float, float, int]]:
        out = []
        for info in self.tracks["players"][f].values():
            pos = info.get("position_transformed")
            if pos is not None and info.get("team") in (1, 2):
                out.append((float(pos[0]), float(pos[1]), int(info["team"])))
        return out

    def _ball(self, f: int):
        return self.m.press["ball"][f]

    def _load_xt(self) -> Optional[np.ndarray]:
        if not os.path.exists(XT_PATH):
            return None
        with open(XT_PATH) as fh:
            return np.array(json.load(fh)["grid"], dtype=float)

    def xt_value(self, x: float, y: float, team: int) -> float:
        """Expected threat of a pitch location for the given team (grid is oriented left to right)."""
        if self.xt is None:
            return float("nan")
        ny, nx = self.xt.shape
        ax = self.attack_x(x, team)
        cx = int(np.clip(ax / L * nx, 0, nx - 1))
        cy = int(np.clip(y / W * ny, 0, ny - 1))
        return float(self.xt[cy, cx])

    # ------------------------------------------------------------------ space control
    def _space_control(self, step: int = 5, res: float = 2.0, reach: float = 12.0) -> Dict:
        xs = np.arange(res / 2, L, res)
        ys = np.arange(res / 2, W, res)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        third = np.clip((gx.ravel() / (L / 3)).astype(int), 0, 2)
        own1 = np.zeros(len(grid))
        seen = np.zeros(len(grid))
        t_own = np.zeros((3, 2))           # per absolute third: cells owned by team 1, cells seen
        t_seen = np.zeros(3)
        times, share = [], []
        for f in range(0, self.n, step):
            pts = self._all_players(f)
            teams = np.array([p[2] for p in pts])
            if len(pts) < 6 or len(set(teams)) < 2:
                continue
            tree = cKDTree([[p[0], p[1]] for p in pts])
            d, idx = tree.query(grid)
            inside = d <= reach
            if inside.sum() < 50:
                continue
            is1 = (teams[idx] == 1) & inside
            own1 += is1
            seen += inside
            for k in range(3):
                mk = inside & (third == k)
                t_seen[k] += mk.sum()
                t_own[k, 0] += (is1 & (third == k)).sum()
            times.append(f / self.fps)
            share.append(is1.sum() / inside.sum())
        ctrl = np.where(seen >= 3, own1 / np.maximum(seen, 1), np.nan).reshape(gx.shape)
        total1 = float(np.nansum(own1) / max(np.nansum(seen), 1))
        thirds = {}
        for t in (1, 2):
            att_third = 2 if self.defends_left[t] else 0
            def_third = 0 if self.defends_left[t] else 2
            def frac(k):
                if t_seen[k] == 0:
                    return None
                v = t_own[k, 0] / t_seen[k]
                return float(v if t == 1 else 1 - v)
            thirds[t] = {"Defensive third": frac(def_third), "Middle third": frac(1), "Final third": frac(att_third)}
        return {"map": ctrl, "xs": xs, "ys": ys, "share": {1: total1, 2: 1 - total1} if seen.sum() else {1: None, 2: None},
                "thirds": thirds, "t": np.array(times), "series1": np.array(share), "frames": len(times)}

    # ------------------------------------------------------------------ passes
    def _opponents_at(self, f: int, team: int, search: int = 3):
        opp = 3 - team
        for off in [0] + [o for k in range(1, search + 1) for o in (-k, k)]:
            g = f + off
            if 0 <= g < self.n:
                pts = [(x, y) for _, x, y in self.m.frame_pts[g][opp]]
                if pts:
                    return pts
        return []

    @staticmethod
    def _seg_dist(p, a, b) -> float:
        a, b, p = np.array(a, float), np.array(b, float), np.array(p, float)
        ab = b - a
        denom = float(ab @ ab)
        if denom == 0:
            return float(np.linalg.norm(p - a))
        t = np.clip(((p - a) @ ab) / denom, 0, 1)
        return float(np.linalg.norm(p - (a + t * ab)))

    def _pass_table(self, corridor: float = 10.0, min_bypassed: int = 2, min_gain: float = 5.0) -> pd.DataFrame:
        rows = []
        for p in self.passes:
            team = int(p["team_id"]) + 1
            a, b = p["start_m"], p["end_m"]
            a_start, a_end = self.attack_x(a[0], team), self.attack_x(b[0], team)
            gain = a_end - a_start
            opps = self._opponents_at(int(p["frame"]), team)
            bypassed = 0
            for ox, oy in opps:
                ao = self.attack_x(ox, team)
                if a_start < ao < a_end and self._seg_dist((ox, oy), a, b) <= corridor:
                    bypassed += 1
            done = bool(p["is_completed"])
            xt0 = self.xt_value(a[0], a[1], team)
            xt1 = self.xt_value(b[0], b[1], team)
            rows.append({
                "pass": int(p["pass_number"]), "team": team, "time_s": float(p["time_sec"]),
                "from": int(p["player_id"]), "to": int(p["target_id"]), "completed": done,
                "length_m": float(p["length_m"]), "forward_gain_m": round(gain, 1),
                "bypassed": bypassed, "line_break": bool(bypassed >= min_bypassed and gain >= min_gain),
                "xt_start": xt0, "xt_end": xt1, "xt_gain": (xt1 - xt0) if done else float("nan"),
                "start": tuple(a), "end": tuple(b),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ pressing events
    def _press_events(self, merge_gap_s: float = 0.25, min_len_s: float = 0.4,
                      far_m: float = 8.0, lookback_s: float = 3.0, outcome_s: float = 3.0) -> pd.DataFrame:
        d = np.asarray(self.m.press["d_min_raw"], dtype=float)
        team = np.asarray(self.m.press["team"], dtype=int)
        close = (~np.isnan(d)) & (d <= HIGH_PRESS_M)
        gap, minlen = int(merge_gap_s * self.fps), int(min_len_s * self.fps)
        segs, f = [], 0
        while f < self.n:
            if not close[f]:
                f += 1
                continue
            s = e = f
            while e + 1 < self.n and (close[e + 1] or (close[e + 1: e + 2 + gap].any() and team[e + 1] == team[s])):
                e += 1
            if team[s] in (1, 2):
                segs.append((s, e, int(team[s])))
            f = e + 1
        rows = []
        for s, e, t in segs:
            if e - s + 1 < minlen:
                continue
            f0 = None
            for g in range(s - 1, max(-1, s - 1 - int(lookback_s * self.fps)), -1):
                if g >= 0 and not np.isnan(d[g]) and d[g] > far_m and team[g] == t:
                    f0 = g
                    break
            ttc = (s - f0) / self.fps if f0 is not None else float("nan")
            speed = (d[f0] - d[s]) / ttc if f0 is not None and ttc > 0 else float("nan")
            if not np.isnan(speed) and speed > MAX_CLOSING_MS:      # a ball-position jump, not a real sprint
                ttc, speed = float("nan"), float("nan")
            end_w = min(self.n, e + 1 + int(outcome_s * self.fps))
            won = bool((self.poss[s:end_w] == t).any())
            rows.append({"team": t, "start_s": round(s / self.fps, 1), "duration_s": round((e - s + 1) / self.fps, 1),
                         "closest_m": round(float(np.nanmin(d[s:e + 1])), 1), "time_to_close_s": round(ttc, 1) if not np.isnan(ttc) else float("nan"),
                         "closing_speed_ms": round(speed, 1) if not np.isnan(speed) else float("nan"), "won_ball": won,
                         "start_frame": s, "end_frame": e})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ counter-press
    def _counter_press(self, window_s: float = 5.0, min_hold_s: float = 0.5) -> pd.DataFrame:
        runs, f = [], 0
        while f < self.n:
            v = self.poss[f]
            e = f
            while e + 1 < self.n and self.poss[e + 1] == v:
                e += 1
            if v in (1, 2) and (e - f + 1) >= int(min_hold_s * self.fps):
                runs.append((int(v), f, e))
            f = e + 1
        rows, w = [], int(window_s * self.fps)
        for (a, s1, e1), (b, s2, e2) in zip(runs[:-1], runs[1:]):
            if a == b:
                continue
            # a lost the ball to b at frame s2
            first, peak, best = None, 0, float("inf")
            for g in range(s2, min(self.n, s2 + w)):
                ball = self._ball(g)
                if ball is None:
                    continue
                ds = [float(np.hypot(x - ball[0], y - ball[1])) for _, x, y in self.m.frame_pts[g][a]]
                if not ds:
                    continue
                best = min(best, min(ds))
                peak = max(peak, sum(1 for x in ds if x <= 5.0))
                if first is None and min(ds) <= HIGH_PRESS_M:
                    first = (g - s2) / self.fps
            regained = bool((self.poss[s2:min(self.n, s2 + w)] == a).any())
            rows.append({"team": a, "turnover_s": round(s2 / self.fps, 1),
                         "first_player_within_4_5m_s": round(first, 1) if first is not None else float("nan"),
                         "closest_m": round(best, 1) if best != float("inf") else float("nan"),
                         "max_players_within_5m": int(peak), "regained_within_5s": regained})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ line speed
    def _line_speed(self, step_ms: float = 0.5) -> Dict:
        out = {}
        win = max(3, int(self.fps))
        kernel = np.ones(win) / win
        for t in (1, 2):
            sers = {}
            for k in ("def_line", "mid_line", "att_line"):
                s = np.asarray(self.m.series[t][k], dtype=float)
                good = ~np.isnan(s)
                if good.sum() < win * 2:
                    sers[k] = None
                    continue
                idx = np.arange(len(s))
                filled = np.interp(idx, idx[good], s[good])
                v = np.gradient(np.convolve(np.pad(filled, win // 2, mode="edge"), kernel, mode="valid")[:len(s)]) * self.fps
                v[~good] = np.nan
                sers[k] = v
            d = sers["def_line"]
            if d is None:
                out[t] = None
                continue
            ok = ~np.isnan(d)

            def corr(a, b):
                if a is None or b is None:
                    return float("nan")
                m = ~np.isnan(a) & ~np.isnan(b)
                if m.sum() < 10 or np.std(a[m]) < 1e-6 or np.std(b[m]) < 1e-6:
                    return float("nan")
                return float(np.corrcoef(a[m], b[m])[0, 1])

            cs = [c for c in (corr(sers["def_line"], sers["mid_line"]), corr(sers["mid_line"], sers["att_line"])) if not np.isnan(c)]
            out[t] = {
                "v": d, "height": np.asarray(self.m.series[t]["def_line"], dtype=float),
                "mean_abs_ms": float(np.nanmean(np.abs(d))), "max_up_ms": float(np.nanmax(d)), "max_drop_ms": float(-np.nanmin(d)),
                "pct_up": float(100 * np.mean(d[ok] > step_ms)), "pct_drop": float(100 * np.mean(d[ok] < -step_ms)),
                "sync": float(np.mean(cs)) if cs else float("nan"),
            }
        return out

    # ------------------------------------------------------------------ phases
    def _phases(self) -> Dict:
        secs = {t: {p: 0.0 for p in PHASES} for t in (1, 2)}
        for f in range(self.n):
            t = int(self.poss[f])
            ball = self._ball(f)
            if t not in (1, 2) or ball is None:
                continue
            secs[t][self._phase_of(self.attack_x(ball[0], t))] += 1.0 / self.fps
        passes = {t: {p: 0 for p in PHASES} for t in (1, 2)}
        for p in self.passes:
            t = int(p["team_id"]) + 1
            passes[t][self._phase_of(self.attack_x(p["start_m"][0], t))] += 1
        return {"seconds": secs, "passes": passes}

    @staticmethod
    def _phase_of(ax: float) -> str:
        return PHASES[0] if ax < L / 3 else PHASES[1] if ax < 2 * L / 3 else PHASES[2]

    # ------------------------------------------------------------------ readings
    def readings(self) -> Dict[str, str]:
        name = {1: "Home", 2: "Away"}
        r = {}
        s = self.space["share"]
        if s[1] is not None:
            lead = 1 if s[1] >= s[2] else 2
            r["space"] = (f"{name[lead]} controlled {100 * s[lead]:.0f}% of the visible space on average, "
                          f"{name[3 - lead]} {100 * s[3 - lead]:.0f}%. The map shows where that control sits.")
        pt = self.pass_table
        if len(pt):
            lb = pt[pt.line_break]
            r["lines"] = (f"{len(lb)} of {len(pt)} passes broke through at least two opponents with a gain of 5 m or more."
                          if len(lb) else f"None of the {len(pt)} passes broke through two or more opponents.")
        pe = self.press_events
        if len(pe):
            won = int(pe.won_ball.sum())
            ttc = pe.time_to_close_s.dropna()
            r["press"] = (f"{len(pe)} pressing spell{'s' if len(pe) != 1 else ''}, {won} ending with the pressing team winning the ball within 3 s"
                          + (f". Where the approach could be measured, defenders needed {ttc.mean():.1f} s to close from 8 m to 4.5 m." if len(ttc) else "."))
        else:
            r["press"] = "No defender stayed within 4.5 m of the ball for 0.4 s in this clip."
        c = self.counter
        if len(c):
            reg = int(c.regained_within_5s.sum())
            r["counter"] = f"{len(c)} turnover{'s' if len(c) != 1 else ''}, and the team that lost the ball won it back within 5 s in {reg}."
        else:
            r["counter"] = "No turnover between the two teams was detected in this clip."
        ls = self.line_speed
        if ls.get(1) and ls.get(2):
            r["speed"] = (f"Home's defensive line moved at {ls[1]['mean_abs_ms']:.1f} m/s on average, Away's at {ls[2]['mean_abs_ms']:.1f} m/s. "
                          "A sync value near 1 means the lines move together.")
        ph = self.phases["seconds"]
        r["phases"] = (f"Home spent {sum(ph[1].values()):.0f} s in possession and Away {sum(ph[2].values()):.0f} s, "
                       "split by where on the pitch the ball was.")
        if self.xt is not None and len(pt):
            g = pt[pt.completed]
            if len(g):
                best = g.loc[g.xt_gain.idxmax()]
                r["xt"] = (f"Pass #{int(best['pass'])} added the most threat ({best.xt_gain:+.3f} xT). "
                           "xT is a ranking tool, so read it across many passes, not from one clip.")
        return r
