"""Tactical board video: clean top-down graphics of build-up and pressing shape.

Rendered with matplotlib + mplsoccer (MIT licence) so the pitch looks like the
tactical graphics on analysis channels. Left panel: the team in possession
(BUILD-UP). Right panel: the team out of possession (PRESSING). Each panel shows
only that team's shape; the other team appears as faint dots.

Only players the camera can see (and that have a pitch position) are included, so
on broadcast footage the shapes describe the visible part of the team. Goalkeepers are
left out of the shape. Line heights, block size and pressing come from tactics/metrics.py.
"""
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

BG = "#0B1220"
PANEL = "#111B2E"
TEXT = "#EAF0F8"
MUTED = "#A3B4CC"
ACCENT = "#FFD21F"


def smooth_possession(team_ball_control, fps, min_seconds=1.0):
    """A team only takes over the BUILD-UP label after holding the ball for
    min_seconds in a row, so the panels do not flip on every touch."""
    min_frames = max(1, int(round(min_seconds * fps)))
    out, current, cand, count = [], 0, 0, 0
    for t in team_ball_control:
        t = int(t)
        if t in (1, 2) and current == 0:
            current = t
        elif t in (1, 2) and t != current:
            if t == cand:
                count += 1
            else:
                cand, count = t, 1
            if count >= min_frames:
                current, cand, count = t, 0, 0
        else:
            cand, count = 0, 0
        out.append(current)
    return out


def _hex(bgr, min_light=0.45):
    """BGR tuple to a hex colour that stays visible on the dark background."""
    b, g, r = [float(v) for v in bgr]
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    if lum < min_light:
        k = (min_light - lum) * 255
        r, g, b = min(r + k, 255), min(g + k, 255), min(b + k, 255)
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


class TacticsBoard:
    def __init__(self, src_length, src_width, size=(1920, 1080), smooth=0.4, dpi=100):
        self.sx = 105.0 / src_length      # positions are redrawn on a standard 105 x 68 pitch
        self.sy = 68.0 / src_width
        self.size = size
        self.alpha_smooth = smooth
        self._ema = {}
        self._last_seen = {}
        w, h = size
        self.fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor=BG)
        self.canvas = FigureCanvasAgg(self.fig)
        self.pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68,
                           pitch_color=PANEL, line_color="#C9D6EA", line_alpha=0.55, linewidth=1.6,
                           stripe=True, stripe_color="#142239", corner_arcs=True,
                           goal_type="box", goal_alpha=0.5)
        # two panels, each: axes + header + footer
        self.axes = []
        for x0 in (0.03, 0.515):
            ax = self.fig.add_axes([x0, 0.15, 0.455, 0.58], facecolor=PANEL)
            self.pitch.draw(ax=ax)
            ax.invert_yaxis()      # y = 0 at the top, like the camera view
            self.axes.append(ax)
        self.x0s = (0.03, 0.515)
        self.dynamic = []

    # ---- helpers -----------------------------------------------------------
    def _smoothed(self, tracks, frame_num):
        """Exponential smoothing of each player's pitch position to calm jitter.
        Returns {track_id: (position, team, team_colour, is_goalkeeper)}."""
        out = {}
        for tid, info in tracks["players"][frame_num].items():
            pos = info.get("position_transformed")
            if pos is None:
                continue
            p = np.array([pos[0] * self.sx, pos[1] * self.sy])
            if tid in self._ema and frame_num - self._last_seen[tid] <= 10:
                p = self.alpha_smooth * p + (1 - self.alpha_smooth) * self._ema[tid]
            self._ema[tid] = p
            self._last_seen[tid] = frame_num
            out[tid] = (p, info.get("team"), info.get("team_color", (200, 200, 200)), bool(info.get("gk")))
        return out

    def _clear(self):
        for a in self.dynamic:
            try:
                a.remove()
            except Exception:
                pass
        self.dynamic = []

    def _add(self, artist):
        self.dynamic.append(artist)
        return artist

    @staticmethod
    def _fmt(value, suffix=" m"):
        return "n/a" if value is None or np.isnan(value) else f"{value:.0f}{suffix}"

    def _panel(self, ax, players, ball, team, role, title, x0, metrics, frame_num):
        """role is 'build' or 'press'. Draws only this team's shape; the other team is faint."""
        color_hex = "#9aa5b1"
        pts = []
        for p, t, col, gk in players.values():
            if t == team:
                color_hex = _hex(col)
                if not gk:
                    pts.append(p)
        # opponents and goalkeepers, faint
        for p, t, _, gk in players.values():
            if (t != team and t in (1, 2)) or (t == team and gk):
                self._add(ax.scatter(p[0], p[1], s=55, color="#8b98a5", alpha=0.35, zorder=3, linewidths=0))

        m = metrics.at(frame_num, team)
        have_shape = len(pts) >= 3
        if have_shape:
            arr = np.array(pts)
            hull = cv2.convexHull(arr.astype(np.float32)).reshape(-1, 2)
            self._add(ax.add_patch(Polygon(hull, closed=True, facecolor=color_hex, alpha=0.18, zorder=2)))
            self._add(ax.add_patch(Polygon(hull, closed=True, fill=False, edgecolor=color_hex,
                                           linewidth=2.6, alpha=0.95, zorder=4, joinstyle="round")))
            self._add(ax.scatter(*arr.mean(axis=0), marker="P", s=170, color=color_hex, edgecolor=BG,
                                 linewidths=1.5, zorder=6))

        # defensive / midfield / attacking lines (heights measured from this team's own goal)
        if not np.isnan(m["def_line"]):
            for key, label, ly in (("def_line", "DEF", 2.0), ("mid_line", "MID", 6.0), ("att_line", "ATT", 10.0)):
                x = metrics.abs_x(m[key], team)
                self._add(ax.plot([x, x], [0, 68], color=color_hex, lw=1.3, ls=(0, (4, 4)), alpha=0.55, zorder=2)[0])
                self._add(ax.text(x, ly, f"{label} {m[key]:.0f}", color=color_hex, fontsize=11, ha="center",
                                  va="top", fontweight="bold", alpha=0.9, zorder=6,
                                  bbox=dict(boxstyle="round,pad=0.15", fc=PANEL, ec="none", alpha=0.7)))
            # block length bracket just above the pitch
            x1, x2 = metrics.abs_x(m["def_line"], team), metrics.abs_x(m["att_line"], team)
            self._add(ax.annotate("", xy=(max(x1, x2), -3.0), xytext=(min(x1, x2), -3.0),
                                  arrowprops=dict(arrowstyle="<->", color=color_hex, lw=1.6),
                                  annotation_clip=False, zorder=5))
            self._add(ax.text((x1 + x2) / 2, -4.2, f"{m['block_len']:.0f} m", color=TEXT, fontsize=13, ha="center",
                              va="bottom", fontweight="bold", clip_on=False, zorder=6))

        for p in pts:
            self._add(ax.scatter(p[0], p[1], s=260, color=color_hex, edgecolor="white", linewidths=1.6, zorder=7))
        if ball is not None:
            self._add(ax.scatter(ball[0], ball[1], s=90, color="white", edgecolor="black", linewidths=1.5, zorder=9))

        # pressing links: ball to the three nearest defenders, with distances
        if role == "press" and ball is not None:
            for d, (px, py) in metrics.press["nearest"][frame_num]:
                col = ACCENT if d <= 4.5 else "#C9D6EA"
                self._add(ax.plot([ball[0], px], [ball[1], py], color=col, lw=2.0, alpha=0.9, zorder=8)[0])
                self._add(ax.text((ball[0] + px) / 2, (ball[1] + py) / 2 - 1.5, f"{d:.1f} m", color=col, fontsize=12,
                                  ha="center", va="bottom", fontweight="bold", zorder=10,
                                  bbox=dict(boxstyle="round,pad=0.15", fc=PANEL, ec="none", alpha=0.8)))

        # header, direction and footer
        attacks_right = metrics.defends_left[team]
        arrow = "attacking  \u2192" if attacks_right else "\u2190  attacking"
        status = "in possession" if role == "build" else "out of possession"
        self._add(self.fig.text(x0, 0.865, title, color=TEXT, fontsize=30, fontweight="bold", ha="left", va="center"))
        self._add(self.fig.text(x0, 0.82, f"Team {team}  {status}", color=color_hex, fontsize=16, ha="left", va="center"))
        self._add(self.fig.text(x0 + 0.455, 0.82, arrow, color=MUTED, fontsize=15, ha="right", va="center"))
        if role == "build":
            items = [("Defensive line", self._fmt(m["def_line"])), ("Block length", self._fmt(m["block_len"])),
                     ("Width", self._fmt(m["width"])), ("Outfield in view", f"{len(pts)}")]
        else:
            d = metrics.press["d_min"][frame_num]
            w5 = metrics.press["within5"][frame_num]
            items = [("Nearest presser", self._fmt(d, " m")), ("Pressers within 5 m", "n/a" if np.isnan(w5) else f"{int(w5)}"),
                     ("Defensive line", self._fmt(m["def_line"])), ("Block length", self._fmt(m["block_len"]))]
        for i, (label, value) in enumerate(items):
            xx = x0 + 0.455 * (i + 0.5) / 4
            self._add(self.fig.text(xx, 0.105, value, color=TEXT, fontsize=24, fontweight="bold", ha="center", va="center"))
            self._add(self.fig.text(xx, 0.065, label, color=MUTED, fontsize=11, ha="center", va="center"))

    # ---- public ------------------------------------------------------------
    def render(self, tracks, frame_num, possession_team, metrics, seconds=None):
        """Return a BGR image (height, width, 3) of the board for this frame.
        metrics: a tactics.metrics.TacticalMetrics built on the same tracks."""
        self._clear()
        players = self._smoothed(tracks, frame_num)
        ball = metrics.press["ball"][frame_num]
        header = "Shape board" if seconds is None else f"Shape board   {int(seconds // 60):02d}:{int(seconds % 60):02d}"
        self._add(self.fig.text(0.03, 0.955, header, color=MUTED, fontsize=14, ha="left", va="center"))
        if possession_team in (1, 2):
            self._panel(self.axes[0], players, ball, possession_team, "build", "Build-up", self.x0s[0], metrics, frame_num)
            self._panel(self.axes[1], players, ball, 3 - possession_team, "press", "Press", self.x0s[1], metrics, frame_num)
        else:
            self._add(self.fig.text(0.5, 0.5, "Waiting for first possession", color=MUTED, fontsize=22,
                                    ha="center", va="center"))
        self.canvas.draw()
        rgba = np.asarray(self.canvas.buffer_rgba())
        return cv2.cvtColor(rgba[..., :3].copy(), cv2.COLOR_RGB2BGR)
