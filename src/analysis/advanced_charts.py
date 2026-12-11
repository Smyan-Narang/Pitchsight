"""Figures for the Advanced metrics tab, drawn in the dashboard palette."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from .advanced import HIGH_PRESS_M, L, PHASES, W  # noqa: E402

BG, PANEL, STRIPE = "#0A0A0B", "#0F0F11", "#141416"
TEXT, MUTED, GRID, LINE = "#F4F4F5", "#A1A6AF", "#26262A", "#5C5C60"
ACCENT, GOOD, BAD = "#FFD21F", "#3DDC84", "#FF5A5F"
TEAM = {1: "#E5484D", 2: "#22D3EE"}
NAME = {1: "Home", 2: "Away"}


def _pitch(title=None, figsize=(9, 5.9)):
    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, pitch_color=PANEL, line_color=LINE,
                  line_alpha=0.55, linewidth=1.4, stripe=True, stripe_color=STRIPE, corner_arcs=True,
                  goal_type="box", goal_alpha=0.5)
    fig = plt.figure(figsize=figsize, facecolor=BG)
    top = 0.9 if title else 0.97
    ax = fig.add_axes([0.02, 0.02, 0.96, top - 0.02], facecolor=PANEL)
    pitch.draw(ax=ax)
    ax.invert_yaxis()
    if title:
        fig.text(0.03, 0.965, title, color=TEXT, fontsize=15, fontweight="bold", va="top")
    return fig, ax


def _axes_style(ax, xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.6, alpha=0.8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)


def fig_space_control(am):
    """Average pitch ownership: team colour where that team's players were nearer, neutral where even."""
    fig, ax = _pitch()
    cmap = LinearSegmentedColormap.from_list("ctrl", [TEAM[2], PANEL, TEAM[1]])
    m = np.ma.masked_invalid(am.space["map"])
    ax.imshow(m, extent=[0, L, W, 0], cmap=cmap, vmin=0, vmax=1, alpha=0.78, zorder=2, aspect="auto",
              interpolation="bilinear")
    sh = am.space["share"]
    if sh[1] is not None:
        ax.text(2, 4, f"Home {100 * sh[1]:.0f}%", color=TEAM[1], fontsize=15, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.8))
        ax.text(L - 2, 4, f"Away {100 * sh[2]:.0f}%", color=TEAM[2], fontsize=15, fontweight="bold", ha="right", zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.8))
    return fig


def fig_space_thirds(am):
    fig, ax = plt.subplots(figsize=(9, 2.6), facecolor=BG)
    _axes_style(ax)
    labels = ["Defensive third", "Middle third", "Final third"]
    x = np.arange(3)
    for i, t in enumerate((1, 2)):
        vals = [100 * (am.space["thirds"][t][k] or 0) for k in labels]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.34, color=TEAM[t], label=NAME[t])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of space controlled", color=MUTED, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9, ncol=2, loc="upper right")
    fig.tight_layout()
    return fig


def fig_line_breaks(am):
    fig, ax = _pitch()
    pt = am.pass_table
    for _, r in pt.iterrows():
        col = ACCENT if r.line_break else (MUTED if r.completed else BAD)
        lw = 3.0 if r.line_break else 1.4
        ax.annotate("", xy=r.end, xytext=r.start, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls="-" if r.completed else (0, (4, 3)), alpha=0.95))
        ax.scatter(*r.start, s=150, color=TEAM[int(r.team)], edgecolor=BG, linewidths=1.2, zorder=6)
        ax.text(r.start[0], r.start[1], str(int(r["pass"])), color="white", fontsize=7.5, ha="center", va="center",
                fontweight="bold", zorder=7)
    ax.text(2, 4, "Yellow: breaks at least two opponents with 5 m or more gained", color=ACCENT, fontsize=10, zorder=8,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.85))
    return fig


def fig_press_timeline(am):
    fig, ax = plt.subplots(figsize=(9, 3.0), facecolor=BG)
    _axes_style(ax, "time (s)", "nearest defender to ball (m)")
    t = np.arange(am.n) / am.fps
    d = np.asarray(am.m.press["d_min"], dtype=float)
    team = np.asarray(am.m.press["team"], dtype=int)
    for k in (1, 2):
        ax.plot(t, np.where(team == k, d, np.nan), color=TEAM[k], lw=2.0, label=f"{NAME[k]} pressing")
    ax.axhline(HIGH_PRESS_M, color=ACCENT, lw=1.2, ls="--")
    ax.text(t[-1], HIGH_PRESS_M + 0.5, "4.5 m", color=ACCENT, fontsize=9, ha="right")
    for _, e in am.press_events.iterrows():
        ax.axvspan(e.start_s, e.start_s + e.duration_s, color=ACCENT, alpha=0.18)
    ax.set_ylim(0, min(40, np.nanmax(d) + 2) if np.any(~np.isnan(d)) else 40)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9, ncol=2, loc="upper right")
    fig.tight_layout()
    return fig


def fig_line_speed(am):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.8), facecolor=BG, sharex=True)
    t = np.arange(am.n) / am.fps
    for ax, k in zip(axes, (1, 2)):
        _axes_style(ax, "time (s)" if k == 2 else "", f"{NAME[k]} line speed (m/s)")
        d = am.line_speed.get(k)
        if d is None:
            ax.text(0.5, 0.5, "not enough frames with a clear shape", transform=ax.transAxes, color=MUTED, ha="center")
            continue
        v = d["v"]
        ax.axhline(0, color=GRID, lw=1)
        ax.fill_between(t, 0, v, where=v >= 0, color=TEAM[k], alpha=0.35)
        ax.fill_between(t, 0, v, where=v < 0, color=MUTED, alpha=0.25)
        ax.plot(t, v, color=TEAM[k], lw=1.8)
        ax.text(0.99, 0.9, f"sync {d['sync']:.2f}", transform=ax.transAxes, color=TEXT, ha="right", va="top", fontsize=11,
                fontweight="bold")
    fig.tight_layout()
    return fig


def fig_phases(am):
    fig, ax = plt.subplots(figsize=(9, 2.4), facecolor=BG)
    _axes_style(ax, "seconds in possession")
    cols = ["#5B7BB5", "#9BB4DD", ACCENT]
    for i, t in enumerate((2, 1)):
        left = 0.0
        for p, c in zip(PHASES, cols):
            v = am.phases["seconds"][t][p]
            ax.barh(i, v, left=left, color=c, height=0.55, label=p if i == 0 else None)
            if v >= 1.2:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", color="#0B1220", fontsize=9, fontweight="bold")
            left += v
    ax.set_yticks([0, 1], [NAME[2], NAME[1]])
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.tight_layout()
    return fig


def fig_xt(am, team):
    """Threat surface in the team's attacking direction, with each completed pass coloured by xT gained."""
    fig, ax = _pitch(f"{NAME[team]} expected threat")
    if am.xt is not None:
        grid = am.xt.copy()
        if not am.defends_left[team]:
            grid = grid[::-1, ::-1]
        ax.imshow(grid, extent=[0, L, W, 0], cmap=LinearSegmentedColormap.from_list("xt", [PANEL, "#8B5CF6", ACCENT]),
                  alpha=0.55, zorder=1, aspect="auto", vmin=0, vmax=float(am.xt.max()) * 0.6, interpolation="bilinear")
    pt = am.pass_table
    for _, r in pt[(pt.team == team)].iterrows():
        if r.completed:
            g = r.xt_gain
            col = GOOD if g > 0 else BAD
            lw = 1.5 + min(abs(g) * 250, 4)
        else:
            col, lw = MUTED, 1.2
        ax.annotate("", xy=r.end, xytext=r.start, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls="-" if r.completed else (0, (4, 3)), alpha=0.95))
    ax.text(2, 4, "Green: threat gained. Red: threat lost. Grey dashed: incomplete.", color=TEXT, fontsize=10, zorder=8,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.85))
    return fig
