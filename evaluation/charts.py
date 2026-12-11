"""Figures for the Evaluation tab, in the dashboard palette."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, PANEL, GRID, TXT, TXT2 = "#111B2E", "#0E182A", "#223455", "#EAF0F8", "#A3B4CC"
GOOD, BAD, YEL = "#3DDC84", "#FF5A5F", "#FFD21F"


def _style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color("#2A3E63")
    ax.tick_params(colors=TXT2, labelsize=9)


def fig_pass_timeline(res, tol_index=0):
    """Hand-labelled passes on the top row, detected passes on the bottom, lines for matches."""
    m = res["passes"][tol_index]
    gt, pred = res["labelled_passes"], res["predicted_passes"]
    fig, ax = plt.subplots(figsize=(11, 2.9), facecolor=BG)
    _style(ax)
    matched_p = {x["pred"] for x in m["matches"]}
    matched_g = {x["gt"] for x in m["matches"]}
    for x in m["matches"]:
        ax.plot([gt[x["gt"]]["time_s"], pred[x["pred"]]["time_s"]], [1, 0], color=GOOD, lw=1.2, alpha=0.8)
    ax.scatter([g["time_s"] for i, g in enumerate(gt) if i in matched_g], [1] * len(matched_g), color=GOOD, s=60, zorder=3)
    ax.scatter([g["time_s"] for i, g in enumerate(gt) if i not in matched_g], [1] * (len(gt) - len(matched_g)),
               color=BAD, s=60, marker="X", zorder=3)
    ax.scatter([p["time_s"] for i, p in enumerate(pred) if i in matched_p], [0] * len(matched_p), color=GOOD, s=60, zorder=3)
    ax.scatter([p["time_s"] for i, p in enumerate(pred) if i not in matched_p], [0] * (len(pred) - len(matched_p)),
               color=YEL, s=60, marker="D", zorder=3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Detected", "Hand-labelled"], color=TXT)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Clip time (s)", color=TXT2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.text(0.995, 1.04, "green: matched    red X: missed pass    yellow diamond: extra detection", transform=ax.transAxes,
            ha="right", color=TXT2, fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_confusion(p):
    c = p["confusion"]
    cols = ["team_1", "team_2", "other_or_unknown", "missed"]
    names = ["Team 1", "Team 2", "Other", "Not detected"]
    rows = ["1", "2"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6), facecolor=BG)
    _style(ax)
    data = [[c[r][k] for k in cols] for r in rows]
    mx = max(max(r) for r in data) or 1
    ax.imshow(data, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("h", [PANEL, "#2B5BA8", YEL]), vmin=0, vmax=mx, aspect="auto")
    for i, r in enumerate(data):
        for j, v in enumerate(r):
            ax.text(j, i, str(v), ha="center", va="center", color=TXT, fontsize=13, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, color=TXT2)
    ax.set_yticks(range(2))
    ax.set_yticklabels(["Labelled team 1", "Labelled team 2"], color=TXT)
    ax.xaxis.tick_top()
    ax.set_xlabel("What the pipeline said", color=TXT2)
    ax.xaxis.set_label_position("bottom")
    fig.tight_layout()
    return fig
