"""
Pitchsight — Tactical Football Match Intelligence Platform.
Architectural, ultra-minimal dark analytics workspace designed for clarity and precision.
No sidebar — unified top bar, bespoke telemetry components, and instant match switching.
"""

import os
import tempfile
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import importlib.util

# Hosted demo: no ultralytics/torch installed (or FT_DEMO=1), so only the pre-computed results are shown.
DEMO_MODE = os.environ.get("FT_DEMO") == "1" or importlib.util.find_spec("ultralytics") is None

from src.analysis.heatmap import SpatialAnalytics
from src.analysis.events import MatchEventEngine
from src.analysis.tactical_physical import (
    PhysicalPerformanceEngine,
    TacticalDynamicsEngine,
    SPEED_ZONES,
    render_player_speed_chart,
    render_tactical_shape_chart,
    render_pressing_chart,
)
from src.analysis.report_generator import MatchScoutingReportGenerator
from src.homography.pitch_view import PitchView2D


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Pitchsight · Tactical analysis",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =============================================================================
# DESIGN SYSTEM — OBSIDIAN PITCH STUDIO (Minimalist Editorial Dark UI)
# =============================================================================
_THEME_CSS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "theme.css")
with open(_THEME_CSS, encoding="utf-8") as _f:
    st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)


# =============================================================================
# UI COMPONENT RENDERERS
# =============================================================================
def render_kpi_strip(items: List[Tuple[str, str, str, Optional[str]]]):
    """Renders a unified 4-column architectural KPI strip with hairline dividers."""
    cells = []
    for label, value, sub, dot_cls in items:
        dot_html = f'<span class="dot {dot_cls}"></span>' if dot_cls else ""
        cells.append(
            f'<div class="kpi-cell">'
            f'<div class="kpi-label">{dot_html}{label}</div>'
            f'<div class="kpi-val">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_section_header(num: str, title: str, subtitle: str = "", tight: bool = False):
    cls = "sec-head sec-head-tight" if tight else "sec-head"
    sub_html = f'<span class="sec-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="sec-left"><span class="sec-num">{num}</span><span class="sec-title">{title}</span></div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_panel_label(title: str, meta: str = ""):
    meta_html = f'<span class="panel-meta">{meta}</span>' if meta else ""
    st.markdown(f'<div class="panel-label"><span>{title}</span>{meta_html}</div>', unsafe_allow_html=True)


def render_distribution_strip(blocks: List[Tuple[str, List[Tuple[str, float, str]]]]):
    """Renders 1 or 2 sleek spatial distribution bar cards side-by-side."""
    cols = f"repeat({len(blocks)}, minmax(0, 1fr))"
    cards = []
    for title, segs in blocks:
        bars = "".join(
            f'<div style="width:{max(1.0, val)}%; background:{col}; border-radius:2px;"></div>'
            for _, val, col in segs
        )
        legends = "".join(
            f'<span>{lbl} <strong>{val:.0f}%</strong></span>'
            for lbl, val, _ in segs
        )
        cards.append(
            f'<div class="dist-card">'
            f'<div class="dist-head">{title}</div>'
            f'<div class="dist-bar">{bars}</div>'
            f'<div class="dist-legend">{legends}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="dist-row" style="grid-template-columns:{cols};">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_speed_zone_panel(profile: Dict):
    """Renders a sleek vertical FIFA 5-zone speed panel + detected sprint bursts."""
    rows_html = []
    for name, lo, hi, col in SPEED_ZONES:
        dist = profile["zone_distance_m"].get(name, 0.0)
        pct = profile["zone_pct"].get(name, 0.0)
        rng = f"≥{int(lo)}" if hi >= 90 else f"{int(lo)}–{int(hi)}"
        rows_html.append(
            f'<div class="sz-row">'
            f'<div class="sz-row-top">'
            f'<span class="sz-lbl"><span style="width:7px;height:7px;border-radius:50%;background:{col};display:inline-block;"></span>{name} <span class="sz-pct">({rng} km/h)</span></span>'
            f'<span class="sz-val">{dist:.1f} m <span class="sz-pct">· {pct:.0f}%</span></span>'
            f'</div>'
            f'<div class="sz-track"><div class="sz-fill" style="width:{min(100.0, pct)}%;background:{col};"></div></div>'
            f'</div>'
        )

    sprints = profile.get("sprint_events", [])
    if sprints:
        chips = "".join(
            f'<span class="sz-chip">{s0:.1f}–{s1:.1f}s · {pk:.1f} km/h</span>'
            for s0, s1, pk in sprints
        )
        sp_html = f'<div class="sz-sprints"><div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;color:#64748B;font-weight:600;margin-bottom:2px;">Detected Sprint Bursts ({len(sprints)})</div>{chips}</div>'
    else:
        sp_html = '<div class="sz-sprints"><span style="color:#5A6273;">No sustained sprint bursts (≥ 21 km/h for ≥ 0.4s) in this clip.</span></div>'

    st.markdown(
        f'<div class="sz-card">'
        f'<div class="dist-head" style="margin-bottom:12px;">FIFA 5-Zone Intensity Breakdown</div>'
        f'{"".join(rows_html)}'
        f'{sp_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_passes_table_html(all_passes: List[Dict], active_pass_num: Optional[int] = None):
    """Renders the Complete Pass Telemetry Log as a bespoke HTML table."""
    max_len = max((p["length_m"] for p in all_passes), default=50.0) or 50.0
    body = []
    for p in all_passes:
        is_ok = bool(p["is_completed"])
        dot_c = "dot-home" if p["team_id"] == 0 else "dot-away"
        t_lbl = "Home" if p["team_id"] == 0 else "Away"
        pill = '<span class="obs-pill obs-pill-ok">Completed</span>' if is_ok else '<span class="obs-pill obs-pill-miss">Intercepted</span>'
        p_from = p.get("player_tag") or f"#{p['player_id']}"
        p_to = p.get("target_tag") or f"#{p['target_id']}"
        to_txt = p_to if is_ok else f"{p_to} <span class='obs-muted'>(Opp)</span>"
        bar_w = min(100.0, (p["length_m"] / max_len) * 100.0)
        bar_c = "#3DDC84" if is_ok else "#E5484D"
        tr_cls = ' class="row-active"' if p["pass_number"] == active_pass_num else ""
        body.append(
            f'<tr{tr_cls}>'
            f'<td class="obs-rank">#{p["pass_number"]:02d}</td>'
            f'<td class="obs-muted">{p["time_sec"]:.1f}s – {p["end_time_sec"]:.1f}s</td>'
            f'<td><span class="obs-team"><span class="dot {dot_c}"></span>T{p["team_id"]} {t_lbl}</span></td>'
            f'<td><span class="obs-player">{p_from}</span></td>'
            f'<td>{to_txt}</td>'
            f'<td>{pill}</td>'
            f'<td><span class="obs-pill obs-pill-tag">{p["subtype"]}</span></td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span>{p["length_m"]:.1f} m</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{bar_w:.0f}%;background:{bar_c};"></div></div></div></td>'
            f'<td class="obs-num">{p["avg_speed_kmh"]:.1f}</td>'
            f'<td class="obs-num" style="color:#94A3B8;">{p["peak_speed_kmh"]:.1f}</td>'
            f'<td class="obs-num" style="color:#94A3B8;">{p["duration_sec"]:.2f}s</td>'
            f'<td style="color:#94A3B8;font-size:0.75rem;">{p["zone"]}</td>'
            f'</tr>'
        )
    st.markdown(
        '<div class="obs-table-wrap"><div class="obs-table-scroll" style="max-height:520px;">'
        '<table class="obs-table"><thead><tr>'
        '<th>Pass</th><th>Window</th><th>Team</th><th>From</th><th>To</th>'
        '<th>Outcome</th><th>Type</th><th class="num-h">Length</th>'
        '<th class="num-h">Avg km/h</th><th class="num-h">Peak km/h</th>'
        '<th class="num-h">Time</th><th>Target Zone</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


def render_physical_leaderboard_html(rows: List[Dict], active_pid: Optional[int] = None):
    """Renders the Match Physical Leaderboard as a HTML table with micro-bars."""
    max_dist = max((r["Distance (m)"] for r in rows), default=80.0) or 80.0
    max_top = max((r["Top Speed (km/h)"] for r in rows), default=30.0) or 30.0
    max_hsr = max((r["HSR >18 (m)"] for r in rows), default=25.0) or 25.0

    body = []
    for idx, r in enumerate(rows, start=1):
        is_home = "Team 0" in r["Team"]
        dot_c = "dot-home" if is_home else "dot-away"
        t_short = "T0 Home" if is_home else "T1 Away"
        t_bar = "#E5484D" if is_home else "#3B82F6"
        pid_num = r.get("player_id")
        if pid_num is None:
            raw_tok = r["Player"].split()[0].replace("T#", "").replace("#", "")
            pid_num = int(raw_tok) if raw_tok.isdigit() else -1
        tr_cls = ' class="row-active"' if pid_num == active_pid else ""
        rk_cls = "obs-rank obs-rank-top" if idx <= 3 else "obs-rank"
        ocr_pill = (
            '<span style="font-size:0.58rem;padding:1px 4px;border-radius:3px;'
            'background:rgba(61,220,132,0.14);color:#3DDC84;'
            'border:1px solid rgba(16,185,129,0.28);margin-left:5px;letter-spacing:0.04em;">OCR</span>'
            if r.get("jersey_verified")
            else ""
        )

        d_pct = min(100.0, (r["Distance (m)"] / max_dist) * 100.0)
        v_pct = min(100.0, (r["Top Speed (km/h)"] / max_top) * 100.0)
        h_pct = min(100.0, (r["HSR >18 (m)"] / max_hsr) * 100.0) if max_hsr > 0 else 0.0
        sp_cnt = int(r["Sprints"])
        sp_badge = (
            f'<span class="obs-pill obs-pill-ok">{sp_cnt}</span>'
            if sp_cnt > 0 else '<span class="obs-muted">0</span>'
        )
        body.append(
            f'<tr{tr_cls}>'
            f'<td class="{rk_cls}">{idx:02d}</td>'
            f'<td><span class="obs-player"><span class="dot {dot_c}"></span>{r["Player"]}{ocr_pill}</span></td>'
            f'<td><span class="obs-team">{t_short}</span></td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span>{r["Distance (m)"]:.1f} m</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{d_pct:.0f}%;background:{t_bar};"></div></div></div></td>'
            f'<td class="obs-num">{r["Avg Speed (km/h)"]:.1f}</td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span style="color:#F8FAFC;font-weight:600;">{r["Top Speed (km/h)"]:.1f}</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{v_pct:.0f}%;background:#3DDC84;"></div></div></div></td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span>{r["HSR >18 (m)"]:.1f} m</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{h_pct:.0f}%;background:#FFD21F;"></div></div></div></td>'
            f'<td class="obs-num" style="color:#94A3B8;">{r["Sprint >21 (m)"]:.1f} m</td>'
            f'<td class="obs-num">{sp_badge}</td>'
            f'<td class="obs-num" style="color:#94A3B8;">{r["Peak Accel (m/s²)"]:.2f}</td>'
            f'</tr>'
        )
    st.markdown(
        '<div class="obs-table-wrap"><div class="obs-table-scroll" style="max-height:520px;">'
        '<table class="obs-table"><thead><tr>'
        '<th>#</th><th>Player</th><th>Team</th><th class="num-h">Distance</th>'
        '<th class="num-h">Avg km/h</th><th class="num-h">Top km/h</th>'
        '<th class="num-h">HSR &gt;18</th><th class="num-h">Sprint &gt;21</th>'
        '<th class="num-h">Sprints</th><th class="num-h">Peak m/s²</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


def render_spatial_summary_html(rows: List[Dict]):
    """Renders the Spatial Player Dataset in Tab 4 as a HTML table."""
    max_d = max((r["Est. Distance (m)"] for r in rows), default=80.0) or 80.0
    body = []
    for r in rows:
        is_home = r["Team"] == "Team 0"
        dot_c = "dot-home" if is_home else "dot-away"
        t_bar = "#E5484D" if is_home else "#3B82F6"
        d_pct = min(100.0, (r["Est. Distance (m)"] / max_d) * 100.0)
        pres = float(r["Pitch Presence (%)"])
        body.append(
            f'<tr>'
            f'<td><span class="obs-player"><span class="dot {dot_c}"></span>{r["Player ID"]}</span></td>'
            f'<td><span class="obs-team">{"Home" if is_home else "Away"}</span></td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span>{pres:.0f}%</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{min(100.0, pres):.0f}%;background:#64748B;"></div></div></div></td>'
            f'<td class="obs-num"><div class="obs-bar-cell"><span>{r["Est. Distance (m)"]:.1f} m</span><div class="obs-bar-track"><div class="obs-bar-fill" style="width:{d_pct:.0f}%;background:{t_bar};"></div></div></div></td>'
            f'<td class="obs-num">{r["Avg Speed (km/h)"]:.1f}</td>'
            f'<td class="obs-num" style="color:#3DDC84;">{r.get("Top Speed (km/h)", 0.0):.1f}</td>'
            f'<td style="color:#94A3B8;font-size:0.74rem;">{r["Tactical Zone"]}</td>'
            f'</tr>'
        )
    st.markdown(
        '<div class="obs-table-wrap"><div class="obs-table-scroll" style="max-height:360px;">'
        '<table class="obs-table"><thead><tr>'
        '<th>Player</th><th>Team</th><th class="num-h">Presence</th>'
        '<th class="num-h">Distance</th><th class="num-h">Avg km/h</th>'
        '<th class="num-h">Top km/h</th><th>Tactical Role</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


def render_possession_bar(poss: Dict):
    p0 = poss["team0_possession_pct"]
    p1 = poss["team1_possession_pct"]
    st.markdown(f"""
    <div class="poss-card">
        <div class="poss-top">
            <div class="poss-team">
                <span class="poss-name"><span class="dot dot-home"></span>Team 0 · Home</span>
                <span class="poss-pct">{p0:.1f}%</span>
                <span class="poss-detail">{poss['team0_possession_sec']}s · {poss['team0_passes']}/{poss['team0_passes_attempted']} passes</span>
            </div>
            <div class="poss-team">
                <span class="poss-detail">{poss['team1_passes']}/{poss['team1_passes_attempted']} passes · {poss['team1_possession_sec']}s</span>
                <span class="poss-pct">{p1:.1f}%</span>
                <span class="poss-name">Team 1 · Away<span class="dot dot-away"></span></span>
            </div>
        </div>
        <div class="poss-track">
            <div class="poss-fill-home" style="width:{p0}%;"></div>
            <div class="poss-fill-away" style="width:{p1}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_pass_telemetry_card(p: Dict):
    is_ok = bool(p["is_completed"])
    pill_cls = "pill-ok" if is_ok else "pill-miss"
    pill_txt = "COMPLETED" if is_ok else "INTERCEPTED"
    t_dot = "dot-home" if p["team_id"] == 0 else "dot-away"
    t_name = "Team 0 (Home)" if p["team_id"] == 0 else "Team 1 (Away)"
    arrow = "→" if is_ok else "✕"
    p_from = p.get("player_tag") or f"#{p['player_id']}"
    p_to = p.get("target_tag") or f"#{p['target_id']}"
    target_lbl = f"Player {p_to}" if is_ok else f"Intercepted by {p_to}"

    st.markdown(f"""
    <div class="tele-card">
        <div class="tele-head">
            <span class="tele-id">PASS #{p['pass_number']:02d} &nbsp;·&nbsp; {p['time_sec']:.1f}s – {p['end_time_sec']:.1f}s</span>
            <span class="status-pill {pill_cls}">{pill_txt}</span>
        </div>
        <div class="tele-route">
            <div class="tele-players">
                <span class="dot {t_dot}"></span>
                <span>Player {p_from}</span>
                <span class="tele-arrow">{arrow}</span>
                <span>{target_lbl}</span>
            </div>
            <div class="tele-meta">
                <span>{t_name}</span>
                <span>·</span>
                <span>{p['subtype']}</span>
                <span>·</span>
                <span>{p['start_zone']} to {p['zone']}</span>
            </div>
        </div>
        <div class="tele-grid">
            <div class="tele-stat">
                <div class="tele-stat-lbl">Pass Length</div>
                <div class="tele-stat-val">{p['length_m']:.1f} m</div>
                <div class="tele-stat-sub">Arc {p['arc_length_m']:.1f} m</div>
            </div>
            <div class="tele-stat">
                <div class="tele-stat-lbl">Avg Ball Speed</div>
                <div class="tele-stat-val">{p['avg_speed_kmh']:.0f} km/h</div>
                <div class="tele-stat-sub">Peak {p['peak_speed_kmh']:.0f} km/h ({p['avg_speed_ms']:.1f} m/s)</div>
            </div>
            <div class="tele-stat">
                <div class="tele-stat-lbl">Flight Time</div>
                <div class="tele-stat-val">{p['duration_sec']:.2f} s</div>
                <div class="tele-stat-sub">Frames {p['frame']}–{p['end_frame']}</div>
            </div>
            <div class="tele-stat">
                <div class="tele-stat-lbl">Forward Gain</div>
                <div class="tele-stat-val">{p['forward_gain_m']:+.1f} m</div>
                <div class="tele-stat-sub">Attacking progression</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# SESSION STATE & INSTANT PRE-COMPUTED LOAD
# =============================================================================
def load_match_data(match_key: str):
    if match_key == "sample2":
        spatial_json = "output_sample2/spatial_data.json"
        video_file = "output_sample2/analyzed_match.mp4"
        homog_file = "output_sample2/homography_verification.png"
        ocr_file = "output_sample2/jersey_ocr_verification.png"
    else:
        spatial_json = "output/spatial_data.json"
        video_file = "output/analyzed_match.mp4"
        homog_file = "output/homography_verification.png"
        ocr_file = "output/jersey_ocr_verification.png"

    if os.path.exists(spatial_json):
        try:
            sa = SpatialAnalytics.load_from_json(spatial_json)
            sa.enforce_team_squad_limits(max_players_per_team=11)
            pv = PitchView2D(pitch_width=1050, pitch_height=680)
            return {
                "spatial_analytics": sa,
                "pitch_view": pv,
                "output_video_path": video_file if os.path.exists(video_file) else None,
                "homography_verification_path": homog_file if os.path.exists(homog_file) else None,
                "jersey_ocr_verification_path": ocr_file if os.path.exists(ocr_file) else None,
                "total_players": len(sa.player_tracks),
                "video_info": {
                    "width": sa.width,
                    "height": sa.height,
                    "total_frames": sa.total_processed_frames,
                },
            }
        except Exception:
            pass
    return None


def init_session():
    if "current_match" not in st.session_state:
        st.session_state["current_match"] = "sample1"
    if "results" not in st.session_state or st.session_state["results"] is None:
        st.session_state["results"] = load_match_data(st.session_state["current_match"])


init_session()


# =============================================================================
# UNIFIED SINGLE-ROW TOP NAVIGATION BAR
# =============================================================================
bar_brand, bar_match, bar_model, bar_upload = st.columns(
    [3.3, 2.2, 1.4, 1.3], vertical_alignment="center"
)

with bar_brand:
    st.markdown("""
    <div class="bug">
        <div class="bug-name">Pitchsight</div>
        <div class="bug-tag">Tactical match analysis</div>
    </div>
    """, unsafe_allow_html=True)

with bar_match:
    match_labels = {"sample1": "Clip 1 · sample.mp4"}
    if os.path.exists("output_sample2/spatial_data.json"):
        match_labels["sample2"] = "Clip 2 · sample2.mp4"
    match_keys = list(match_labels.keys())
    cur_match = st.session_state.get("current_match", "sample1")
    selected_match_idx = match_keys.index(cur_match) if cur_match in match_keys else 0

    chosen_match = st.selectbox(
        "Match Footage",
        options=match_keys,
        index=selected_match_idx,
        format_func=lambda k: match_labels[k],
        label_visibility="collapsed",
    )
    if chosen_match != st.session_state.get("current_match"):
        st.session_state["current_match"] = chosen_match
        st.session_state["results"] = load_match_data(chosen_match)
        st.session_state.pop("pass_sel_num", None)
        st.session_state.pop("scouting_report_bundle", None)
        st.rerun()

with bar_model:
    model_choice = st.selectbox(
        "Detection Model",
        ["YOLO11m", "YOLOv8m"],
        index=0,
        help="Detection backbone used when running full video analysis",
        label_visibility="collapsed",
    )
    selected_model_path = "weights/yolo11m.pt" if "11" in model_choice else "weights/yolov8m.pt"

run_btn = False
with bar_upload:
  if DEMO_MODE:
    st.caption("Hosted demo: showing pre-computed results")
  else:
    with st.popover("Upload / Run", width="stretch"):
        st.markdown("**Run Video Analysis**")
        st.caption("Upload custom match footage or re-run the full CV pipeline on the active clip.")
        uploaded_custom = st.file_uploader("Match Video (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"])

        target_video = "data/sample_videos/sample2.mp4" if chosen_match == "sample2" else "data/sample_videos/sample.mp4"
        output_dest = "output_sample2" if chosen_match == "sample2" else "output"
        if uploaded_custom is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_custom.read())
            target_video = tfile.name
            output_dest = "output_custom"

        run_btn = st.button("Run Full Pipeline", type="primary", width="stretch")

st.markdown('<div class="top-hairline"></div>', unsafe_allow_html=True)

# ----------------- RE-RUN ANALYSIS IF TRIGGERED -----------------
if "run_btn" in locals() and run_btn:
    prog_bar = st.progress(0)
    status_box = st.empty()

    def progress_callback(c, t, msg):
        pct = min(1.0, max(0.0, c / t))
        prog_bar.progress(pct)
        status_box.caption(f"{msg} ({int(pct * 100)}%)")

    try:
        with st.spinner("Running high-resolution detection, GMC BoT-SORT tracking, and ball telemetry..."):
            from main import run_pipeline
            pipeline_res = run_pipeline(
                video_path=target_video,
                output_dir=output_dest,
                max_frames=0,
                model_name=selected_model_path,
                confidence=0.14,
                imgsz=1280,
                progress_callback=progress_callback,
            )
            st.session_state["results"] = pipeline_res
            prog_bar.empty()
            status_box.empty()
            st.success("Analysis completed across all frames.")
            st.rerun()
    except Exception as e:
        st.error(f"Error during video processing: {e}")


# =============================================================================
# MAIN WORKSPACE
# =============================================================================
results = st.session_state.get("results")
if results is None or results.get("spatial_analytics") is None:
    st.info("No match dataset loaded. Open Upload / Run in the top bar to process a video.")
    st.stop()

spatial_analytics: SpatialAnalytics = results["spatial_analytics"]
pitch_view: PitchView2D = results.get("pitch_view") or PitchView2D(1050, 680)
avg_pos_2d = spatial_analytics.get_average_positions_2d(min_frames=1, max_per_team=11)
player_labels = spatial_analytics.get_player_label_map()

# Shared Phase 2 & Phase 3 engines (computed once per rerun)
event_engine = MatchEventEngine(spatial_analytics, fps=25.0)
physical_engine = PhysicalPerformanceEngine(spatial_analytics, fps=25.0)
tactical_engine = TacticalDynamicsEngine(spatial_analytics, event_engine=event_engine, fps=25.0)

tab_team, tab_events, tab_player, tab_media, tab_board, tab_adv, tab_eval = st.tabs([
    "Team shape",
    "Pass lab",
    "Player lens",
    "Match brief",
    "Build-up and press",
    "Advanced metrics",
    "Evaluation",
])


# =============================================================================
# TAB 1: TEAM TACTICAL ANALYTICS
# =============================================================================
with tab_team:
    total_f = max(1, spatial_analytics.total_processed_frames)
    ball_cov = min(100.0, 100.0 * len(spatial_analytics.ball_track) / total_f)
    t_row_l, t_row_r = st.columns([2.2, 2.0], vertical_alignment="center")
    with t_row_l:
        team_view_mode = st.radio(
            "Team Perspective",
            ["Team 0 (Home)", "Team 1 (Away)", "Comparative 11v11"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with t_row_r:
        cal_m = spatial_analytics.metric_calibration or {}
        if spatial_analytics.has_homography():
            re_px = cal_m.get("median_reproj_err_px")
            cal_tag = f"FIFA Homography · {re_px:.2f}px err" if re_px is not None else "FIFA Keypoint Homography"
        elif spatial_analytics.has_metric_calibration():
            cal_tag = "Optical GMC · FIFA Calibrated"
        else:
            cal_tag = "2D Perspective Est."
        ocr_suffix = (
            f" &nbsp;·&nbsp; {len(spatial_analytics.player_jerseys)} OCR IDs"
            if spatial_analytics.has_jersey_ocr()
            else ""
        )
        st.markdown(
            f'<div class="meta-pill"><span class="dot dot-accent"></span>'
            f'{total_f / 25.0:.1f}s &nbsp;·&nbsp; {ball_cov:.0f}% ball lock &nbsp;·&nbsp; {cal_tag}{ocr_suffix}</div>',
            unsafe_allow_html=True,
        )

    if "Comparative" in team_view_mode:
        t0 = spatial_analytics.get_team_metrics(0, min_frames=1)
        t1 = spatial_analytics.get_team_metrics(1, min_frames=1)

        render_kpi_strip([
            ("Team 0 Squad", f"{t0['player_count']}", "1 GK + 10 Outfield · Home", "dot-home"),
            ("Team 0 Compactness", f"{t0['team_depth_m']} m", f"Width {t0['team_width_m']} m", "dot-home"),
            ("Team 1 Squad", f"{t1['player_count']}", "1 GK + 10 Outfield · Away", "dot-away"),
            ("Team 1 Compactness", f"{t1['team_depth_m']} m", f"Width {t1['team_width_m']} m", "dot-away"),
        ])

        t_left, t_right = st.columns(2, gap="medium")
        with t_left:
            render_panel_label("Average 2D Formations", "11 vs 11 · FIFA 105×68m")
            all_form = pitch_view.draw_2d_formations(
                avg_pos_2d, spatial_analytics.player_teams, player_labels=player_labels
            )
            st.image(cv2.cvtColor(all_form, cv2.COLOR_BGR2RGB), width="stretch")

        with t_right:
            render_panel_label("Collective Pitch Heatmap", "All tracked players")
            all_heat = pitch_view.generate_2d_heatmap(
                spatial_analytics.get_2d_positions(min_frames=1), sigma=28.0
            )
            st.image(cv2.cvtColor(all_heat, cv2.COLOR_BGR2RGB), width="stretch")

        # ---- Phase 3: Comparative Tactical Shape Dynamics & Pressing ----
        td0, td1 = tactical_engine.summary[0], tactical_engine.summary[1]
        render_section_header(
            "02",
            "Structural Dynamics & Pressing Intensity",
            "Time-series defensive line height, outfield compactness, and nearest-opponent ball pressure",
        )
        render_kpi_strip([
            ("Team 0 Def. Line", f"{td0['avg_def_line_m']} m", f"Block {td0['avg_block_length_m']}m · Gap {td0['avg_def_mid_gap_m']}m", "dot-home"),
            ("Team 1 Def. Line", f"{td1['avg_def_line_m']} m", f"Block {td1['avg_block_length_m']}m · Gap {td1['avg_def_mid_gap_m']}m", "dot-away"),
            ("Team 0 Pressing", f"{td0['avg_press_dist_m']} m", f"High press (≤4.5m): {td0['high_press_pct']}%", "dot-home"),
            ("Team 1 Pressing", f"{td1['avg_press_dist_m']} m", f"High press (≤4.5m): {td1['high_press_pct']}%", "dot-away"),
        ])
        dyn_l, dyn_r = st.columns(2, gap="medium")
        with dyn_l:
            st.image(render_tactical_shape_chart(tactical_engine, target_team=None), width="stretch")
        with dyn_r:
            st.image(render_pressing_chart(tactical_engine, target_team=None), width="stretch")

    else:
        target_team = 0 if "Team 0" in team_view_mode else 1
        tm = spatial_analytics.get_team_metrics(target_team, min_frames=1)
        dot_c = "dot-home" if target_team == 0 else "dot-away"
        t_lbl = "Team 0 (Home)" if target_team == 0 else "Team 1 (Away)"

        render_kpi_strip([
            ("Active Squad", f"{tm['player_count']}", f"{t_lbl} · 1 GK + 10 Outfield", dot_c),
            ("Team Centroid", f"{tm['centroid_m'][0]}m, {tm['centroid_m'][1]}m", "Average pitch X / Y anchor", None),
            ("Block Depth", f"{tm['team_depth_m']} m", "Vertical compactness", None),
            ("Block Width", f"{tm['team_width_m']} m", "Horizontal spread", None),
        ])

        t_col1, t_col2 = st.columns(2, gap="medium")
        with t_col1:
            render_panel_label("Tactical Shape & Centroid", t_lbl)
            team_form_img = pitch_view.draw_2d_team_formation(
                target_team, avg_pos_2d, spatial_analytics.player_teams, player_labels=player_labels
            )
            st.image(cv2.cvtColor(team_form_img, cv2.COLOR_BGR2RGB), width="stretch")

        with t_col2:
            render_panel_label("Collective Occupancy Heatmap", t_lbl)
            team_heat_img = pitch_view.generate_2d_heatmap(
                spatial_analytics.get_2d_positions(team_id=target_team, min_frames=1), sigma=28.0
            )
            st.image(cv2.cvtColor(team_heat_img, cv2.COLOR_BGR2RGB), width="stretch")

        bar_col = "#E5484D" if target_team == 0 else "#3B82F6"
        render_distribution_strip([
            ("Channel Preference", [
                ("Left Flank", tm["left_flank_pct"], "rgba(255,255,255,0.22)"),
                ("Central", tm["center_pct"], bar_col),
                ("Right Flank", tm["right_flank_pct"], "rgba(255,255,255,0.45)"),
            ]),
            ("Pitch Depth Distribution", [
                ("Defensive", tm["defensive_pct"], "rgba(255,255,255,0.22)"),
                ("Middle", tm["middle_pct"], bar_col),
                ("Attacking", tm["attacking_pct"], "#3DDC84"),
            ]),
        ])

        # ---- Phase 3: Team Structural Dynamics & Pressing ----
        td_s = tactical_engine.summary[target_team]
        phys_t = physical_engine.get_team_physical_summary(target_team)
        render_section_header(
            "02",
            f"{t_lbl} — Structural Dynamics & Pressing",
            f"Team distance {phys_t['total_distance_m']}m · HSR {phys_t['hsr_distance_m']}m · {phys_t['total_sprints']} sprints",
        )
        render_kpi_strip([
            ("Defensive Line", f"{td_s['avg_def_line_m']} m", "Mean height from own goal", dot_c),
            ("Outfield Block", f"{td_s['avg_block_length_m']} m", f"Avg width {td_s['avg_block_width_m']} m", None),
            ("Def–Mid Gap", f"{td_s['avg_def_mid_gap_m']} m", "Vertical line separation", None),
            ("Press Distance", f"{td_s['avg_press_dist_m']} m", f"High press (≤4.5m): {td_s['high_press_pct']}%", "dot-accent"),
        ])
        dyn_l, dyn_r = st.columns(2, gap="medium")
        with dyn_l:
            st.image(render_tactical_shape_chart(tactical_engine, target_team=target_team), width="stretch")
        with dyn_r:
            st.image(render_pressing_chart(tactical_engine, target_team=target_team), width="stretch")


# =============================================================================
# TAB 2: PASSING & MATCH EVENTS
# =============================================================================
with tab_events:
    poss = event_engine.get_possession_summary()

    render_possession_bar(poss)

    render_kpi_strip([
        ("Total Passes", f"{poss['total_passes']} / {poss['total_passes_attempted']}",
         f"{poss['total_incomplete_passes']} intercepted or incomplete", "dot-accent"),
        ("Pass Accuracy", f"{poss['total_pass_accuracy']}%",
         f"Home {poss['team0_pass_accuracy']}% · Away {poss['team1_pass_accuracy']}%", None),
        ("Avg Pass Length", f"{poss['avg_pass_length_m']} m",
         "Calibrated on FIFA 105×68m pitch", None),
        ("Avg Ball Speed", f"{poss['avg_pass_speed_kmh']} km/h",
         "Kick-to-reception flight velocity", None),
    ])

    all_passes = event_engine.all_passes
    if not all_passes:
        st.info("No passes detected in this clip.")
    else:
        render_section_header(
            "01",
            "Pass-by-Pass Tactical Inspector",
            "Freeze-frame 2D pitch state paired with broadcast verification",
            tight=True,
        )

        # Clean single-row toolbar: Team | Outcome | Prev | Pass Selector | Next
        c_team, c_out, c_prev, c_sel, c_next = st.columns(
            [1.15, 1.15, 0.36, 3.05, 0.36], vertical_alignment="bottom"
        )
        with c_team:
            pass_team_filter = st.selectbox(
                "Team",
                ["All Teams", "Team 0 (Home)", "Team 1 (Away)"],
                key="pass_team_filter",
            )
        with c_out:
            pass_outcome_filter = st.selectbox(
                "Outcome",
                ["All Outcomes", "Completed", "Incomplete"],
                key="pass_outcome_filter",
            )

        filtered_passes = [
            p for p in all_passes
            if (
                pass_team_filter == "All Teams"
                or (p["team_id"] == 0 and "Team 0" in pass_team_filter)
                or (p["team_id"] == 1 and "Team 1" in pass_team_filter)
            )
            and (
                pass_outcome_filter == "All Outcomes"
                or (p["is_completed"] and pass_outcome_filter == "Completed")
                or ((not p["is_completed"]) and pass_outcome_filter == "Incomplete")
            )
        ]

        if not filtered_passes:
            st.warning("No passes match the active filter combination.")
        else:
            def _fmt_pass(p: Dict) -> str:
                p_from = p.get("player_tag") or f"#{p['player_id']}"
                p_to = p.get("target_tag") or f"#{p['target_id']}"
                arrow = f"{p_from} → {p_to}" if p["is_completed"] else f"{p_from} ✕ {p_to}"
                status = "Completed" if p["is_completed"] else "Intercepted"
                return f"Pass #{p['pass_number']:02d}  ·  {p['time_sec']:.1f}s  ·  T{p['team_id']} {arrow}  ·  {status}  ·  {p['length_m']}m  ·  {p['avg_speed_kmh']:.0f} km/h"

            pass_by_num = {p["pass_number"]: p for p in filtered_passes}
            nums = list(pass_by_num.keys())
            if st.session_state.get("pass_sel_num") not in pass_by_num:
                st.session_state["pass_sel_num"] = nums[0]

            def _step_pass(delta: int):
                cur = st.session_state.get("pass_sel_num")
                idx = nums.index(cur) if cur in nums else 0
                st.session_state["pass_sel_num"] = nums[(idx + delta) % len(nums)]

            cur_idx = nums.index(st.session_state["pass_sel_num"]) + 1

            with c_prev:
                st.button("←", on_click=_step_pass, args=(-1,), key="pass_prev", help="Previous pass", width="stretch")
            with c_sel:
                sel_num = st.selectbox(
                    f"Inspect Pass ({cur_idx} of {len(nums)})",
                    nums,
                    format_func=lambda n: _fmt_pass(pass_by_num[n]),
                    key="pass_sel_num",
                )
            with c_next:
                st.button("→", on_click=_step_pass, args=(1,), key="pass_next", help="Next pass", width="stretch")

            selected_pass = pass_by_num[sel_num]

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

            col_p2d, col_pinfo = st.columns([1.68, 1.0], gap="medium")
            with col_p2d:
                single_pass_img = pitch_view.draw_2d_single_pass(selected_pass, player_labels=player_labels)
                st.image(cv2.cvtColor(single_pass_img, cv2.COLOR_BGR2RGB), width="stretch")

            with col_pinfo:
                render_pass_telemetry_card(selected_pass)

                v_path = results.get("output_video_path")
                if v_path and os.path.exists(v_path):
                    cap_snap = cv2.VideoCapture(v_path)
                    cap_snap.set(cv2.CAP_PROP_POS_FRAMES, selected_pass["mid_frame"])
                    ok_fr, cam_snap = cap_snap.read()
                    cap_snap.release()
                    if ok_fr and cam_snap is not None:
                        render_panel_label("Broadcast Verification", f"t = {selected_pass['mid_frame']/25.0:.1f}s · Frame {selected_pass['mid_frame']}")
                        st.image(cv2.cvtColor(cam_snap, cv2.COLOR_BGR2RGB), width="stretch")

        # ---------------- 02 / ALL PASSES OVERVIEW MAP ----------------
        render_section_header(
            "02",
            "All Passes — Match Overview Map",
            "Numbered circles match Pass # in the log · Green = completed · Dashed red ✕ = intercepted",
        )
        ov_ctrl, ov_spacer = st.columns([1.6, 3.4])
        with ov_ctrl:
            ov_team = st.radio(
                "Overview Filter",
                ["Both Teams", "Team 0 (Home)", "Team 1 (Away)"],
                horizontal=True,
                key="overview_team",
                label_visibility="collapsed",
            )
        ov_filter = None if ov_team == "Both Teams" else (0 if "Team 0" in ov_team else 1)
        ov_img = pitch_view.draw_2d_all_passes_overview(all_passes, team_filter=ov_filter)

        ov_l, ov_c, ov_r = st.columns([0.18, 2.64, 0.18])
        with ov_c:
            st.image(cv2.cvtColor(ov_img, cv2.COLOR_BGR2RGB), width="stretch")

        # ---------------- 03 / COMPLETE PASS LOG TABLE ----------------
        render_section_header(
            "03",
            "Complete Pass Telemetry Log",
            f"{len(all_passes)} passes recorded across the match clip",
        )
        pass_rows = event_engine.get_passes_table()
        if pass_rows:
            pass_df = pd.DataFrame(pass_rows)
            if "Outcome" in pass_df.columns:
                pass_df["Outcome"] = pass_df["Outcome"].str.replace("✅ ", "", regex=False).str.replace("❌ ", "", regex=False)
            active_pnum = selected_pass["pass_number"] if filtered_passes else None
            render_passes_table_html(all_passes, active_pass_num=active_pnum)

            dl_col, _ = st.columns([1.2, 4.8])
            with dl_col:
                st.download_button(
                    "Export Passes CSV",
                    data=pass_df.to_csv(index=False).encode("utf-8"),
                    file_name="pitchsight_passes_report.csv",
                    mime="text/csv",
                    width="stretch",
                )


# =============================================================================
# TAB 3: PLAYER DEEP-DIVE ANALYTICS
# =============================================================================
with tab_player:
    all_pids = sorted(list(avg_pos_2d.keys()))

    if not all_pids:
        st.warning("No tracked players found in active dataset.")
    else:
        col_filter, col_select = st.columns([1.1, 2.4], gap="medium")
        with col_filter:
            team_filter = st.selectbox(
                "Filter Team",
                ["All Teams", "Team 0 (Home)", "Team 1 (Away)"],
                index=0,
            )

        if "Team 0" in team_filter:
            filtered_ids = [p for p in all_pids if spatial_analytics.player_teams.get(p) == 0]
        elif "Team 1" in team_filter:
            filtered_ids = [p for p in all_pids if spatial_analytics.player_teams.get(p) == 1]
        else:
            filtered_ids = all_pids

        with col_select:
            if not filtered_ids:
                st.warning("No players found for this team.")
                selected_pid = None
            else:
                def is_player_gk(pid: int) -> bool:
                    if pid in (1, 13) or str(pid) in ("1", "13"):
                        return True
                    pts = spatial_analytics.player_tracks_2d.get(pid, [])
                    if pts:
                        avg_px = np.mean(pts, axis=0)
                        xm = (avg_px[0] - spatial_analytics.FIELD_X1) * (105.0 / max(1.0, spatial_analytics.FIELD_W))
                        ym = (avg_px[1] - spatial_analytics.FIELD_Y1) * (68.0 / max(1.0, spatial_analytics.FIELD_H))
                        tid = spatial_analytics.player_teams.get(pid, 0)
                        if (tid == 0 and xm <= 16.5 and abs(ym - 34.0) <= 16.0) or (tid == 1 and xm >= 88.5 and abs(ym - 34.0) <= 16.0):
                            return True
                    return False

                def format_player_label(pid: int) -> str:
                    t = spatial_analytics.player_teams.get(pid, 0)
                    t_str = "Team 0 · Home" if t == 0 else "Team 1 · Away"
                    p_tag = spatial_analytics.get_player_tag(pid)
                    ocr_tag = " [OCR]" if pid in spatial_analytics.player_jerseys else ""
                    role = " (GK)" if is_player_gk(pid) else ""
                    return f"Player {p_tag}{role}{ocr_tag}  —  {t_str}"

                selected_pid = st.selectbox(
                    "Select Player",
                    filtered_ids,
                    format_func=format_player_label,
                )

        if selected_pid is not None:
            pm = spatial_analytics.get_player_metrics(selected_pid)
            pp = physical_engine.get_player_profile(selected_pid)
            team_id = pm["team_id"]
            is_keeper = pm.get("is_goalkeeper", is_player_gk(selected_pid))
            p_dot = "dot-home" if team_id == 0 else "dot-away"
            p_tag = spatial_analytics.get_player_tag(selected_pid)
            p_label = f"{p_tag} GK" if is_keeper else p_tag
            if selected_pid in spatial_analytics.player_jerseys:
                j_meta = spatial_analytics.jersey_ocr_meta.get(selected_pid) or {}
                j_conf = int(round(float(j_meta.get("confidence", 0.0)) * 100))
                p_sub = f"Verified Squad {p_tag} (OCR {j_conf}%) · {pm['tactical_zone']}" if j_conf else f"Verified Squad {p_tag} · {pm['tactical_zone']}"
            else:
                p_sub = f"Team {team_id} · {pm['tactical_zone']}"

            render_kpi_strip([
                ("Player Profile", p_label, p_sub, p_dot),
                ("Distance Covered", f"{pm['distance_m']} m", f"{pm['frames_active']} frames · {pm['presence_pct']}% presence", None),
                ("Avg / Top Speed", f"{pp['avg_speed_kmh']} / {pp['top_speed_kmh']} km/h", f"Peak accel {pp['peak_accel_ms2']} m/s²", None),
                ("High-Speed Load", f"{pp['hsr_distance_m']} m HSR", f"{pp['sprint_distance_m']} m sprint · {pp['sprint_count']} sprints", "dot-accent"),
            ])

            p_col1, p_col2 = st.columns(2, gap="medium")
            with p_col1:
                render_panel_label("Movement Trajectory & Anchor", f"Player {p_label}")
                focus_pitch = pitch_view.draw_2d_player_focus(
                    tracker_id=selected_pid,
                    avg_pos_2d=pm["avg_pos_2d"],
                    team_id=team_id,
                    trail_2d=pm["positions_2d"],
                    teammate_positions=None,
                    player_label=spatial_analytics.get_player_tag(selected_pid, prefix_hash=False),
                )
                st.image(cv2.cvtColor(focus_pitch, cv2.COLOR_BGR2RGB), width="stretch")

            with p_col2:
                render_panel_label("Individual Spatial Heatmap", f"Player {p_label}")
                p_heat = pitch_view.generate_2d_heatmap(pm["positions_2d"], sigma=22.0)
                st.image(cv2.cvtColor(p_heat, cv2.COLOR_BGR2RGB), width="stretch")

            bar_col = "#E5484D" if team_id == 0 else "#3B82F6"
            render_distribution_strip([
                ("Pitch Thirds Breakdown", [
                    ("Defensive", pm["defensive_pct"], "rgba(255,255,255,0.22)"),
                    ("Middle Third", pm["middle_pct"], bar_col),
                    ("Attacking", pm["attacking_pct"], "#3DDC84"),
                ]),
            ])

            # ---- Phase 3: Speed Zones & Velocity Profile (Compact Side-by-Side) ----
            cal_m3 = spatial_analytics.metric_calibration or {}
            if spatial_analytics.has_homography():
                re_px3 = cal_m3.get("median_reproj_err_px")
                cal_note = f"FIFA Keypoint Homography ({re_px3:.2f}px err)" if re_px3 is not None else "FIFA Keypoint Homography"
            elif spatial_analytics.has_metric_calibration():
                cal_note = "Optical-Flow GMC + FIFA Height Scale"
            else:
                cal_note = "Smoothed 2D Pitch Scale"
            render_section_header(
                "02",
                "Speed Profile & Intensity Zones",
                f"{cal_note} · HSR > 18 km/h · Sprint ≥ 21 km/h",
            )
            sp_left, sp_right = st.columns([1.35, 1.0], gap="medium")
            with sp_left:
                st.image(render_player_speed_chart(pp, team_id), width="stretch")
            with sp_right:
                render_speed_zone_panel(pp)

            # ---- Phase 3: Match Physical Leaderboard ----
            lb_filter = 0 if "Team 0" in team_filter else (1 if "Team 1" in team_filter else None)
            lb_rows = physical_engine.get_physical_leaderboard(team_filter=lb_filter)
            render_section_header(
                "03",
                "Match Physical Leaderboard",
                f"Active player ({p_tag}) highlighted · {len(lb_rows)} players tracked",
            )
            if lb_rows:
                lb_s1, lb_s2 = st.columns([1.3, 4.7], vertical_alignment="bottom")
                with lb_s1:
                    sort_col = st.selectbox(
                        "Sort Leaderboard",
                        ["Top Speed (km/h)", "Distance (m)", "HSR >18 (m)", "Sprints", "Avg Speed (km/h)"],
                        index=0,
                        key="phys_lb_sort",
                    )
                lb_sorted = sorted(lb_rows, key=lambda r: (-float(r[sort_col]), -float(r["Distance (m)"])))
                render_physical_leaderboard_html(lb_sorted, active_pid=selected_pid)

                lb_df = pd.DataFrame(lb_sorted).drop(columns=["player_id", "jersey_verified"], errors="ignore")
                dl_p, _ = st.columns([1.3, 4.7])
                with dl_p:
                    st.download_button(
                        "Export Physical CSV",
                        data=lb_df.to_csv(index=False).encode("utf-8"),
                        file_name="pitchsight_physical_metrics.csv",
                        mime="text/csv",
                        width="stretch",
                    )


# =============================================================================
# TAB 4: MATCH SCOUTING REPORT & MEDIA
# =============================================================================
with tab_media:
    active_match_title = match_labels.get(chosen_match, "Match Analysis")
    report_gen = MatchScoutingReportGenerator(
        spatial_analytics=spatial_analytics,
        pitch_view=pitch_view,
        event_engine=event_engine,
        physical_engine=physical_engine,
        tactical_engine=tactical_engine,
        match_title=active_match_title,
        output_video_path=results.get("output_video_path"),
        fps=25.0,
    )

    # ---------------- 01 / AUTOMATED EXECUTIVE BRIEF & SCOUTING REPORT ----------------
    render_section_header(
        "01",
        "Automated Match Scouting Dossier",
        "One-click 4-page A4 printable HTML & vector PDF scouting report",
        tight=True,
    )

    exec_insights = report_gen.generate_executive_insights()
    ins_cards = []
    for ins in exec_insights:
        ins_cards.append(
            f'<div class="insight-card" style="border-left-color:{ins["accent"]};">'
            f'<div class="ins-top">'
            f'<span class="ins-tag" style="color:{ins["accent"]};">{ins["tag"]}</span>'
            f'<span class="ins-metric">{ins["metric"]}</span>'
            f'</div>'
            f'<div class="ins-title">{ins["title"]}</div>'
            f'<div class="ins-body">{ins["body"]}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="insights-grid">{"".join(ins_cards)}</div>', unsafe_allow_html=True)

    # Report configuration controls
    rc1, rc2, rc3 = st.columns([1.2, 1.4, 1.8], gap="medium")
    with rc1:
        rep_theme_label = st.selectbox(
            "Report Visual Theme",
            ["Night", "Print"],
            index=0,
            key="report_theme_sel",
            help="Night for screens; Print for ink-friendly A4 paper",
        )
        rep_theme = "light" if rep_theme_label == "Print" else "dark"

    with rc2:
        rep_pids = sorted(list(avg_pos_2d.keys()))
        default_spot = report_gen.pick_default_spotlight_player()
        spot_idx = rep_pids.index(default_spot) if default_spot in rep_pids else 0

        def _fmt_rep_player(pid: int) -> str:
            t_id = spatial_analytics.player_teams.get(pid, 0)
            t_lbl = "T0 Home" if t_id == 0 else "T1 Away"
            p_tag = spatial_analytics.get_player_tag(pid)
            ocr_sfx = " [OCR]" if pid in spatial_analytics.player_jerseys else ""
            p_prof = physical_engine.get_player_profile(pid)
            return f"Player {p_tag}{ocr_sfx} · {t_lbl} ({p_prof['top_speed_kmh']} km/h)"

        rep_spot_pid = (
            st.selectbox(
                "Page 4 Spotlight Player",
                rep_pids,
                index=spot_idx,
                format_func=_fmt_rep_player,
                key=f"report_spot_pid_{chosen_match}",
            )
            if rep_pids
            else None
        )

    with rc3:
        rep_passes = event_engine.all_passes
        if rep_passes:
            rep_pnums = [p["pass_number"] for p in rep_passes]
            rep_pmap = {p["pass_number"]: p for p in rep_passes}
            default_fpass = report_gen.pick_default_featured_pass()
            fpass_idx = rep_pnums.index(default_fpass) if default_fpass in rep_pnums else 0

            def _fmt_rep_pass(num: int) -> str:
                p = rep_pmap[num]
                p_from = p.get("player_tag") or f"#{p['player_id']}"
                p_to = p.get("target_tag") or f"#{p['target_id']}"
                arr = "→" if p["is_completed"] else "✕"
                return f"Pass #{num:02d} · {p_from} {arr} {p_to} · {p['length_m']}m · {p['avg_speed_kmh']:.0f} km/h"

            rep_feat_pnum = st.selectbox(
                "Page 3 Featured Pass",
                rep_pnums,
                index=fpass_idx,
                format_func=_fmt_rep_pass,
                key=f"report_feat_pass_{chosen_match}",
            )
        else:
            rep_feat_pnum = None
            st.selectbox("Page 3 Featured Pass", ["No passes detected"], disabled=True)

    bundle_key = (chosen_match, rep_theme, rep_spot_pid, rep_feat_pnum)
    cached_bundle = st.session_state.get("scouting_report_bundle")
    bundle_ready = cached_bundle is not None and cached_bundle.get("key") == bundle_key

    st.markdown(
        '<div class="report-banner">'
        '<div class="report-banner-left">'
        '<span class="dot dot-accent"></span>'
        '<span><strong>4-Page A4 Dossier Contents:</strong> Executive Brief &amp; Formations · Structural Dynamics &amp; Heatmaps · Passing Network &amp; Log · Speed Zones &amp; Leaderboard</span>'
        '</div>'
        + (
            f'<span class="report-ready-pill">READY · {cached_bundle["pdf_kb"]} KB PDF ({cached_bundle["engine"].upper()})</span>'
            if bundle_ready
            else '<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.69rem;color:#64748B;">Click generate to compile HTML &amp; PDF</span>'
        )
        + '</div>',
        unsafe_allow_html=True,
    )

    act_gen, act_html, act_pdf, _ = st.columns([1.45, 1.35, 1.35, 0.85], gap="small")
    with act_gen:
        gen_clicked = st.button(
            "Generate Scouting Report" if not bundle_ready else "Rebuild Report",
            type="primary",
            width="stretch",
            key="btn_generate_scouting_report",
        )

    if gen_clicked:
        with st.spinner("Compiling 4-page A4 HTML dossier & vector PDF..."):
            html_str = report_gen.build_html(
                theme=rep_theme,
                spotlight_pid=rep_spot_pid,
                featured_pass_num=rep_feat_pnum,
            )
            pdf_bytes, pdf_engine = report_gen.build_pdf(
                theme=rep_theme,
                spotlight_pid=rep_spot_pid,
                featured_pass_num=rep_feat_pnum,
                html_content=html_str,
            )
            st.session_state["scouting_report_bundle"] = {
                "key": bundle_key,
                "html": html_str,
                "pdf": pdf_bytes,
                "engine": pdf_engine,
                "pdf_kb": max(1, len(pdf_bytes) // 1024),
                "html_kb": max(1, len(html_str.encode("utf-8")) // 1024),
            }
            st.rerun()

    file_slug = f"pitchsight_{chosen_match}_{rep_theme}_scouting_report"
    if bundle_ready:
        with act_html:
            st.download_button(
                f"Download HTML ({cached_bundle['html_kb']} KB)",
                data=cached_bundle["html"].encode("utf-8"),
                file_name=f"{file_slug}.html",
                mime="text/html",
                width="stretch",
            )
        with act_pdf:
            st.download_button(
                f"Download PDF ({cached_bundle['pdf_kb']} KB)",
                data=cached_bundle["pdf"],
                file_name=f"{file_slug}.pdf",
                mime="application/pdf",
                width="stretch",
            )

        with st.expander("Preview 4-Page Scouting Dossier (Interactive HTML)", expanded=False):
            components.html(cached_bundle["html"], height=820, scrolling=True)
    else:
        with act_html:
            st.button("Download HTML (.html)", disabled=True, width="stretch")
        with act_pdf:
            st.button("Download PDF (.pdf)", disabled=True, width="stretch")

    # ---------------- 02 / ANNOTATED REPLAY & SPATIAL DATASET ----------------
    render_section_header(
        "02",
        "Annotated Match Replay & Spatial Dataset",
        "H.264 broadcast replay paired with full 11v11 calibrated player telemetry",
    )

    col_v, col_d = st.columns([1.15, 1.0], gap="medium")

    with col_v:
        render_panel_label("Annotated Match Replay", "H.264 · GMC Tracking + White Ball Trail")
        v_path = results.get("output_video_path")
        if v_path and os.path.exists(v_path):
            with open(v_path, "rb") as f:
                st.video(f.read())
        else:
            st.info("Annotated video has not been rendered yet.")

    with col_d:
        render_panel_label("Spatial Player Dataset", "11 vs 11 FIFA Standard")
        summary_rows = spatial_analytics.get_player_summary(min_frames=1)
        if summary_rows:
            render_spatial_summary_html(summary_rows)
            df = pd.DataFrame(summary_rows)

            dl_c, _ = st.columns([1.4, 2.6])
            with dl_c:
                st.download_button(
                    "Export Analytics CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="pitchsight_match_analytics.csv",
                    mime="text/csv",
                    width="stretch",
                )

    # ---------------- 03 / PHASE 5.1 PITCH-KEYPOINT HOMOGRAPHY VERIFICATION ----------------
    homog_ver_path = results.get("homography_verification_path")
    if spatial_analytics.has_homography() and homog_ver_path and os.path.exists(homog_ver_path):
        cal_h = spatial_analytics.metric_calibration or {}
        render_section_header(
            "03",
            "Pitch-Keypoint Homography Verification",
            "Projected FIFA 105×68m wireframe overlaid onto live broadcast footage",
        )
        render_kpi_strip([
            ("Calibration Model", "3×3 Homography", "Per-frame FIFA 105×68m projection", "dot-accent"),
            ("Wireframe Error", f"{cal_h.get('median_reproj_err_px', 0.0):.2f} px", "Median paint-line reprojection residual", None),
            ("Line Inliers", f"{cal_h.get('mean_inlier_ratio', 0.0):.1f}%", f"Anchor lock: {cal_h.get('anchor_lock_pct', 0.0):.1f}% of keyframes", None),
            ("Live Camera FOV", f"{cal_h.get('fov_min_m', cal_h.get('fov_length_m', 0.0))}–{cal_h.get('fov_max_m', cal_h.get('fov_length_m', 0.0))} m", f"Median span {cal_h.get('fov_length_m', 0.0)} m across midfield", None),
        ])
        with st.expander("View Projected FIFA Wireframe Verification Frame", expanded=True):
            hv_bgr = cv2.imread(homog_ver_path)
            if hv_bgr is not None:
                st.image(cv2.cvtColor(hv_bgr, cv2.COLOR_BGR2RGB), width="stretch")

    # ---------------- 04 / PHASE 5.2 JERSEY-NUMBER OCR VERIFICATION ----------------
    ocr_ver_path = results.get("jersey_ocr_verification_path")
    if spatial_analytics.has_jersey_ocr():
        conf_jerseys = spatial_analytics.player_jerseys
        conf_meta = [
            m for pid, m in spatial_analytics.jersey_ocr_meta.items()
            if pid in conf_jerseys and isinstance(m, dict)
        ]
        mean_ocr_conf = (
            float(np.mean([m.get("confidence", 0.0) for m in conf_meta])) * 100.0
            if conf_meta
            else 0.0
        )
        mean_ocr_frames = (
            float(np.mean([m.get("frames_agreed", 0) for m in conf_meta]))
            if conf_meta
            else 0.0
        )
        n_total_tr = len(spatial_analytics.player_tracks)
        t0_ocr = sum(1 for pid in conf_jerseys if spatial_analytics.player_teams.get(pid) == 0)
        t1_ocr = sum(1 for pid in conf_jerseys if spatial_analytics.player_teams.get(pid) == 1)
        render_section_header(
            "04",
            "Multi-Frame Jersey-Number OCR Verification",
            "PARSeq scene-text OCR + local Lab torso-trunk centering + per-team Hungarian uniqueness",
        )
        render_kpi_strip([
            ("OCR Backbone", "PARSeq ViT-S", "2-view torso-trunk crops (tight + mid)", "dot-accent"),
            ("Verified Squad IDs", f"{len(conf_jerseys)} / {n_total_tr}", f"Home {t0_ocr} · Away {t1_ocr} · Unverified stay T#", None),
            ("Mean Confidence", f"{mean_ocr_conf:.1f}%", f"Avg {mean_ocr_frames:.1f} frames agreed per player", None),
            ("Identity Policy", "Zero Collision", "Per-team Hungarian assignment · 100% gated", None),
        ])
        if ocr_ver_path and os.path.exists(ocr_ver_path):
            with st.expander("View Confirmed Squad Number Contact Sheet", expanded=True):
                ov_bgr = cv2.imread(ocr_ver_path)
                if ov_bgr is not None:
                    st.image(cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB), width="stretch")


# =============================================================================
# TAB 5: BUILD-UP AND PRESS BOARD
# =============================================================================
@st.cache_resource(show_spinner="Computing team shapes")
def _shape_data(match_key: str, stamp: float):
    from src.analysis.shape_adapter import build_shape_data
    return build_shape_data(spatial_analytics, event_engine, fps=25.0)


@st.cache_resource
def _board():
    from src.tactics import TacticsBoard
    return TacticsBoard(105.0, 68.0, size=(1600, 900), smooth=1.0, dpi=100)


with tab_board:
    render_section_header(
        "",
        "Build-up and press",
        "The team on the ball next to the team out of possession, with line heights, block length and pressing distance",
        tight=True,
    )
    _stamp = os.path.getmtime("output/spatial_data.json") if os.path.exists("output/spatial_data.json") else 0.0
    b_tracks, b_poss, b_metrics = _shape_data(chosen_match, _stamp)
    n_frames = len(b_poss)
    step = 5
    frames_ok = [f for f in range(0, n_frames, step) if b_poss[f] in (1, 2)]
    if not frames_ok:
        st.info("No frame with a clear team in possession was found in this clip.")
    else:
        secs = [round(f / 25.0, 1) for f in frames_ok]
        pick = st.select_slider("Clip time (s)", options=secs, value=secs[len(secs) // 2], key="board_t")
        frame = frames_ok[secs.index(pick)]
        img = _board().render(b_tracks, frame, b_poss[frame], b_metrics, frame / 25.0)
        st.image(img[:, :, ::-1], width="stretch")
        st.caption(
            "Only players the camera can see are counted, so shapes describe the visible part of each team. "
            "Goalkeepers are left out. Line heights are measured from each team's own goal."
        )


# =============================================================================
# TAB 6: ADVANCED METRICS
# =============================================================================
@st.cache_resource(show_spinner="Computing advanced metrics")
def _advanced(match_key: str, stamp: float):
    from src.analysis.advanced import AdvancedMetrics
    tracks, possession, metrics = _shape_data(match_key, stamp)
    return AdvancedMetrics(tracks, possession, metrics, event_engine.all_passes, fps=25.0)


def _fig_image(fig):
    import io
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    st.image(buf.getvalue(), width="stretch")


def _team_name(t: int) -> str:
    return "Home" if int(t) == 1 else "Away"


with tab_adv:
    from src.analysis import advanced_charts as ac

    adv = _advanced(chosen_match, _stamp)
    read = adv.readings()
    st.caption(
        "Every number here is measured on the players the camera can see. "
        "A 30 second clip is a small sample, so use these to compare moments, not to rank teams."
    )

    # ---- space control
    render_section_header("", "Space control", "Which team's players are nearer to each part of the visible pitch", tight=True)
    st.write(read.get("space", ""))
    _fig_image(ac.fig_space_control(adv))
    st.caption("Dark areas are outside what the camera saw. Red is Home territory, blue is Away.")
    _fig_image(ac.fig_space_thirds(adv))

    # ---- line-breaking passes
    render_section_header("", "Line-breaking passes", "Passes that go past opponents between the ball and the receiver")
    st.write(read.get("lines", ""))
    _fig_image(ac.fig_line_breaks(adv))
    pt = adv.pass_table
    if len(pt):
        show = pt[["pass", "team", "time_s", "from", "to", "completed", "length_m", "forward_gain_m", "bypassed", "line_break"]].copy()
        show["team"] = show["team"].map(_team_name)
        st.dataframe(show.rename(columns={"pass": "Pass", "team": "Team", "time_s": "Time (s)", "from": "From", "to": "To",
                                          "completed": "Completed", "length_m": "Length (m)", "forward_gain_m": "Forward gain (m)",
                                          "bypassed": "Opponents bypassed", "line_break": "Breaks lines"}),
                     hide_index=True, width="stretch")

    # ---- pressing events
    render_section_header("", "Pressing events", "Spells where the nearest defender stays within 4.5 m of the ball")
    st.write(read.get("press", ""))
    _fig_image(ac.fig_press_timeline(adv))
    pe = adv.press_events
    if len(pe):
        show = pe[["team", "start_s", "duration_s", "closest_m", "time_to_close_s", "closing_speed_ms", "won_ball"]].copy()
        show["team"] = show["team"].map(_team_name)
        st.dataframe(show.rename(columns={"team": "Pressing team", "start_s": "Start (s)", "duration_s": "Duration (s)",
                                          "closest_m": "Closest (m)", "time_to_close_s": "Time to close (s)",
                                          "closing_speed_ms": "Closing speed (m/s)", "won_ball": "Won the ball within 3 s"}),
                     hide_index=True, width="stretch")
        st.caption("Time to close is blank when the approach could not be measured, for example when the ball position jumped.")

    # ---- counter-press
    render_section_header("", "Counter-press", "What the team that lost the ball does in the next five seconds")
    st.write(read.get("counter", ""))
    cp = adv.counter
    if len(cp):
        show = cp.copy()
        show["team"] = show["team"].map(_team_name)
        st.dataframe(show.rename(columns={"team": "Team that lost it", "turnover_s": "Turnover (s)",
                                          "first_player_within_4_5m_s": "First player within 4.5 m (s)",
                                          "closest_m": "Closest (m)", "max_players_within_5m": "Most players within 5 m",
                                          "regained_within_5s": "Won it back in 5 s"}),
                     hide_index=True, width="stretch")

    # ---- line speed
    render_section_header("", "Line speed and sync", "How fast each defensive line steps up or drops, and whether the lines move together")
    st.write(read.get("speed", ""))
    ls = adv.line_speed
    if ls.get(1) and ls.get(2):
        render_kpi_strip([
            ("Home line speed", f"{ls[1]['mean_abs_ms']:.1f} m/s", f"Up {ls[1]['pct_up']:.0f}% · down {ls[1]['pct_drop']:.0f}% of the time", "dot-home"),
            ("Away line speed", f"{ls[2]['mean_abs_ms']:.1f} m/s", f"Up {ls[2]['pct_up']:.0f}% · down {ls[2]['pct_drop']:.0f}% of the time", "dot-away"),
            ("Home sync", f"{ls[1]['sync']:.2f}", "Defence, midfield and attack moving together", "dot-home"),
            ("Away sync", f"{ls[2]['sync']:.2f}", "Defence, midfield and attack moving together", "dot-away"),
        ])
    _fig_image(ac.fig_line_speed(adv))
    st.caption("Above zero the line is stepping up the pitch, below zero it is dropping back.")

    # ---- phases
    render_section_header("", "Phases of play", "Where on the pitch each possession happens")
    st.write(read.get("phases", ""))
    _fig_image(ac.fig_phases(adv))

    # ---- xT
    render_section_header("", "Expected threat (xT)", "How much each completed pass moved the ball toward a likelier goal")
    st.write(read.get("xt", "The xT grid file is missing, so threat values are not shown."))
    xt_team = 1 if st.radio("Team", ["Home", "Away"], horizontal=True, key="xt_team") == "Home" else 2
    _fig_image(ac.fig_xt(adv, xt_team))
    if len(pt):
        show = pt[(pt.team == xt_team)][["pass", "time_s", "completed", "xt_start", "xt_end", "xt_gain"]].copy()
        st.dataframe(show.rename(columns={"pass": "Pass", "time_s": "Time (s)", "completed": "Completed", "xt_start": "xT at start",
                                          "xt_end": "xT at end", "xt_gain": "xT gained"}).round(4),
                     hide_index=True, width="stretch")
    st.caption(
        "The threat grid was learned from 64 matches of StatsBomb open data (2018 FIFA World Cup). "
        "Only completed passes get a gain. Here is the source: https://github.com/statsbomb/open-data"
    )


# =============================================================================
# TAB 7: EVALUATION
# =============================================================================
with tab_eval:
    import json as _json
    render_section_header("", "Evaluation", "How the detected passes and player teams compare with labels made by hand on this clip", tight=True)
    _res_path = "evaluation/results.json"
    if not os.path.exists(_res_path):
        st.info("No evaluation results yet. Label the clip with `python3 -m evaluation.label_passes` and "
                "`python3 -m evaluation.label_players`, then run `python3 -m evaluation.run_eval`.")
    else:
        from evaluation import charts as ev_charts
        with open(_res_path) as _f:
            ev = _json.load(_f)

        def _pct(v):
            return "n/a" if v is None else f"{100 * v:.0f}%"

        if ev.get("passes"):
            tol_label = st.radio("Timing tolerance", [f"{m['tolerance_s']:g} s" for m in ev["passes"]], horizontal=True, key="ev_tol")
            ti = [f"{m['tolerance_s']:g} s" for m in ev["passes"]].index(tol_label)
            pm = ev["passes"][ti]
            render_kpi_strip([
                ("Pass recall", _pct(pm["recall"]), f"{pm['tp']} of {pm['labelled']} labelled passes found", None),
                ("Pass precision", _pct(pm["precision"]), f"{pm['fp']} extra detections out of {pm['predicted']}", None),
                ("Pass F1", _pct(pm["f1"]), "Balance of the two", None),
                ("Team of the passer", _pct(pm["team_accuracy"]), "Among matched passes", None),
                ("Completed or not", _pct(pm["outcome_accuracy"]), "Among matched passes", None),
            ])
            _fig_image(ev_charts.fig_pass_timeline(ev, ti))
            st.caption(f"A detected pass counts as correct when it is within {pm['tolerance_s']:g} s of a labelled pass. "
                       f"Median timing error {pm['median_abs_time_error_s']:.2f} s." if pm["median_abs_time_error_s"] is not None else "")
        if ev.get("players"):
            pl = ev["players"]
            render_section_header("", "Players and teams", f"Clicked by hand on {pl['frames']} frames, matched to detections within {pl['radius_px']:.0f} px")
            render_kpi_strip([
                ("Player recall", _pct(pl["detection_recall"]), f"{pl['found']} of {pl['labelled_players']} labelled players detected", None),
                ("Detection precision", _pct(pl["detection_precision"]), "Detections that sit on a real person", None),
                ("Team accuracy", _pct(pl["team_accuracy"]), "Among detected players", None),
                ("Staff given a team", f"{pl['staff_given_a_team']} of {pl['staff_labelled']}", "Referees and coaches counted as players", None),
            ])
            _fig_image(ev_charts.fig_confusion(pl))
        st.caption("Labels were made by one person on a single 30-second clip, so these numbers show how the pipeline behaves on this clip. "
                   "They are not a benchmark.")
