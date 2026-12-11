"""
Phase 4: One-Click Printable HTML & Vector PDF Match Scouting Dossier Generator.

Compiles calibrated tactical formations, occupancy heatmaps, structural compactness,
ball-pressing intensity, pass telemetry, FIFA 5-zone speed profiles, and physical
leaderboards into a self-contained 4-page A4 Match Scouting Report:

  - Dual visual themes:
      * "dark"  — navy broadcast palette (#0B1220 / #111B2E + #FFD21F) for digital sharing
      * "light" — Editorial Light Print (#FFFFFF / #F8FAFC + #1B3A6B) for ink-friendly paper printing
  - Zero extra required dependencies:
      * HTML report embeds every visual as base64 PNGs and prints cleanly from any browser
      * PDF export renders the exact HTML via headless Chromium/Edge when installed,
        with an automatic pure-Python Matplotlib PdfPages fallback for headless servers.
"""

from __future__ import annotations

import base64
from datetime import datetime
import html as html_lib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.analysis.events import MatchEventEngine
from src.analysis.heatmap import SpatialAnalytics
from src.analysis.tactical_physical import (
    PhysicalPerformanceEngine,
    SPEED_ZONES,
    TacticalDynamicsEngine,
    render_player_speed_chart,
    render_pressing_chart,
    render_tactical_shape_chart,
)
from src.homography.pitch_view import PitchView2D


def _bgr_to_b64(img_bgr: np.ndarray, max_w: int = 1280) -> str:
    """Encodes an OpenCV BGR image to a base64 PNG data URI."""
    h, w = img_bgr.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _rgb_to_b64(img_rgb: np.ndarray, max_w: int = 1280) -> str:
    """Encodes an RGB numpy array (e.g. Matplotlib chart) to a base64 PNG data URI."""
    return _bgr_to_b64(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), max_w=max_w)


def _find_chromium_binary() -> Optional[str]:
    """Finds an installed Chrome / Chromium / Edge executable for vector HTML-to-PDF rendering."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    for cmd in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


def _esc(val) -> str:
    return html_lib.escape(str(val))


class MatchScoutingReportGenerator:
    """Builds executive match insights, printable HTML dossiers, and multi-page A4 PDFs."""

    def __init__(
        self,
        spatial_analytics: SpatialAnalytics,
        pitch_view: PitchView2D,
        event_engine: MatchEventEngine,
        physical_engine: PhysicalPerformanceEngine,
        tactical_engine: TacticalDynamicsEngine,
        match_title: str = "Match 01 — Broadcast",
        output_video_path: Optional[str] = None,
        fps: float = 25.0,
    ):
        self.sa = spatial_analytics
        self.pv = pitch_view
        self.events = event_engine
        self.physical = physical_engine
        self.tactical = tactical_engine
        self.match_title = match_title
        self.output_video_path = output_video_path
        self.fps = float(fps)

        self.avg_pos_2d = self.sa.get_average_positions_2d(min_frames=1, max_per_team=11)
        self.player_labels = self.sa.get_player_label_map()
        self.poss = self.events.get_possession_summary()
        self.tm0 = self.sa.get_team_metrics(0, min_frames=1)
        self.tm1 = self.sa.get_team_metrics(1, min_frames=1)
        self.td0 = self.tactical.summary[0]
        self.td1 = self.tactical.summary[1]
        self.phys0 = self.physical.get_team_physical_summary(0)
        self.phys1 = self.physical.get_team_physical_summary(1)
        self.profiles = sorted(
            list(self.physical.player_profiles.values()),
            key=lambda p: (-float(p["top_speed_kmh"]), -float(p["distance_m"])),
        )

    # ------------------------------------------------------------------
    # DEFAULT SPOTLIGHT & FEATURED PASS SELECTION
    # ------------------------------------------------------------------
    def pick_default_spotlight_player(self) -> Optional[int]:
        """Selects the fastest outfield player (tie-break: HSR, distance) for Page 4 spotlight."""
        outfield = [p for p in self.profiles if not p.get("is_gk")]
        pool = outfield or self.profiles
        if not pool:
            return None
        best = max(
            pool,
            key=lambda p: (
                float(p["top_speed_kmh"]),
                float(p["hsr_distance_m"]),
                float(p["distance_m"]),
            ),
        )
        return int(best["player_id"])

    def pick_default_featured_pass(self) -> Optional[int]:
        """Selects the longest completed pass (falling back to the first pass) for Page 3."""
        passes = self.events.all_passes
        if not passes:
            return None
        completed = [p for p in passes if p.get("is_completed")]
        pool = completed or passes
        best = max(pool, key=lambda p: (float(p.get("length_m", 0.0)), float(p.get("avg_speed_kmh", 0.0))))
        return int(best["pass_number"])

    # ------------------------------------------------------------------
    # AUTOMATED EXECUTIVE TACTICAL & PHYSICAL INSIGHTS
    # ------------------------------------------------------------------
    def generate_executive_insights(self) -> List[Dict[str, str]]:
        """Derives 4 concise, data-backed tactical & physical scouting takeaways."""
        insights: List[Dict[str, str]] = []

        # 1. Possession & Territory Control
        p0, p1 = self.poss["team0_possession_pct"], self.poss["team1_possession_pct"]
        dom_tid = 0 if p0 >= p1 else 1
        dom_name = "Team 0 (Home)" if dom_tid == 0 else "Team 1 (Away)"
        dom_pct = max(p0, p1)
        dom_tm = self.tm0 if dom_tid == 0 else self.tm1
        corridors = [
            ("left flank", dom_tm["left_flank_pct"]),
            ("central channel", dom_tm["center_pct"]),
            ("right flank", dom_tm["right_flank_pct"]),
        ]
        top_corr, top_corr_pct = max(corridors, key=lambda x: x[1])
        insights.append({
            "tag": "POSSESSION & TERRITORY",
            "accent": "#E5484D" if dom_tid == 0 else "#22D3EE",
            "title": f"{dom_name} dictated {dom_pct:.1f}% of play",
            "metric": f"{self.poss['total_passes']}/{self.poss['total_passes_attempted']} passes · {self.poss['total_pass_accuracy']}%",
            "body": (
                f"Match circulation averaged {self.poss['avg_pass_length_m']} m at "
                f"{self.poss['avg_pass_speed_kmh']} km/h. {dom_name} concentrated "
                f"{top_corr_pct:.0f}% of its spatial occupancy in the {top_corr} with "
                f"{dom_tm['attacking_pct']:.0f}% attacking-third presence."
            ),
        })

        # 2. Key Distribution & Turnover Highlight
        passes = self.events.all_passes
        if passes:
            completed = [p for p in passes if p["is_completed"]]
            intercepted = [p for p in passes if not p["is_completed"]]
            if completed:
                best_p = max(completed, key=lambda p: p["length_m"])
                bp_from = best_p.get("player_tag") or self.sa.get_player_tag(best_p["player_id"])
                bp_to = best_p.get("target_tag") or self.sa.get_player_tag(best_p["target_id"])
                t_lbl = "T0" if best_p["team_id"] == 0 else "T1"
                if intercepted:
                    ic0 = intercepted[0]
                    ic_from = ic0.get("player_tag") or self.sa.get_player_tag(ic0["player_id"])
                    ic_to = ic0.get("target_tag") or self.sa.get_player_tag(ic0["target_id"])
                    turn_txt = (
                        f" Turnover alert: Pass #{ic0['pass_number']:02d} "
                        f"({ic_from} intercepted by {ic_to} at {ic0['time_sec']:.1f}s)."
                    )
                else:
                    turn_txt = " Zero interceptions recorded across the clip."
                insights.append({
                    "tag": "DISTRIBUTION & TRANSITIONS",
                    "accent": "#3DDC84",
                    "title": f"Longest switch: {t_lbl} {bp_from} → {bp_to} ({best_p['length_m']} m)",
                    "metric": f"{best_p['avg_speed_kmh']:.1f} km/h · {best_p['subtype']}",
                    "body": (
                        f"Executed at {best_p['time_sec']:.1f}s ({best_p['start_zone']} to "
                        f"{best_p['zone']}, peak {best_p['peak_speed_kmh']:.0f} km/h).{turn_txt}"
                    ),
                })
            else:
                p0_inc = intercepted[0]
                ic_from = p0_inc.get("player_tag") or self.sa.get_player_tag(p0_inc["player_id"])
                ic_to = p0_inc.get("target_tag") or self.sa.get_player_tag(p0_inc["target_id"])
                insights.append({
                    "tag": "DISTRIBUTION & TRANSITIONS",
                    "accent": "#FFD21F",
                    "title": f"High-disruption sequence ({len(intercepted)} intercepted)",
                    "metric": f"Pass #{p0_inc['pass_number']:02d} · {p0_inc['length_m']} m",
                    "body": (
                        f"Pass #{p0_inc['pass_number']:02d} by {ic_from} was cut out by "
                        f"{ic_to} at {p0_inc['time_sec']:.1f}s ({p0_inc['avg_speed_kmh']:.0f} km/h)."
                    ),
                })
        else:
            insights.append({
                "tag": "DISTRIBUTION & TRANSITIONS",
                "accent": "#64748B",
                "title": "No completed pass events in clip",
                "metric": "0 passes",
                "body": "Continuous carry or dead-ball clip without distinct kick-to-reception pass chains.",
            })

        # 3. Structural Compactness & Pressing Profile
        higher_tid = 0 if self.td0["avg_def_line_m"] >= self.td1["avg_def_line_m"] else 1
        higher_lbl = "Team 0 (Home)" if higher_tid == 0 else "Team 1 (Away)"
        higher_val = max(self.td0["avg_def_line_m"], self.td1["avg_def_line_m"])
        lower_val = min(self.td0["avg_def_line_m"], self.td1["avg_def_line_m"])
        t0_pr, t1_pr = self.td0["avg_press_dist_m"], self.td1["avg_press_dist_m"]
        press_note = (
            f"Team 0 held a {self.td0['high_press_pct']}% high-press share (avg {t0_pr} m to ball) "
            f"versus Team 1's {self.td1['high_press_pct']}% (avg {t1_pr} m)."
        )
        insights.append({
            "tag": "BLOCK SHAPE & PRESSING",
            "accent": "#5BA7FF",
            "title": f"{higher_lbl} held higher line ({higher_val} m vs {lower_val} m)",
            "metric": f"Block {self.td0['avg_block_length_m']}m vs {self.td1['avg_block_length_m']}m",
            "body": (
                f"Defense-to-midfield spacing averaged {self.td0['avg_def_mid_gap_m']} m (Home) and "
                f"{self.td1['avg_def_mid_gap_m']} m (Away). {press_note}"
            ),
        })

        # 4. Physical & Sprint Standout
        if self.profiles:
            fastest = max(self.profiles, key=lambda p: float(p["top_speed_kmh"]))
            workhorse = max(self.profiles, key=lambda p: float(p["distance_m"]))
            fast_tag = fastest.get("player_tag") or self.sa.get_player_tag(int(fastest["player_id"]))
            work_tag = workhorse.get("player_tag") or self.sa.get_player_tag(int(workhorse["player_id"]))
            fast_team = "Team 0 (Home)" if fastest["team_id"] == 0 else "Team 1 (Away)"
            sp_list = fastest.get("sprint_events", [])
            burst_txt = (
                f" with peak burst at {sp_list[0][0]:.1f}–{sp_list[0][1]:.1f}s"
                if sp_list
                else ""
            )
            insights.append({
                "tag": "PHYSICAL & SPRINT STANDOUT",
                "accent": "#FFD21F",
                "title": f"Player {fast_tag} topped speed at {fastest['top_speed_kmh']} km/h",
                "metric": f"HSR {fastest['hsr_distance_m']} m · {fastest['sprint_count']} sprints",
                "body": (
                    f"{fast_tag} ({fast_team}) logged {fastest['hsr_distance_m']} m HSR{burst_txt}. "
                    f"Highest distance belonged to {work_tag} ({workhorse['distance_m']} m, "
                    f"{workhorse['hsr_distance_m']} m HSR). Team totals: Home {self.phys0['total_distance_m']} m "
                    f"vs Away {self.phys1['total_distance_m']} m."
                ),
            })
        else:
            insights.append({
                "tag": "PHYSICAL & SPRINT STANDOUT",
                "accent": "#FFD21F",
                "title": "Physical telemetry ready",
                "metric": "0 players",
                "body": "No player kinematics available for this clip.",
            })

        return insights

    # ------------------------------------------------------------------
    # ASSET PREPARATION (PITCH VISUALS + MATPLOTLIB CHARTS)
    # ------------------------------------------------------------------
    def _prepare_assets(
        self,
        theme: str = "dark",
        spotlight_pid: Optional[int] = None,
        featured_pass_num: Optional[int] = None,
    ) -> Dict:
        if spotlight_pid is None or spotlight_pid not in self.sa.player_tracks_2d:
            spotlight_pid = self.pick_default_spotlight_player()
        if featured_pass_num is None:
            featured_pass_num = self.pick_default_featured_pass()

        selected_pass = None
        if featured_pass_num is not None:
            selected_pass = next(
                (p for p in self.events.all_passes if p["pass_number"] == featured_pass_num),
                self.events.all_passes[0] if self.events.all_passes else None,
            )

        # 2D pitch visuals (BGR)
        t0_form = self.pv.draw_2d_team_formation(
            0, self.avg_pos_2d, self.sa.player_teams, player_labels=self.player_labels
        )
        t1_form = self.pv.draw_2d_team_formation(
            1, self.avg_pos_2d, self.sa.player_teams, player_labels=self.player_labels
        )
        t0_heat = self.pv.generate_2d_heatmap(self.sa.get_2d_positions(team_id=0, min_frames=1), sigma=28.0)
        t1_heat = self.pv.generate_2d_heatmap(self.sa.get_2d_positions(team_id=1, min_frames=1), sigma=28.0)
        all_passes_map = self.pv.draw_2d_all_passes_overview(self.events.all_passes, team_filter=None)
        featured_pass_img = (
            self.pv.draw_2d_single_pass(selected_pass, player_labels=self.player_labels)
            if selected_pass
            else None
        )

        # Matplotlib charts (RGB, theme-aware)
        shape_chart = render_tactical_shape_chart(self.tactical, target_team=None, theme=theme)
        press_chart = render_pressing_chart(self.tactical, target_team=None, theme=theme)

        spot_profile = self.physical.get_player_profile(spotlight_pid) if spotlight_pid is not None else None
        spot_metrics = self.sa.get_player_metrics(spotlight_pid) if spotlight_pid is not None else None
        spot_tid = int(spot_metrics["team_id"]) if spot_metrics else 0
        speed_chart = (
            render_player_speed_chart(spot_profile, spot_tid, theme=theme)
            if spot_profile is not None
            else None
        )

        # Optional broadcast verification frame for featured pass
        broadcast_snap = None
        if selected_pass and self.output_video_path and os.path.exists(self.output_video_path):
            try:
                cap = cv2.VideoCapture(self.output_video_path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(selected_pass["mid_frame"]))
                ok_f, fr = cap.read()
                cap.release()
                if ok_f and fr is not None:
                    broadcast_snap = fr
            except Exception:
                broadcast_snap = None

        return {
            "spotlight_pid": spotlight_pid,
            "spotlight_profile": spot_profile,
            "spotlight_metrics": spot_metrics,
            "spotlight_tid": spot_tid,
            "selected_pass": selected_pass,
            "t0_form": t0_form,
            "t1_form": t1_form,
            "t0_heat": t0_heat,
            "t1_heat": t1_heat,
            "all_passes_map": all_passes_map,
            "featured_pass_img": featured_pass_img,
            "shape_chart": shape_chart,
            "press_chart": press_chart,
            "speed_chart": speed_chart,
            "broadcast_snap": broadcast_snap,
        }

    # ------------------------------------------------------------------
    # SELF-CONTAINED 4-PAGE PRINTABLE HTML SCOUTING DOSSIER
    # ------------------------------------------------------------------
    def build_html(
        self,
        theme: str = "dark",
        spotlight_pid: Optional[int] = None,
        featured_pass_num: Optional[int] = None,
    ) -> str:
        """Builds a complete, offline-ready, print-optimized 4-page A4 HTML scouting report."""
        theme = "light" if theme == "light" else "dark"
        assets = self._prepare_assets(
            theme=theme,
            spotlight_pid=spotlight_pid,
            featured_pass_num=featured_pass_num,
        )
        insights = self.generate_executive_insights()

        total_f = max(1, self.sa.total_processed_frames)
        clip_sec = total_f / self.fps
        ball_cov = min(100.0, 100.0 * len(self.sa.ball_track) / total_f)
        cal = self.sa.metric_calibration or {}
        fov_m = cal.get("fov_length_m")
        if self.sa.has_homography():
            re_px = cal.get("median_reproj_err_px")
            fmin, fmax = cal.get("fov_min_m"), cal.get("fov_max_m")
            fov_str = f"{fmin}–{fmax}m FOV" if (fmin and fmax) else (f"{fov_m:.1f}m FOV" if fov_m else "FIFA 105×68m")
            cal_badge = f"FIFA Homography · {re_px:.2f}px err · {fov_str}" if re_px is not None else f"FIFA Homography · {fov_str}"
        elif self.sa.has_metric_calibration() and fov_m:
            cal_badge = f"Optical-Flow GMC · FIFA Calibrated ({fov_m:.1f}m FOV)"
        elif self.sa.has_metric_calibration():
            cal_badge = "Optical-Flow GMC · FIFA Calibrated"
        else:
            cal_badge = "2D Perspective Scale"
        if self.sa.has_jersey_ocr():
            cal_badge = f"{cal_badge} · {len(self.sa.player_jerseys)} OCR IDs"
        gen_time = datetime.now().strftime("%Y-%m-%d %H:%M")

        ocr_method_txt = (
            f" Squad numbers ({len(self.sa.player_jerseys)} verified) are read via multi-frame PARSeq scene-text OCR "
            f"with Lab torso-trunk centering and per-team Hungarian uniqueness; unverified far-touchline players retain T# tracker IDs."
            if self.sa.has_jersey_ocr()
            else ""
        )
        if self.sa.has_homography():
            re_px = cal.get("median_reproj_err_px", 0.0)
            inl_p = cal.get("mean_inlier_ratio", 0.0)
            fmin, fmax = cal.get("fov_min_m", fov_m), cal.get("fov_max_m", fov_m)
            method_note_html = (
                f"<strong>Calibration &amp; Telemetry Methodology:</strong> Per-frame 3×3 projective pitch-keypoint homography "
                f"(FIFA 105.0×68.0 m wireframe alignment, median reprojection error <strong>{re_px:.2f} px</strong>, "
                f"{inl_p:.1f}% line inliers, live zoom FOV {fmin}–{fmax} m) fused with bidirectional optical-flow propagation "
                f"projects every player foot and ball coordinate directly into metric pitch space.{ocr_method_txt} Instantaneous speeds apply ~0.5 s "
                f"centered smoothing with a 1.2 km/h jitter gate; FIFA zones span Z1 Walking (&lt;7 km/h) through Z5 Sprinting (≥21 km/h)."
            )
        else:
            method_note_html = (
                "<strong>Calibration &amp; Telemetry Methodology:</strong> Per-frame 2×3 optical-flow background warps subtract pure "
                "camera pan, tilt, and zoom before displacement integration. Horizontal pixel-to-meter scaling is calibrated across image "
                "depth via trimmed standing-player height regression (<em>h(y) / 2.22 m</em>), while pitch width (68.0 m) applies projective "
                f"foreshortening anchored to on-pitch touchlines.{ocr_method_txt} Instantaneous speeds apply ~0.5 s centered smoothing with a 1.2 km/h "
                "jitter gate; FIFA zones span Z1 Walking (&lt;7 km/h) through Z5 Sprinting (≥21 km/h)."
            )

        # Encode images
        b64_t0_form = _bgr_to_b64(assets["t0_form"], max_w=1000)
        b64_t1_form = _bgr_to_b64(assets["t1_form"], max_w=1000)
        b64_t0_heat = _bgr_to_b64(assets["t0_heat"], max_w=1000)
        b64_t1_heat = _bgr_to_b64(assets["t1_heat"], max_w=1000)
        b64_shape = _rgb_to_b64(assets["shape_chart"], max_w=1100)
        b64_press = _rgb_to_b64(assets["press_chart"], max_w=1100)
        b64_all_passes = _bgr_to_b64(assets["all_passes_map"], max_w=1050)
        b64_feat_pass = _bgr_to_b64(assets["featured_pass_img"], max_w=1050) if assets["featured_pass_img"] is not None else ""
        b64_speed = _rgb_to_b64(assets["speed_chart"], max_w=1100) if assets["speed_chart"] is not None else ""
        b64_bcast = _bgr_to_b64(assets["broadcast_snap"], max_w=960) if assets["broadcast_snap"] is not None else ""

        # Top speed / total HSR for Page 1 KPI
        top_row = max(self.profiles, key=lambda p: float(p["top_speed_kmh"])) if self.profiles else None
        top_spd_str = f"{top_row['top_speed_kmh']} km/h" if top_row else "0.0 km/h"
        top_row_tag = (
            top_row.get("player_tag") or self.sa.get_player_tag(int(top_row["player_id"]))
            if top_row
            else ""
        )
        top_spd_sub = (
            f"{top_row_tag} · Total HSR {self.phys0['hsr_distance_m'] + self.phys1['hsr_distance_m']:.1f} m"
            if top_row
            else "No sprint telemetry"
        )

        # Insights HTML (2x2 grid)
        insight_cards_html = "".join(
            f"""
            <div class="insight-card" style="border-left-color:{ins['accent']};">
                <div class="ins-top">
                    <span class="ins-tag" style="color:{ins['accent']};">{_esc(ins['tag'])}</span>
                    <span class="ins-metric">{_esc(ins['metric'])}</span>
                </div>
                <div class="ins-title">{_esc(ins['title'])}</div>
                <div class="ins-body">{_esc(ins['body'])}</div>
            </div>
            """
            for ins in insights
        )

        # Team shape summary bars helper
        def _team_dist_card(tm: Dict, label: str, bar_col: str, dot_cls: str) -> str:
            return f"""
            <div class="mini-team-box">
                <div class="mt-head">
                    <span class="mt-name"><span class="dot {dot_cls}"></span>{_esc(label)}</span>
                    <span class="mt-meta">Centroid ({tm['centroid_m'][0]}m, {tm['centroid_m'][1]}m) · Depth {tm['team_depth_m']}m · Width {tm['team_width_m']}m</span>
                </div>
                <div class="mt-bars">
                    <div class="mt-bar-col">
                        <div class="mt-lbl">Channels <span>L {tm['left_flank_pct']:.0f}% · C {tm['center_pct']:.0f}% · R {tm['right_flank_pct']:.0f}%</span></div>
                        <div class="seg-track">
                            <div style="width:{max(1.0, tm['left_flank_pct'])}%;background:var(--seg-muted);"></div>
                            <div style="width:{max(1.0, tm['center_pct'])}%;background:{bar_col};"></div>
                            <div style="width:{max(1.0, tm['right_flank_pct'])}%;background:var(--seg-mid);"></div>
                        </div>
                    </div>
                    <div class="mt-bar-col">
                        <div class="mt-lbl">Thirds <span>Def {tm['defensive_pct']:.0f}% · Mid {tm['middle_pct']:.0f}% · Att {tm['attacking_pct']:.0f}%</span></div>
                        <div class="seg-track">
                            <div style="width:{max(1.0, tm['defensive_pct'])}%;background:var(--seg-muted);"></div>
                            <div style="width:{max(1.0, tm['middle_pct'])}%;background:{bar_col};"></div>
                            <div style="width:{max(1.0, tm['attacking_pct'])}%;background:#3DDC84;"></div>
                        </div>
                    </div>
                </div>
            </div>
            """

        # Pass table rows (Page 3 — show up to 14 rows cleanly on Page 3)
        all_passes = self.events.all_passes
        max_pass_len = max((float(p["length_m"]) for p in all_passes), default=40.0) or 40.0
        sel_pnum = assets["selected_pass"]["pass_number"] if assets["selected_pass"] else None
        shown_passes = all_passes[:14]
        pass_rows_html = []
        for p in shown_passes:
            is_ok = bool(p["is_completed"])
            dot_c = "dot-home" if p["team_id"] == 0 else "dot-away"
            t_short = "T0 Home" if p["team_id"] == 0 else "T1 Away"
            out_cls = "pill-ok" if is_ok else "pill-miss"
            out_txt = "COMPLETED" if is_ok else "INTERCEPTED"
            p_from = p.get("player_tag") or self.sa.get_player_tag(int(p["player_id"]))
            p_to = p.get("target_tag") or self.sa.get_player_tag(int(p["target_id"]))
            to_lbl = _esc(p_to) if is_ok else f"{_esc(p_to)} <span class='muted'>(Opp)</span>"
            len_pct = min(100.0, (float(p["length_m"]) / max_pass_len) * 100.0)
            bar_c = "#3DDC84" if is_ok else "#E5484D"
            row_cls = "row-hl" if (sel_pnum is not None and p["pass_number"] == sel_pnum) else ""
            pass_rows_html.append(
                f"<tr class='{row_cls}'>"
                f"<td class='mono bold'>#{p['pass_number']:02d}</td>"
                f"<td class='mono muted'>{p['time_sec']:.1f}s–{p['end_time_sec']:.1f}s</td>"
                f"<td><span class='dot {dot_c}'></span>{t_short}</td>"
                f"<td class='mono bold'>{_esc(p_from)}</td>"
                f"<td class='mono'>{to_lbl}</td>"
                f"<td><span class='pill {out_cls}'>{out_txt}</span></td>"
                f"<td class='muted'>{_esc(p['subtype'])}</td>"
                f"<td class='num mono'><div class='bar-cell'><span>{p['length_m']:.1f} m</span>"
                f"<div class='bar-trk'><div class='bar-fl' style='width:{len_pct:.0f}%;background:{bar_c};'></div></div></div></td>"
                f"<td class='num mono'>{p['avg_speed_kmh']:.1f}</td>"
                f"<td class='num mono muted'>{p['peak_speed_kmh']:.1f}</td>"
                f"<td class='num mono muted'>{p['duration_sec']:.2f}s</td>"
                f"<td class='muted'>{_esc(p['zone'])}</td>"
                f"</tr>"
            )
        extra_pass_note = (
            f"<div class='table-note'>Showing first {len(shown_passes)} of {len(all_passes)} passes. Export Passes CSV from the Match Centre for the full sequence.</div>"
            if len(all_passes) > len(shown_passes)
            else ""
        )

        # Optional Broadcast Verification card on Page 3 when table leaves comfortable vertical room
        bcast_block_p3 = ""
        sp_cur = assets["selected_pass"]
        if sp_cur and b64_bcast and len(shown_passes) <= 10:
            sp_t_lbl = "Team 0 (Home)" if sp_cur["team_id"] == 0 else "Team 1 (Away)"
            sp_arr = "→" if sp_cur["is_completed"] else "✕"
            sp_c_from = sp_cur.get("player_tag") or self.sa.get_player_tag(int(sp_cur["player_id"]))
            sp_c_to = sp_cur.get("target_tag") or self.sa.get_player_tag(int(sp_cur["target_id"]))
            bcast_block_p3 = f"""
            <div class="bcast-card">
              <div class="bcast-img-wrap">
                <img src="{b64_bcast}" alt="Broadcast Verification Frame"/>
              </div>
              <div class="bcast-info">
                <div class="bcast-kicker">BROADCAST VISUAL VERIFICATION · FRAME {sp_cur['mid_frame']} (t = {sp_cur['mid_frame']/self.fps:.1f}s)</div>
                <div class="bcast-title">Pass #{sp_cur['pass_number']:02d} — {sp_t_lbl} · {_esc(sp_c_from)} {sp_arr} {_esc(sp_c_to)}</div>
                <div class="bcast-desc">
                  Synchronized broadcast mid-flight frame verifying kick-to-reception kinematics ({sp_cur['length_m']:.1f} m straight / {sp_cur['arc_length_m']:.1f} m arc,
                  {sp_cur['avg_speed_kmh']:.1f} km/h avg, {sp_cur['peak_speed_kmh']:.1f} km/h peak) from {_esc(sp_cur['start_zone'])} to {_esc(sp_cur['zone'])}.
                </div>
                <div class="bcast-split">
                  <div><span>HOME PASSING</span><strong>{self.poss['team0_passes']}/{self.poss['team0_passes_attempted']} ({self.poss['team0_pass_accuracy']}%)</strong></div>
                  <div><span>AWAY PASSING</span><strong>{self.poss['team1_passes']}/{self.poss['team1_passes_attempted']} ({self.poss['team1_pass_accuracy']}%)</strong></div>
                  <div><span>AVG LENGTH</span><strong>{self.poss['avg_pass_length_m']} m</strong></div>
                  <div><span>AVG SPEED</span><strong>{self.poss['avg_pass_speed_kmh']} km/h</strong></div>
                </div>
              </div>
            </div>
            """

        # Featured pass meta bar (Page 3)
        sp = assets["selected_pass"]
        if sp:
            sp_ok = bool(sp["is_completed"])
            sp_arrow = "→" if sp_ok else "✕"
            sp_pill = "pill-ok" if sp_ok else "pill-miss"
            sp_status = "COMPLETED" if sp_ok else "INTERCEPTED"
            sp_from = sp.get("player_tag") or self.sa.get_player_tag(int(sp["player_id"]))
            sp_to = sp.get("target_tag") or self.sa.get_player_tag(int(sp["target_id"]))
            featured_pass_block = f"""
            <div class="panel-box">
                <div class="panel-head">
                    <span>FEATURED PASS · #{sp['pass_number']:02d} ({_esc(sp_from)} {sp_arrow} {_esc(sp_to)})</span>
                    <span class="pill {sp_pill}">{sp_status}</span>
                </div>
                <img class="pitch-img" src="{b64_feat_pass}" alt="Featured Pass 2D Freeze-Frame"/>
                <div class="feat-meta-strip">
                    <div><span>LENGTH</span><strong>{sp['length_m']:.1f} m</strong></div>
                    <div><span>AVG SPEED</span><strong>{sp['avg_speed_kmh']:.0f} km/h</strong></div>
                    <div><span>PEAK SPEED</span><strong>{sp['peak_speed_kmh']:.0f} km/h</strong></div>
                    <div><span>FLIGHT</span><strong>{sp['duration_sec']:.2f} s</strong></div>
                    <div><span>PROGRESSION</span><strong>{sp['forward_gain_m']:+.1f} m</strong></div>
                </div>
            </div>
            """
        else:
            featured_pass_block = """
            <div class="panel-box empty-box">
                <div class="panel-head"><span>FEATURED PASS</span><span>N/A</span></div>
                <div class="empty-msg">No pass events detected in this clip.</div>
            </div>
            """

        # Spotlight player FIFA 5-Zone panel (Page 4)
        spot_p = assets["spotlight_profile"]
        spot_m = assets["spotlight_metrics"]
        spot_pid = assets["spotlight_pid"]
        spot_tag = self.sa.get_player_tag(spot_pid) if spot_pid is not None else "-"
        if spot_p and spot_m:
            s_tid = assets["spotlight_tid"]
            s_dot = "dot-home" if s_tid == 0 else "dot-away"
            s_team_lbl = "T0 HOME" if s_tid == 0 else "T1 AWAY"
            s_ocr_sfx = " · OCR VERIFIED" if spot_pid in self.sa.player_jerseys else ""
            sz_rows = []
            for zname, lo, hi, zcol in SPEED_ZONES:
                zd = spot_p["zone_distance_m"].get(zname, 0.0)
                zp = spot_p["zone_pct"].get(zname, 0.0)
                zrng = f"≥{int(lo)}" if hi >= 90 else f"{int(lo)}–{int(hi)}"
                sz_rows.append(
                    f"<div class='sz-r'>"
                    f"<div class='sz-top'><span><i style='background:{zcol};'></i>{zname} <em class='muted'>({zrng} km/h)</em></span>"
                    f"<span class='mono'>{zd:.1f} m <em class='muted'>· {zp:.0f}%</em></span></div>"
                    f"<div class='sz-trk'><div class='sz-fl' style='width:{min(100.0, zp):.0f}%;background:{zcol};'></div></div>"
                    f"</div>"
                )
            sprints = spot_p.get("sprint_events", [])
            if sprints:
                sp_chips = "".join(
                    f"<span class='sp-chip'>{s0:.1f}–{s1:.1f}s · {pk:.1f} km/h</span>"
                    for s0, s1, pk in sprints[:4]
                )
                sp_sec = f"<div class='sp-wrap'><div class='sp-lbl'>DETECTED SPRINT BURSTS ({len(sprints)})</div><div class='sp-list'>{sp_chips}</div></div>"
            else:
                sp_sec = "<div class='sp-empty'>No sustained sprint bursts (≥21 km/h for ≥0.4s) in this clip.</div>"

            spotlight_zone_html = f"""
            <div class="zone-card">
                <div class="zone-head">
                    <div>
                        <div class="zone-kicker"><span class="dot {s_dot}"></span>PLAYER {_esc(spot_tag)} · {s_team_lbl}{s_ocr_sfx}</div>
                        <div class="zone-sub">{_esc(spot_m['tactical_zone'])}</div>
                    </div>
                    <div class="zone-stat-pair">
                        <div><span>DIST (m)</span><strong>{spot_m['distance_m']}</strong></div>
                        <div><span>TOP (km/h)</span><strong>{spot_p['top_speed_kmh']}</strong></div>
                        <div><span>ACCEL (m/s²)</span><strong>{spot_p['peak_accel_ms2']}</strong></div>
                    </div>
                </div>
                <div class="zone-sec-lbl">FIFA 5-ZONE INTENSITY BREAKDOWN</div>
                {''.join(sz_rows)}
                {sp_sec}
            </div>
            """
        else:
            spotlight_zone_html = "<div class='zone-card'><div class='empty-msg'>No player physical telemetry available.</div></div>"

        # Match Physical Leaderboard (Top 12 by Top Speed, Page 4)
        lb_sorted = self.profiles[:12]
        max_d = max((float(p["distance_m"]) for p in lb_sorted), default=80.0) or 80.0
        max_v = max((float(p["top_speed_kmh"]) for p in lb_sorted), default=28.0) or 28.0
        max_h = max((float(p["hsr_distance_m"]) for p in lb_sorted), default=20.0) or 20.0

        lb_rows_html = []
        for rank, p in enumerate(lb_sorted, start=1):
            is_h = int(p["team_id"]) == 0
            dot_c = "dot-home" if is_h else "dot-away"
            t_bar = "#E5484D" if is_h else "#22D3EE"
            t_lbl = "T0 Home" if is_h else "T1 Away"
            p_tag = p.get("player_tag") or self.sa.get_player_tag(int(p["player_id"]))
            p_lbl = f"{p_tag} (GK)" if p.get("is_gk") else p_tag
            d_pct = min(100.0, (float(p["distance_m"]) / max_d) * 100.0)
            v_pct = min(100.0, (float(p["top_speed_kmh"]) / max_v) * 100.0)
            h_pct = min(100.0, (float(p["hsr_distance_m"]) / max_h) * 100.0)
            sp_n = int(p["sprint_count"])
            sp_cell = f"<span class='sp-badge'>{sp_n}</span>" if sp_n > 0 else "<span class='muted'>0</span>"
            row_cls = "row-hl" if (spot_pid is not None and int(p["player_id"]) == spot_pid) else ""
            lb_rows_html.append(
                f"<tr class='{row_cls}'>"
                f"<td class='mono {'accent-txt bold' if rank <= 3 else 'muted'}'>{rank:02d}</td>"
                f"<td class='mono bold'><span class='dot {dot_c}'></span>{_esc(p_lbl)}</td>"
                f"<td class='muted'>{t_lbl}</td>"
                f"<td class='num mono'><div class='bar-cell'><span>{p['distance_m']:.1f} m</span>"
                f"<div class='bar-trk'><div class='bar-fl' style='width:{d_pct:.0f}%;background:{t_bar};'></div></div></div></td>"
                f"<td class='num mono'>{p['avg_speed_kmh']:.1f}</td>"
                f"<td class='num mono bold'><div class='bar-cell'><span>{p['top_speed_kmh']:.1f}</span>"
                f"<div class='bar-trk'><div class='bar-fl' style='width:{v_pct:.0f}%;background:#3DDC84;'></div></div></div></td>"
                f"<td class='num mono'><div class='bar-cell'><span>{p['hsr_distance_m']:.1f} m</span>"
                f"<div class='bar-trk'><div class='bar-fl' style='width:{h_pct:.0f}%;background:#FFD21F;'></div></div></div></td>"
                f"<td class='num mono muted'>{p['sprint_distance_m']:.1f} m</td>"
                f"<td class='num mono'>{sp_cell}</td>"
                f"<td class='num mono muted'>{p['peak_accel_ms2']:.2f}</td>"
                f"</tr>"
            )

        # SVG Brand Mark
        brand_svg = (
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="2" y="4" width="20" height="16" rx="2"/>'
            '<line x1="12" y1="4" x2="12" y2="20"/>'
            '<circle cx="12" cy="12" r="3.2"/>'
            "</svg>"
        )

        p0_pct = self.poss["team0_possession_pct"]
        p1_pct = self.poss["team1_possession_pct"]

        return f"""<!DOCTYPE html>
<html lang="en" data-theme="{theme}">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Pitchsight Scouting Dossier — {_esc(self.match_title)}</title>
<style>
  :root, [data-theme="dark"] {{
    --bg-outer: #070D18;
    --bg-page: #0B1220;
    --bg-surface: #111B2E;
    --bg-elevated: #172540;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --txt-pri: #F3F5F8;
    --txt-sec: #94A3B8;
    --txt-muted: #64748B;
    --accent: #FFD21F;
    --accent-soft: rgba(255, 210, 31, 0.13);
    --accent-bdr: rgba(255, 210, 31, 0.36);
    --home: #E5484D;
    --away: #22D3EE;
    --amber: #FFD21F;
    --seg-muted: rgba(255, 255, 255, 0.22);
    --seg-mid: rgba(255, 255, 255, 0.44);
    --track-bg: rgba(255, 255, 255, 0.07);
    --row-hl: rgba(255, 210, 31, 0.10);
    --thead-bg: rgba(255, 255, 255, 0.025);
    --pill-ok-bg: rgba(61, 220, 132, 0.14);
    --pill-ok-txt: #3DDC84;
    --pill-miss-bg: rgba(229, 72, 77, 0.15);
    --pill-miss-txt: #F87171;
  }}

  [data-theme="light"] {{
    --bg-outer: #E2E8F0;
    --bg-page: #FFFFFF;
    --bg-surface: #F8FAFC;
    --bg-elevated: #F1F5F9;
    --border-subtle: #E2E8F0;
    --border-strong: #CBD5E1;
    --txt-pri: #0F172A;
    --txt-sec: #475569;
    --txt-muted: #64748B;
    --accent: #1B3A6B;
    --accent-soft: rgba(27, 58, 107, 0.08);
    --accent-bdr: rgba(27, 58, 107, 0.28);
    --home: #DC2626;
    --away: #2563EB;
    --amber: #D97706;
    --seg-muted: #CBD5E1;
    --seg-mid: #94A3B8;
    --track-bg: #E2E8F0;
    --row-hl: rgba(27, 58, 107, 0.07);
    --thead-bg: #F1F5F9;
    --pill-ok-bg: rgba(5, 150, 105, 0.12);
    --pill-ok-txt: #047857;
    --pill-miss-bg: rgba(220, 38, 38, 0.11);
    --pill-miss-txt: #B91C1C;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: var(--bg-outer);
    color: var(--txt-pri);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  .mono {{ font-family: "JetBrains Mono", "Cascadia Code", "Consolas", monospace; font-variant-numeric: tabular-nums; }}
  .bold {{ font-weight: 600; }}
  .muted {{ color: var(--txt-muted); }}
  .accent-txt {{ color: var(--accent); }}

  /* Floating Screen-Only Print Toolbar */
  .screen-toolbar {{
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(15, 18, 24, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #F3F5F8;
  }}
  .tb-left {{ display: flex; align-items: center; gap: 10px; font-size: 13px; font-weight: 600; }}
  .tb-tag {{ font-size: 11px; color: #94A3B8; font-weight: 500; }}
  .tb-actions {{ display: flex; align-items: center; gap: 8px; }}
  .tb-btn {{
    appearance: none;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: #141923;
    color: #F3F5F8;
    border-radius: 7px;
    padding: 6px 13px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tb-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .tb-btn-primary {{
    background: #3DDC84;
    border-color: #3DDC84;
    color: #04130D;
  }}
  .tb-btn-primary:hover {{ background: #3DDC84; color: #04130D; }}

  /* A4 Page Canvas */
  .pages-wrap {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 18px;
    padding: 20px 12px 36px;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    background: var(--bg-page);
    color: var(--txt-pri);
    padding: 10mm 11mm 9mm 11mm;
    display: flex;
    flex-direction: column;
    position: relative;
    overflow: hidden;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
    page-break-after: always;
    break-after: page;
  }}
  .page:last-child {{ page-break-after: auto; break-after: auto; }}

  /* Page Header & Running Bar */
  .report-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding-bottom: 9px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 10px;
  }}
  .brand-row {{ display: flex; align-items: center; gap: 9px; flex-shrink: 0; }}
  .brand-mark {{
    width: 30px; height: 30px; border-radius: 8px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-bdr);
    color: var(--accent);
    display: inline-flex; align-items: center; justify-content: center;
  }}
  .brand-title {{ font-size: 15px; font-weight: 700; letter-spacing: -0.02em; }}
  .brand-kicker {{ font-size: 9px; font-weight: 600; color: var(--accent); text-transform: uppercase; letter-spacing: 0.12em; }}
  .hdr-right {{ text-align: right; min-width: 0; }}
  .match-name {{ font-size: 11.8px; font-weight: 600; color: var(--txt-pri); }}
  .match-meta {{ font-size: 8.3px; color: var(--txt-sec); margin-top: 2px; white-space: nowrap; }}

  .running-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 10px;
    font-size: 9.5px;
    color: var(--txt-muted);
  }}
  .running-head strong {{ color: var(--txt-pri); font-weight: 600; }}

  /* Dots & Pills */
  .dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; vertical-align: middle; }}
  .dot-home {{ background: var(--home); }}
  .dot-away {{ background: var(--away); }}
  .dot-accent {{ background: var(--accent); }}
  .pill {{
    display: inline-block;
    font-family: "JetBrains Mono", monospace;
    font-size: 8px;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 2px 7px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .pill-ok {{ background: var(--pill-ok-bg); color: var(--pill-ok-txt); border: 1px solid var(--accent-bdr); }}
  .pill-miss {{ background: var(--pill-miss-bg); color: var(--pill-miss-txt); border: 1px solid rgba(229, 72, 77, 0.30); }}

  /* Section Headers */
  .sec-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 5px;
    margin: 10px 0 8px;
    border-bottom: 1px solid var(--border-subtle);
  }}
  .sec-left {{ display: flex; align-items: baseline; gap: 7px; }}
  .sec-num {{ font-family: "JetBrains Mono", monospace; font-size: 9.5px; font-weight: 700; color: var(--accent); }}
  .sec-title {{ font-size: 11.5px; font-weight: 700; letter-spacing: -0.01em; color: var(--txt-pri); }}
  .sec-sub {{ font-size: 9px; color: var(--txt-muted); }}

  /* Possession Bar */
  .poss-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 9px 13px;
    margin-bottom: 9px;
  }}
  .poss-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
  .poss-side {{ display: flex; align-items: baseline; gap: 7px; }}
  .poss-team {{ font-size: 10px; font-weight: 600; color: var(--txt-sec); }}
  .poss-pct {{ font-size: 15px; font-weight: 700; color: var(--txt-pri); }}
  .poss-det {{ font-size: 9px; color: var(--txt-muted); }}
  .poss-track {{ display: flex; height: 6px; border-radius: 999px; overflow: hidden; gap: 2px; background: var(--track-bg); }}

  /* 4-Column KPI Strip */
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    overflow: hidden;
    margin-bottom: 9px;
  }}
  .kpi-cell {{ padding: 9px 12px; border-right: 1px solid var(--border-subtle); }}
  .kpi-cell:last-child {{ border-right: none; }}
  .kpi-lbl {{ font-size: 8.2px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: var(--txt-muted); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 16px; font-weight: 700; letter-spacing: -0.02em; color: var(--txt-pri); line-height: 1.15; }}
  .kpi-sub {{ font-size: 8.5px; color: var(--txt-sec); margin-top: 3px; }}

  /* Executive Insights 2x2 */
  .insights-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .insight-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-left-width: 3px;
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .ins-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; }}
  .ins-tag {{ font-size: 7.8px; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; }}
  .ins-metric {{ font-family: "JetBrains Mono", monospace; font-size: 8px; color: var(--txt-sec); }}
  .ins-title {{ font-size: 10.5px; font-weight: 700; color: var(--txt-pri); margin-bottom: 3px; line-height: 1.25; }}
  .ins-body {{ font-size: 8.8px; color: var(--txt-sec); line-height: 1.42; }}

  /* 2-Column Visual Grids */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .grid-spot {{ display: grid; grid-template-columns: 1.28fr 1fr; gap: 10px; align-items: stretch; }}

  .panel-box {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 7px 8px;
    display: flex;
    flex-direction: column;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 8.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--txt-sec);
    margin-bottom: 5px;
  }}
  .pitch-img {{
    width: 100%;
    height: auto;
    border-radius: 6px;
    display: block;
    object-fit: contain;
  }}
  .chart-img {{
    width: 100%;
    height: auto;
    border-radius: 6px;
    display: block;
  }}

  /* Team Compactness Distribution Box */
  .mini-team-box {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 7px 9px;
    margin-top: 7px;
  }}
  .mt-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 5px; gap: 4px; }}
  .mt-name {{ font-size: 9.5px; font-weight: 700; color: var(--txt-pri); }}
  .mt-meta {{ font-family: "JetBrains Mono", monospace; font-size: 7.8px; color: var(--txt-muted); }}
  .mt-bars {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .mt-lbl {{ display: flex; justify-content: space-between; font-size: 7.8px; color: var(--txt-sec); margin-bottom: 3px; }}
  .mt-lbl span {{ font-family: "JetBrains Mono", monospace; font-size: 7.4px; color: var(--txt-pri); }}
  .seg-track {{ display: flex; height: 4px; border-radius: 999px; overflow: hidden; gap: 1.5px; background: var(--track-bg); }}

  /* Featured Pass Meta Strip */
  .feat-meta-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 4px;
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid var(--border-subtle);
    text-align: center;
  }}
  .feat-meta-strip span {{ display: block; font-size: 7px; color: var(--txt-muted); letter-spacing: 0.06em; }}
  .feat-meta-strip strong {{ display: block; font-family: "JetBrains Mono", monospace; font-size: 9.5px; color: var(--txt-pri); margin-top: 1px; }}

  /* Data Tables */
  .tbl-wrap {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    overflow: hidden;
  }}
  table.rep-tbl {{ width: 100%; border-collapse: collapse; font-size: 8.6px; }}
  table.rep-tbl thead th {{
    background: var(--thead-bg);
    color: var(--txt-muted);
    font-size: 7.4px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    text-align: left;
    padding: 6px 7px;
    border-bottom: 1px solid var(--border-subtle);
    white-space: nowrap;
  }}
  table.rep-tbl thead th.num {{ text-align: right; }}
  table.rep-tbl tbody td {{
    padding: 5.3px 7px;
    border-bottom: 1px solid var(--border-subtle);
    color: var(--txt-pri);
    white-space: nowrap;
  }}
  table.rep-tbl tbody tr:last-child td {{ border-bottom: none; }}
  table.rep-tbl tbody tr.row-hl td {{ background: var(--row-hl); }}
  table.rep-tbl tbody td.num {{ text-align: right; }}

  .bar-cell {{ display: flex; flex-direction: column; align-items: flex-end; gap: 2.5px; }}
  .bar-trk {{ width: 44px; height: 3px; border-radius: 999px; background: var(--track-bg); overflow: hidden; }}
  .bar-fl {{ height: 100%; border-radius: 999px; }}
  .sp-badge {{
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 17px; height: 15px; padding: 0 5px; border-radius: 999px;
    font-size: 8px; font-weight: 700;
    background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-bdr);
  }}
  .table-note {{ font-size: 8px; color: var(--txt-muted); margin-top: 5px; }}

  /* Page 4: FIFA 5-Zone Card */
  .zone-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .zone-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;
    padding-bottom: 7px; margin-bottom: 7px;
    border-bottom: 1px solid var(--border-subtle);
  }}
  .zone-kicker {{ font-size: 9.5px; font-weight: 700; color: var(--txt-pri); white-space: nowrap; }}
  .zone-sub {{ font-size: 7.8px; color: var(--txt-muted); margin-top: 2px; }}
  .zone-stat-pair {{ display: flex; gap: 9px; text-align: right; flex-shrink: 0; }}
  .zone-stat-pair span {{ display: block; font-size: 6.5px; color: var(--txt-muted); letter-spacing: 0.04em; white-space: nowrap; }}
  .zone-stat-pair strong {{ display: block; font-family: "JetBrains Mono", monospace; font-size: 9.8px; color: var(--txt-pri); white-space: nowrap; }}

  /* Page 1 Matchup Summary Bar & Page 3 Broadcast Verification Card */
  .matchup-strip {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 9px 12px;
    margin-top: 10px;
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
    text-align: center;
  }}
  .mu-cell {{ border-right: 1px solid var(--border-subtle); padding: 0 4px; }}
  .mu-cell:last-child {{ border-right: none; }}
  .mu-lbl {{ font-size: 7.2px; font-weight: 700; color: var(--txt-muted); text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 4px; }}
  .mu-vals {{ font-family: "JetBrains Mono", monospace; font-size: 9.8px; font-weight: 700; }}
  .mu-h {{ color: var(--home); }}
  .mu-a {{ color: var(--away); }}
  .mu-sep {{ color: var(--txt-muted); font-weight: 500; margin: 0 3px; }}

  .bcast-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 9px 10px;
    margin-top: 10px;
    display: grid;
    grid-template-columns: 1.05fr 1.35fr;
    gap: 12px;
    align-items: center;
  }}
  .bcast-img-wrap img {{ width: 100%; height: auto; border-radius: 6px; display: block; border: 1px solid var(--border-subtle); }}
  .bcast-kicker {{ font-family: "JetBrains Mono", monospace; font-size: 7.6px; font-weight: 700; color: var(--accent); letter-spacing: 0.08em; margin-bottom: 4px; }}
  .bcast-title {{ font-size: 11px; font-weight: 700; color: var(--txt-pri); margin-bottom: 5px; }}
  .bcast-desc {{ font-size: 8.6px; color: var(--txt-sec); line-height: 1.48; margin-bottom: 8px; }}
  .bcast-split {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    padding-top: 7px;
    border-top: 1px solid var(--border-subtle);
  }}
  .bcast-split span {{ display: block; font-size: 6.8px; color: var(--txt-muted); letter-spacing: 0.05em; }}
  .bcast-split strong {{ display: block; font-family: "JetBrains Mono", monospace; font-size: 9px; color: var(--txt-pri); margin-top: 2px; }}
  .zone-sec-lbl {{ font-size: 7.5px; font-weight: 700; letter-spacing: 0.08em; color: var(--txt-muted); margin-bottom: 5px; }}
  .sz-r {{ margin-bottom: 5px; }}
  .sz-top {{ display: flex; justify-content: space-between; font-size: 8.3px; margin-bottom: 2.5px; }}
  .sz-top i {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 5px; }}
  .sz-top em {{ font-style: normal; font-size: 7.6px; }}
  .sz-trk {{ width: 100%; height: 4px; border-radius: 999px; background: var(--track-bg); overflow: hidden; }}
  .sz-fl {{ height: 100%; border-radius: 999px; }}
  .sp-wrap {{ margin-top: 5px; padding-top: 6px; border-top: 1px solid var(--border-subtle); }}
  .sp-lbl {{ font-size: 7.2px; font-weight: 700; letter-spacing: 0.08em; color: var(--txt-muted); margin-bottom: 4px; }}
  .sp-list {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .sp-chip {{
    font-family: "JetBrains Mono", monospace; font-size: 8px; font-weight: 600;
    padding: 2px 7px; border-radius: 999px;
    background: var(--pill-miss-bg); color: var(--pill-miss-txt); border: 1px solid rgba(229, 72, 77, 0.30);
  }}
  .sp-empty {{ font-size: 8px; color: var(--txt-muted); margin-top: 5px; padding-top: 5px; border-top: 1px solid var(--border-subtle); }}

  /* Team Physical Comparison Strip */
  .phys-cmp {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 8px 0 4px;
  }}
  .phys-cmp-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 7px 11px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .phys-cmp-lbl {{ font-size: 9.5px; font-weight: 700; }}
  .phys-cmp-vals {{ display: flex; gap: 13px; text-align: right; }}
  .phys-cmp-vals span {{ display: block; font-size: 7px; color: var(--txt-muted); text-transform: uppercase; }}
  .phys-cmp-vals strong {{ display: block; font-family: "JetBrains Mono", monospace; font-size: 10.5px; color: var(--txt-pri); }}

  /* Methodology Footnote */
  .method-note {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 7.8px;
    color: var(--txt-sec);
    line-height: 1.42;
    margin-top: 8px;
  }}
  .method-note strong {{ color: var(--txt-pri); }}

  /* Page Footer */
  .page-footer {{
    margin-top: auto;
    padding-top: 7px;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    font-size: 8px;
    color: var(--txt-muted);
  }}

  .empty-box {{ justify-content: center; align-items: center; min-height: 180px; }}
  .empty-msg {{ font-size: 9.5px; color: var(--txt-muted); padding: 20px; text-align: center; }}

  @page {{ size: A4 portrait; margin: 0; }}
  @media print {{
    html, body {{ background: var(--bg-page) !important; }}
    .screen-toolbar {{ display: none !important; }}
    .pages-wrap {{ padding: 0 !important; gap: 0 !important; display: block !important; }}
    .page {{
      box-shadow: none !important;
      margin: 0 !important;
      width: 210mm !important;
      height: 297mm !important;
    }}
  }}
</style>
</head>
<body>

<div class="screen-toolbar">
  <div class="tb-left">
    <span class="brand-mark" style="width:24px;height:24px;">{brand_svg}</span>
    <span>Pitchsight Scouting Dossier</span>
    <span class="tb-tag">· {_esc(self.match_title)} · 4 A4 Pages</span>
  </div>
  <div class="tb-actions">
    <button class="tb-btn" onclick="toggleTheme()">Toggle Light / Dark</button>
    <button class="tb-btn tb-btn-primary" onclick="window.print()">Print / Save PDF</button>
  </div>
</div>

<div class="pages-wrap">

  <!-- ===================== PAGE 1: EXECUTIVE SUMMARY & FORMATIONS ===================== -->
  <section class="page">
    <header class="report-header">
      <div class="brand-row">
        <div class="brand-mark">{brand_svg}</div>
        <div>
          <div class="brand-kicker">Match Scouting Dossier</div>
          <div class="brand-title">Pitchsight</div>
        </div>
      </div>
      <div class="hdr-right">
        <div class="match-name">{_esc(self.match_title)}</div>
        <div class="match-meta mono">{clip_sec:.1f}s · {len(self.sa.player_tracks)} Players · {ball_cov:.1f}% Ball Lock · {_esc(cal_badge)}</div>
      </div>
    </header>

    <div class="poss-card">
      <div class="poss-top">
        <div class="poss-side">
          <span class="poss-team"><span class="dot dot-home"></span>Team 0 · Home</span>
          <span class="poss-pct mono">{p0_pct:.1f}%</span>
          <span class="poss-det mono">{self.poss['team0_possession_sec']}s · {self.poss['team0_passes']}/{self.poss['team0_passes_attempted']} passes</span>
        </div>
        <div class="poss-side">
          <span class="poss-det mono">{self.poss['team1_passes']}/{self.poss['team1_passes_attempted']} passes · {self.poss['team1_possession_sec']}s</span>
          <span class="poss-pct mono">{p1_pct:.1f}%</span>
          <span class="poss-team">Team 1 · Away<span class="dot dot-away" style="margin:0 0 0 5px;"></span></span>
        </div>
      </div>
      <div class="poss-track">
        <div style="width:{p0_pct}%;background:var(--home);"></div>
        <div style="width:{p1_pct}%;background:var(--away);"></div>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-lbl"><span class="dot dot-accent"></span>Passes &amp; Accuracy</div>
        <div class="kpi-val mono">{self.poss['total_passes']} / {self.poss['total_passes_attempted']}</div>
        <div class="kpi-sub">{self.poss['total_pass_accuracy']}% accuracy · H {self.poss['team0_pass_accuracy']}% / A {self.poss['team1_pass_accuracy']}%</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl">Avg Pass Telemetry</div>
        <div class="kpi-val mono">{self.poss['avg_pass_length_m']} m</div>
        <div class="kpi-sub">Mean flight speed {self.poss['avg_pass_speed_kmh']} km/h</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl">Defensive Line Height</div>
        <div class="kpi-val mono">{self.td0['avg_def_line_m']} / {self.td1['avg_def_line_m']} m</div>
        <div class="kpi-sub">Home block {self.td0['avg_block_length_m']}m · Away {self.td1['avg_block_length_m']}m</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl">Peak Speed &amp; HSR</div>
        <div class="kpi-val mono">{top_spd_str}</div>
        <div class="kpi-sub">{_esc(top_spd_sub)}</div>
      </div>
    </div>

    <div class="sec-head" style="margin-top:4px;">
      <div class="sec-left"><span class="sec-num">01</span><span class="sec-title">Executive Tactical &amp; Physical Brief</span></div>
      <span class="sec-sub">Automatically synthesized from calibrated tracking &amp; pass events</span>
    </div>
    <div class="insights-grid">{insight_cards_html}</div>

    <div class="sec-head">
      <div class="sec-left"><span class="sec-num">02</span><span class="sec-title">11v11 Team Formations &amp; Spatial Balance</span></div>
      <span class="sec-sub">FIFA 105×68m average convex-hull shape &amp; territorial splits</span>
    </div>
    <div class="grid-2">
      <div>
        <div class="panel-box">
          <div class="panel-head"><span><span class="dot dot-home"></span>Team 0 (Home) · Tactical Shape</span><span class="mono">{self.tm0['player_count']} Players</span></div>
          <img class="pitch-img" src="{b64_t0_form}" alt="Team 0 Formation"/>
        </div>
        {_team_dist_card(self.tm0, "Team 0 (Home)", "var(--home)", "dot-home")}
      </div>
      <div>
        <div class="panel-box">
          <div class="panel-head"><span><span class="dot dot-away"></span>Team 1 (Away) · Tactical Shape</span><span class="mono">{self.tm1['player_count']} Players</span></div>
          <img class="pitch-img" src="{b64_t1_form}" alt="Team 1 Formation"/>
        </div>
        {_team_dist_card(self.tm1, "Team 1 (Away)", "var(--away)", "dot-away")}
      </div>
    </div>

    <div class="matchup-strip">
      <div class="mu-cell">
        <div class="mu-lbl">Possession</div>
        <div class="mu-vals"><span class="mu-h">{p0_pct:.0f}%</span><span class="mu-sep">/</span><span class="mu-a">{p1_pct:.0f}%</span></div>
      </div>
      <div class="mu-cell">
        <div class="mu-lbl">Pass Accuracy</div>
        <div class="mu-vals"><span class="mu-h">{self.poss['team0_pass_accuracy']:.0f}%</span><span class="mu-sep">/</span><span class="mu-a">{self.poss['team1_pass_accuracy']:.0f}%</span></div>
      </div>
      <div class="mu-cell">
        <div class="mu-lbl">Team Distance</div>
        <div class="mu-vals"><span class="mu-h">{self.phys0['total_distance_m']:.0f}m</span><span class="mu-sep">/</span><span class="mu-a">{self.phys1['total_distance_m']:.0f}m</span></div>
      </div>
      <div class="mu-cell">
        <div class="mu-lbl">HSR &gt;18 km/h</div>
        <div class="mu-vals"><span class="mu-h">{self.phys0['hsr_distance_m']:.0f}m</span><span class="mu-sep">/</span><span class="mu-a">{self.phys1['hsr_distance_m']:.0f}m</span></div>
      </div>
      <div class="mu-cell">
        <div class="mu-lbl">Sprint Efforts</div>
        <div class="mu-vals"><span class="mu-h">{self.phys0['total_sprints']}</span><span class="mu-sep">/</span><span class="mu-a">{self.phys1['total_sprints']}</span></div>
      </div>
      <div class="mu-cell">
        <div class="mu-lbl">High Press ≤4.5m</div>
        <div class="mu-vals"><span class="mu-h">{self.td0['high_press_pct']:.1f}%</span><span class="mu-sep">/</span><span class="mu-a">{self.td1['high_press_pct']:.1f}%</span></div>
      </div>
    </div>

    <footer class="page-footer">
      <span>Pitchsight Match Intelligence · {_esc(self.match_title)}</span>
      <span class="mono">Generated {gen_time} · Page 1 / 4</span>
    </footer>
  </section>

  <!-- ===================== PAGE 2: STRUCTURAL DYNAMICS, PRESSING & HEATMAPS ===================== -->
  <section class="page">
    <div class="running-head">
      <span><strong>Pitchsight</strong> · Structural Dynamics &amp; Territorial Occupancy</span>
      <span class="mono">{_esc(self.match_title)}</span>
    </div>

    <div class="sec-head" style="margin-top:0;">
      <div class="sec-left"><span class="sec-num">03</span><span class="sec-title">Structural Compactness &amp; Pressing Intensity</span></div>
      <span class="sec-sub">Time-series outfield block length, defensive line height &amp; ball-carrier pressure</span>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-lbl"><span class="dot dot-home"></span>Team 0 Def. Line</div>
        <div class="kpi-val mono">{self.td0['avg_def_line_m']} m</div>
        <div class="kpi-sub">Block {self.td0['avg_block_length_m']}m · Def–Mid gap {self.td0['avg_def_mid_gap_m']}m</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl"><span class="dot dot-away"></span>Team 1 Def. Line</div>
        <div class="kpi-val mono">{self.td1['avg_def_line_m']} m</div>
        <div class="kpi-sub">Block {self.td1['avg_block_length_m']}m · Def–Mid gap {self.td1['avg_def_mid_gap_m']}m</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl"><span class="dot dot-home"></span>Team 0 Pressing</div>
        <div class="kpi-val mono">{self.td0['avg_press_dist_m']} m</div>
        <div class="kpi-sub">High-press share (≤4.5m): {self.td0['high_press_pct']}%</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-lbl"><span class="dot dot-away"></span>Team 1 Pressing</div>
        <div class="kpi-val mono">{self.td1['avg_press_dist_m']} m</div>
        <div class="kpi-sub">High-press share (≤4.5m): {self.td1['high_press_pct']}%</div>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:8px;">
      <div class="panel-box">
        <div class="panel-head"><span>Block Depth &amp; Defensive Line Timeline</span><span class="mono">11v11</span></div>
        <img class="chart-img" src="{b64_shape}" alt="Comparative Structural Dynamics"/>
      </div>
      <div class="panel-box">
        <div class="panel-head"><span>Ball-Carrier Pressing Distance</span><span class="mono">High Press ≤4.5m</span></div>
        <img class="chart-img" src="{b64_press}" alt="Pressing Intensity"/>
      </div>
    </div>

    <div class="sec-head">
      <div class="sec-left"><span class="sec-num">04</span><span class="sec-title">Collective Pitch Occupancy Heatmaps</span></div>
      <span class="sec-sub">Kernel density estimation across all tracked outfield &amp; goalkeeper frames</span>
    </div>

    <div class="grid-2" style="margin-bottom:10px;">
      <div class="panel-box">
        <div class="panel-head"><span><span class="dot dot-home"></span>Team 0 (Home) · Collective KDE</span><span class="mono">Width {self.tm0['team_width_m']}m</span></div>
        <img class="pitch-img" src="{b64_t0_heat}" alt="Team 0 Heatmap"/>
      </div>
      <div class="panel-box">
        <div class="panel-head"><span><span class="dot dot-away"></span>Team 1 (Away) · Collective KDE</span><span class="mono">Width {self.tm1['team_width_m']}m</span></div>
        <img class="pitch-img" src="{b64_t1_heat}" alt="Team 1 Heatmap"/>
      </div>
    </div>

    <div class="tbl-wrap">
      <table class="rep-tbl">
        <thead>
          <tr>
            <th>Tactical Dimension</th>
            <th class="num"><span class="dot dot-home"></span>Team 0 (Home)</th>
            <th class="num"><span class="dot dot-away"></span>Team 1 (Away)</th>
            <th class="num">Delta (H − A)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="bold">Mean Defensive Line Height</td>
            <td class="num mono">{self.td0['avg_def_line_m']:.1f} m</td>
            <td class="num mono">{self.td1['avg_def_line_m']:.1f} m</td>
            <td class="num mono muted">{self.td0['avg_def_line_m'] - self.td1['avg_def_line_m']:+.1f} m</td>
          </tr>
          <tr>
            <td class="bold">Outfield Block Depth / Width</td>
            <td class="num mono">{self.td0['avg_block_length_m']:.1f} m / {self.td0['avg_block_width_m']:.1f} m</td>
            <td class="num mono">{self.td1['avg_block_length_m']:.1f} m / {self.td1['avg_block_width_m']:.1f} m</td>
            <td class="num mono muted">{self.td0['avg_block_length_m'] - self.td1['avg_block_length_m']:+.1f} m</td>
          </tr>
          <tr>
            <td class="bold">Defense–Midfield Vertical Gap</td>
            <td class="num mono">{self.td0['avg_def_mid_gap_m']:.1f} m</td>
            <td class="num mono">{self.td1['avg_def_mid_gap_m']:.1f} m</td>
            <td class="num mono muted">{self.td0['avg_def_mid_gap_m'] - self.td1['avg_def_mid_gap_m']:+.1f} m</td>
          </tr>
          <tr>
            <td class="bold">Nearest Presser to Ball / High-Press %</td>
            <td class="num mono">{self.td0['avg_press_dist_m']:.1f} m ({self.td0['high_press_pct']:.1f}%)</td>
            <td class="num mono">{self.td1['avg_press_dist_m']:.1f} m ({self.td1['high_press_pct']:.1f}%)</td>
            <td class="num mono muted">{self.td0['avg_press_dist_m'] - self.td1['avg_press_dist_m']:+.1f} m</td>
          </tr>
          <tr>
            <td class="bold">Channel Split (Left / Central / Right)</td>
            <td class="num mono">{self.tm0['left_flank_pct']:.0f}% / {self.tm0['center_pct']:.0f}% / {self.tm0['right_flank_pct']:.0f}%</td>
            <td class="num mono">{self.tm1['left_flank_pct']:.0f}% / {self.tm1['center_pct']:.0f}% / {self.tm1['right_flank_pct']:.0f}%</td>
            <td class="num mono muted">{self.tm0['center_pct'] - self.tm1['center_pct']:+.0f}% ctr</td>
          </tr>
          <tr>
            <td class="bold">Pitch Thirds (Def / Mid / Att)</td>
            <td class="num mono">{self.tm0['defensive_pct']:.0f}% / {self.tm0['middle_pct']:.0f}% / {self.tm0['attacking_pct']:.0f}%</td>
            <td class="num mono">{self.tm1['defensive_pct']:.0f}% / {self.tm1['middle_pct']:.0f}% / {self.tm1['attacking_pct']:.0f}%</td>
            <td class="num mono muted">{self.tm0['attacking_pct'] - self.tm1['attacking_pct']:+.0f}% att</td>
          </tr>
        </tbody>
      </table>
    </div>

    <footer class="page-footer">
      <span>Pitchsight Match Intelligence · {_esc(self.match_title)}</span>
      <span class="mono">Generated {gen_time} · Page 2 / 4</span>
    </footer>
  </section>

  <!-- ===================== PAGE 3: PASSING NETWORK & COMPLETE LOG ===================== -->
  <section class="page">
    <div class="running-head">
      <span><strong>Pitchsight</strong> · Passing Network &amp; Ball Telemetry</span>
      <span class="mono">{_esc(self.match_title)}</span>
    </div>

    <div class="sec-head" style="margin-top:0;">
      <div class="sec-left"><span class="sec-num">05</span><span class="sec-title">Passing Network &amp; Key Sequence Freeze-Frame</span></div>
      <span class="sec-sub">{len(all_passes)} physics-verified passes · Green = completed · Dashed red ✕ = intercepted</span>
    </div>

    <div class="grid-2" style="margin-bottom:8px;">
      <div class="panel-box">
        <div class="panel-head"><span>All Passes — Match Overview Map</span><span class="mono">{self.poss['total_passes']}/{self.poss['total_passes_attempted']} ({self.poss['total_pass_accuracy']}%)</span></div>
        <img class="pitch-img" src="{b64_all_passes}" alt="All Passes Overview Map"/>
      </div>
      {featured_pass_block}
    </div>

    <div class="sec-head">
      <div class="sec-left"><span class="sec-num">06</span><span class="sec-title">Complete Pass Telemetry Log</span></div>
      <span class="sec-sub">Kick-to-reception calibrated length &amp; velocity · Featured pass highlighted</span>
    </div>

    <div class="tbl-wrap">
      <table class="rep-tbl">
        <thead>
          <tr>
            <th>Pass</th>
            <th>Window</th>
            <th>Team</th>
            <th>From</th>
            <th>To</th>
            <th>Outcome</th>
            <th>Type</th>
            <th class="num">Length</th>
            <th class="num">Avg km/h</th>
            <th class="num">Peak</th>
            <th class="num">Time</th>
            <th>Target Zone</th>
          </tr>
        </thead>
        <tbody>
          {''.join(pass_rows_html) if pass_rows_html else '<tr><td colspan="12" style="text-align:center;padding:16px;color:var(--txt-muted);">No passes recorded in this clip.</td></tr>'}
        </tbody>
      </table>
    </div>
    {extra_pass_note}
    {bcast_block_p3}

    <footer class="page-footer">
      <span>Pitchsight Match Intelligence · {_esc(self.match_title)}</span>
      <span class="mono">Generated {gen_time} · Page 3 / 4</span>
    </footer>
  </section>

  <!-- ===================== PAGE 4: PHYSICAL PERFORMANCE & LEADERBOARD ===================== -->
  <section class="page">
    <div class="running-head">
      <span><strong>Pitchsight</strong> · Physical Performance &amp; Speed Telemetry</span>
      <span class="mono">{_esc(self.match_title)}</span>
    </div>

    <div class="sec-head" style="margin-top:0;">
      <div class="sec-left"><span class="sec-num">07</span><span class="sec-title">Player Speed Spotlight &amp; FIFA 5-Zone Profile</span></div>
      <span class="sec-sub">HSR &gt; 18 km/h · Sprint ≥ 21 km/h (sustained ≥ 0.4s)</span>
    </div>

    <div class="grid-spot">
      <div class="panel-box">
        <div class="panel-head"><span>Instantaneous Speed Timeline</span><span class="mono">Player {_esc(spot_tag)}</span></div>
        {f'<img class="chart-img" src="{b64_speed}" alt="Spotlight Player Speed Profile"/>' if b64_speed else '<div class="empty-msg">No speed timeline available.</div>'}
      </div>
      {spotlight_zone_html}
    </div>

    <div class="phys-cmp">
      <div class="phys-cmp-card">
        <div class="phys-cmp-lbl"><span class="dot dot-home"></span>Team 0 (Home) Physical Output</div>
        <div class="phys-cmp-vals">
          <div><span>Distance</span><strong>{self.phys0['total_distance_m']} m</strong></div>
          <div><span>HSR &gt;18</span><strong>{self.phys0['hsr_distance_m']} m</strong></div>
          <div><span>Sprints</span><strong>{self.phys0['total_sprints']}</strong></div>
        </div>
      </div>
      <div class="phys-cmp-card">
        <div class="phys-cmp-lbl"><span class="dot dot-away"></span>Team 1 (Away) Physical Output</div>
        <div class="phys-cmp-vals">
          <div><span>Distance</span><strong>{self.phys1['total_distance_m']} m</strong></div>
          <div><span>HSR &gt;18</span><strong>{self.phys1['hsr_distance_m']} m</strong></div>
          <div><span>Sprints</span><strong>{self.phys1['total_sprints']}</strong></div>
        </div>
      </div>
    </div>

    <div class="sec-head">
      <div class="sec-left"><span class="sec-num">08</span><span class="sec-title">Match Physical Leaderboard (Top {len(lb_sorted)} by Top Speed)</span></div>
      <span class="sec-sub">Spotlight player ({_esc(spot_tag)}) highlighted · {len(self.profiles)} total players tracked</span>
    </div>

    <div class="tbl-wrap">
      <table class="rep-tbl">
        <thead>
          <tr>
            <th>#</th>
            <th>Player</th>
            <th>Team</th>
            <th class="num">Distance</th>
            <th class="num">Avg km/h</th>
            <th class="num">Top km/h</th>
            <th class="num">HSR &gt;18</th>
            <th class="num">Sprint &gt;21</th>
            <th class="num">Sprints</th>
            <th class="num">Peak m/s²</th>
          </tr>
        </thead>
        <tbody>
          {''.join(lb_rows_html)}
        </tbody>
      </table>
    </div>

    <div class="method-note">
      {method_note_html}
    </div>

    <footer class="page-footer">
      <span>Pitchsight Match Intelligence · {_esc(self.match_title)}</span>
      <span class="mono">Generated {gen_time} · Page 4 / 4</span>
    </footer>
  </section>

</div>

<script>
  function toggleTheme() {{
    const el = document.documentElement;
    el.setAttribute("data-theme", el.getAttribute("data-theme") === "light" ? "dark" : "light");
  }}
</script>
</body>
</html>
"""

    # ------------------------------------------------------------------
    # ONE-CLICK VECTOR PDF EXPORT (CHROMIUM PRIMARY + MATPLOTLIB FALLBACK)
    # ------------------------------------------------------------------
    def _html_to_pdf_chromium(self, html_content: str) -> Optional[bytes]:
        browser = _find_chromium_binary()
        if not browser:
            return None

        tmp_dir = tempfile.mkdtemp(prefix="fb_report_")
        try:
            html_path = os.path.join(tmp_dir, "report.html")
            pdf_path = os.path.join(tmp_dir, "report.pdf")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            file_url = Path(html_path).resolve().as_uri()
            cmd = [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                "--run-all-compositor-stages-before-draw",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                file_url,
            ]
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=35,
            )
            if res.returncode == 0 and os.path.isfile(pdf_path) and os.path.getsize(pdf_path) > 1024:
                with open(pdf_path, "rb") as f:
                    return f.read()
        except Exception:
            return None
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return None

    def _build_pdf_matplotlib(
        self,
        theme: str = "dark",
        spotlight_pid: Optional[int] = None,
        featured_pass_num: Optional[int] = None,
    ) -> bytes:
        """Pure-Python Matplotlib PdfPages fallback (works on servers without Chrome/Edge)."""
        assets = self._prepare_assets(
            theme=theme,
            spotlight_pid=spotlight_pid,
            featured_pass_num=featured_pass_num,
        )
        insights = self.generate_executive_insights()
        is_light = theme == "light"
        bg = "#FFFFFF" if is_light else "#0B1220"
        fg = "#0F172A" if is_light else "#F3F5F8"
        sub = "#475569" if is_light else "#94A3B8"
        accent = "#1B3A6B" if is_light else "#FFD21F"

        buf = io.BytesIO()
        with PdfPages(buf) as pdf:
            # Page 1: Executive Overview + Formations
            fig = plt.figure(figsize=(8.27, 11.69), facecolor=bg)
            fig.text(0.05, 0.955, "PITCHSIGHT MATCH SCOUTING DOSSIER", color=accent, fontsize=9, fontweight="bold")
            fig.text(0.05, 0.930, self.match_title, color=fg, fontsize=15, fontweight="bold")
            fig.text(
                0.05, 0.908,
                f"Possession: Home {self.poss['team0_possession_pct']:.1f}% vs Away {self.poss['team1_possession_pct']:.1f}%   |   "
                f"Passes: {self.poss['total_passes']}/{self.poss['total_passes_attempted']} ({self.poss['total_pass_accuracy']}%)   |   "
                f"Avg {self.poss['avg_pass_length_m']}m · {self.poss['avg_pass_speed_kmh']} km/h",
                color=sub, fontsize=8.5,
            )
            y_pos = 0.855
            for ins in insights:
                fig.text(0.05, y_pos, f"[{ins['tag']}]  {ins['title']}", color=fg, fontsize=9, fontweight="bold")
                fig.text(0.05, y_pos - 0.018, ins["body"][:130], color=sub, fontsize=7.6)
                y_pos -= 0.055

            ax1 = fig.add_axes([0.05, 0.24, 0.43, 0.34])
            ax1.imshow(cv2.cvtColor(assets["t0_form"], cv2.COLOR_BGR2RGB))
            ax1.set_title("Team 0 (Home) Formation", color=fg, fontsize=9.5, fontweight="bold")
            ax1.axis("off")

            ax2 = fig.add_axes([0.52, 0.24, 0.43, 0.34])
            ax2.imshow(cv2.cvtColor(assets["t1_form"], cv2.COLOR_BGR2RGB))
            ax2.set_title("Team 1 (Away) Formation", color=fg, fontsize=9.5, fontweight="bold")
            ax2.axis("off")
            pdf.savefig(fig, facecolor=bg)
            plt.close(fig)

            # Page 2: Structural Dynamics, Pressing & Heatmaps
            fig = plt.figure(figsize=(8.27, 11.69), facecolor=bg)
            fig.text(0.05, 0.955, "02 · STRUCTURAL DYNAMICS, PRESSING & OCCUPANCY HEATMAPS", color=accent, fontsize=10, fontweight="bold")
            for pos, img, ttl in [
                ([0.05, 0.56, 0.43, 0.34], assets["shape_chart"], "Structural Compactness & Def. Line"),
                ([0.52, 0.56, 0.43, 0.34], assets["press_chart"], "Ball-Carrier Pressing Intensity"),
                ([0.05, 0.16, 0.43, 0.34], cv2.cvtColor(assets["t0_heat"], cv2.COLOR_BGR2RGB), "Team 0 Occupancy Heatmap"),
                ([0.52, 0.16, 0.43, 0.34], cv2.cvtColor(assets["t1_heat"], cv2.COLOR_BGR2RGB), "Team 1 Occupancy Heatmap"),
            ]:
                ax = fig.add_axes(pos)
                ax.imshow(img)
                ax.set_title(ttl, color=fg, fontsize=9, fontweight="bold")
                ax.axis("off")
            pdf.savefig(fig, facecolor=bg)
            plt.close(fig)

            # Page 3: Passing Overview & Featured Pass
            fig = plt.figure(figsize=(8.27, 11.69), facecolor=bg)
            fig.text(0.05, 0.955, "03 · PASSING NETWORK & TELEMETRY", color=accent, fontsize=10, fontweight="bold")
            ax_ov = fig.add_axes([0.05, 0.54, 0.90, 0.37])
            ax_ov.imshow(cv2.cvtColor(assets["all_passes_map"], cv2.COLOR_BGR2RGB))
            ax_ov.axis("off")
            if assets["featured_pass_img"] is not None:
                ax_fp = fig.add_axes([0.05, 0.12, 0.90, 0.37])
                ax_fp.imshow(cv2.cvtColor(assets["featured_pass_img"], cv2.COLOR_BGR2RGB))
                ax_fp.axis("off")
            pdf.savefig(fig, facecolor=bg)
            plt.close(fig)

            # Page 4: Speed Spotlight & Physical Leaderboard
            fig = plt.figure(figsize=(8.27, 11.69), facecolor=bg)
            fig.text(0.05, 0.955, "04 · PHYSICAL PERFORMANCE & LEADERBOARD", color=accent, fontsize=10, fontweight="bold")
            if assets["speed_chart"] is not None:
                ax_sp = fig.add_axes([0.05, 0.56, 0.90, 0.34])
                ax_sp.imshow(assets["speed_chart"])
                ax_sp.axis("off")
            lb_top = self.profiles[:12]
            y_t = 0.50
            fig.text(0.05, y_t, "RANK   PLAYER    TEAM      DIST(m)   AVG(km/h)   TOP(km/h)   HSR(m)   SPRINTS", color=accent, fontsize=8.2, family="monospace", fontweight="bold")
            y_t -= 0.025
            for idx, p in enumerate(lb_top, 1):
                p_tag = p.get("player_tag") or self.sa.get_player_tag(int(p["player_id"]))
                p_lbl = f"{p_tag} (GK)" if p.get("is_gk") else p_tag
                t_lbl = "T0 Home" if int(p["team_id"]) == 0 else "T1 Away"
                line = (
                    f"{idx:02d}     {p_lbl:<8}  {t_lbl:<8}  {p['distance_m']:6.1f}    "
                    f"{p['avg_speed_kmh']:7.1f}     {p['top_speed_kmh']:7.1f}   {p['hsr_distance_m']:6.1f}      {int(p['sprint_count'])}"
                )
                fig.text(0.05, y_t, line, color=fg, fontsize=8.0, family="monospace")
                y_t -= 0.028
            pdf.savefig(fig, facecolor=bg)
            plt.close(fig)

        buf.seek(0)
        return buf.getvalue()

    def build_pdf(
        self,
        theme: str = "dark",
        spotlight_pid: Optional[int] = None,
        featured_pass_num: Optional[int] = None,
        html_content: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        """
        Generates a multi-page A4 PDF scouting report.
        Uses Chromium/Edge headless vector HTML-to-PDF when available, falling back
        seamlessly to pure-Python Matplotlib PdfPages otherwise.
        Returns (pdf_bytes, engine_name).
        """
        if html_content is None:
            html_content = self.build_html(
                theme=theme,
                spotlight_pid=spotlight_pid,
                featured_pass_num=featured_pass_num,
            )

        pdf_bytes = self._html_to_pdf_chromium(html_content)
        if pdf_bytes:
            return pdf_bytes, "chromium"

        return (
            self._build_pdf_matplotlib(
                theme=theme,
                spotlight_pid=spotlight_pid,
                featured_pass_num=featured_pass_num,
            ),
            "matplotlib",
        )
