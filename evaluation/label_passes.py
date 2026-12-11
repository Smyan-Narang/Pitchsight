"""Mark passes while watching the clip.

    python3 -m evaluation.label_passes --video data/sample_videos/sample.mp4

Press a key at the moment the ball leaves the passer's foot:
    1  team 1 pass, reached a teammate      2  team 1 pass, did not reach a teammate
    3  team 2 pass, reached a teammate      4  team 2 pass, did not reach a teammate
Team 1 and team 2 are your own names for the two kits. Use the same kit for the same number in the
player tool (label_players), for example 1 = white kit, 2 = lime kit.

Other keys:  space play / pause   , and .  step one frame   j and l  step ten frames
             - and =  slower / faster   u  undo last label   q  save and quit
Labels are saved to evaluation/labels/passes.csv after every key press.
"""
import argparse
import os
from typing import Callable, Dict, List, Optional

import cv2

from .labels_io import read_passes, write_passes

LABEL_KEYS = {ord("1"): (1, True), ord("2"): (1, False), ord("3"): (2, True), ord("4"): (2, False)}
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0]


class PassSession:
    """All the state of one labelling session, kept apart from the window so it can be tested."""

    def __init__(self, n_frames: int, fps: float, out_path: str):
        self.n, self.fps, self.out = n_frames, fps, out_path
        self.pos, self.playing, self.speed_i = 0, False, 3
        self.rows: List[Dict] = read_passes(out_path)
        self.message = ""

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_i]

    def handle(self, key: int) -> bool:
        """Apply a key press. Returns False when the session should end."""
        if key in (ord("q"), 27):
            write_passes(self.out, self.rows)
            return False
        if key == ord(" "):
            self.playing = not self.playing
        elif key == ord(","):
            self.pos, self.playing = max(0, self.pos - 1), False
        elif key == ord("."):
            self.pos, self.playing = min(self.n - 1, self.pos + 1), False
        elif key == ord("j"):
            self.pos, self.playing = max(0, self.pos - 10), False
        elif key == ord("l"):
            self.pos, self.playing = min(self.n - 1, self.pos + 10), False
        elif key == ord("-"):
            self.speed_i = max(0, self.speed_i - 1)
        elif key == ord("="):
            self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
        elif key in LABEL_KEYS:
            team, done = LABEL_KEYS[key]
            self.rows.append({"time_s": self.pos / self.fps, "frame": self.pos, "team": team, "completed": done})
            self.message = f"saved: team {team} {'completed' if done else 'incomplete'} at {self.pos / self.fps:.2f} s"
            write_passes(self.out, self.rows)
        elif key == ord("u") and self.rows:
            gone = self.rows.pop()
            self.message = f"removed the label at {gone['time_s']:.2f} s"
            write_passes(self.out, self.rows)
        return True

    def tick(self):
        """Advance one frame while playing."""
        if self.playing:
            if self.pos + 1 >= self.n:
                self.playing = False
            else:
                self.pos += 1


def overlay(img, s: PassSession):
    h, w = img.shape[:2]
    lines = [f"t = {s.pos / s.fps:6.2f} s   frame {s.pos + 1}/{s.n}   speed {s.speed}x   {'PLAYING' if s.playing else 'PAUSED'}",
             "1/2 team 1 completed/incomplete   3/4 team 2 completed/incomplete   u undo   q save+quit",
             f"labels: {len(s.rows)}   {s.message}"]
    cv2.rectangle(img, (0, 0), (w, 12 + 26 * len(lines)), (20, 14, 8), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (12, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    near = [r for r in s.rows if abs(r["frame"] - s.pos) <= 12]
    if near:
        cv2.putText(img, "LABEL HERE", (w // 2 - 80, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (31, 210, 255), 2, cv2.LINE_AA)
    return img


def run(video: str, out: str, width: int = 1280, key_source: Optional[Callable[[int], int]] = None, show: bool = True):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    s = PassSession(n, fps, out)
    cur = {"i": -1, "img": None}

    def frame_at(i):
        if cur["i"] != i:
            if i != cur["i"] + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok:
                return cur["img"]
            sc = width / f.shape[1]
            cur["img"] = cv2.resize(f, (width, int(f.shape[0] * sc))) if sc != 1 else f
            cur["i"] = i
        return cur["img"]

    if show:
        cv2.namedWindow("Label passes", cv2.WINDOW_NORMAL)
    print(__doc__)
    while True:
        img = frame_at(s.pos)
        if img is None:
            break
        view = overlay(img.copy(), s)
        if show:
            cv2.imshow("Label passes", view)
        delay = int(1000 / fps / s.speed) if s.playing else 30
        key = key_source(delay) if key_source else cv2.waitKey(delay)
        key = key & 0xFF if key != -1 else -1
        if key != -1 and not s.handle(key):
            break
        s.tick()
    cap.release()
    if show:
        cv2.destroyAllWindows()
    write_passes(out, s.rows)
    print(f"Saved {len(s.rows)} labels to {out}")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mark passes while watching a clip")
    ap.add_argument("--video", default="data/sample_videos/sample.mp4")
    ap.add_argument("--out", default="evaluation/labels/passes.csv")
    ap.add_argument("--width", type=int, default=1280, help="display width in pixels")
    a = ap.parse_args(argv)
    run(a.video, a.out, a.width)


if __name__ == "__main__":
    main()
