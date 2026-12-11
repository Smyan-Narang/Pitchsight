"""Click every player on a few sample frames.

    python3 -m evaluation.label_players --video data/sample_videos/sample.mp4

Pick a mode, then left-click each person on the pitch at their feet:
    1  team 1 player (goalkeepers too)     2  team 2 player     o  referee, coach or other staff
Team 1 and team 2 must mean the same kits as in the pass tool, for example 1 = white, 2 = lime.
Label everybody you can see, including players the pipeline may have missed.

Other keys:  u undo last click   n next frame   p previous frame   q save and quit
Labels are saved to evaluation/labels/players.csv after every click.
"""
import argparse
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .labels_io import read_players, write_players

COLORS = {"1": (31, 210, 255), "2": (255, 200, 60), "o": (170, 170, 170)}


class PlayerSession:
    def __init__(self, frames: List[int], out_path: str, scale: float):
        self.frames, self.out, self.scale = frames, out_path, scale
        self.idx, self.mode = 0, "1"
        self.data: Dict[int, List[Dict]] = read_players(out_path)

    @property
    def frame(self) -> int:
        return self.frames[self.idx]

    def click(self, x_view: float, y_view: float):
        self.data.setdefault(self.frame, []).append({"x": x_view / self.scale, "y": y_view / self.scale, "label": self.mode})
        write_players(self.out, self.data)

    def handle(self, key: int) -> bool:
        if key in (ord("q"), 27):
            write_players(self.out, self.data)
            return False
        if key in (ord("1"), ord("2")):
            self.mode = chr(key)
        elif key == ord("o"):
            self.mode = "o"
        elif key == ord("n"):
            self.idx = min(len(self.frames) - 1, self.idx + 1)
        elif key == ord("p"):
            self.idx = max(0, self.idx - 1)
        elif key == ord("u") and self.data.get(self.frame):
            self.data[self.frame].pop()
            write_players(self.out, self.data)
        return True


def draw(img: np.ndarray, s: PlayerSession) -> np.ndarray:
    for p in s.data.get(s.frame, []):
        c = COLORS.get(p["label"], (255, 255, 255))
        pt = (int(p["x"] * s.scale), int(p["y"] * s.scale))
        cv2.circle(img, pt, 7, c, -1)
        cv2.circle(img, pt, 9, (0, 0, 0), 1)
        cv2.putText(img, p["label"], (pt[0] + 10, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
    n1 = sum(1 for p in s.data.get(s.frame, []) if p["label"] == "1")
    n2 = sum(1 for p in s.data.get(s.frame, []) if p["label"] == "2")
    no = sum(1 for p in s.data.get(s.frame, []) if p["label"] == "o")
    lines = [f"frame {s.frame}  ({s.idx + 1} of {len(s.frames)})   mode: {s.mode}   team 1: {n1}   team 2: {n2}   other: {no}",
             "1 team 1   2 team 2   o staff/referee   click at feet   u undo   n next   p previous   q save+quit"]
    cv2.rectangle(img, (0, 0), (img.shape[1], 12 + 26 * len(lines)), (20, 14, 8), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (12, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def run(video: str, out: str, frames: Optional[List[int]] = None, n: int = 5, width: int = 1500,
        key_source: Optional[Callable[[int], int]] = None, show: bool = True, mouse_feed: Optional[Callable] = None):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = frames or [int(v) for v in np.linspace(0.1 * total, 0.9 * total, n)]
    images = {}
    scale = 1.0
    for f in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read frame {f}")
        scale = width / img.shape[1]
        images[f] = cv2.resize(img, (width, int(img.shape[0] * scale)))
    cap.release()
    s = PlayerSession(picks, out, scale)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            s.click(x, y)

    if show:
        cv2.namedWindow("Label players", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Label players", on_mouse)
    print(__doc__)
    while True:
        if mouse_feed:
            mouse_feed(s)
        view = draw(images[s.frame].copy(), s)
        if show:
            cv2.imshow("Label players", view)
        key = key_source(30) if key_source else cv2.waitKey(30)
        key = key & 0xFF if key != -1 else -1
        if key != -1 and not s.handle(key):
            break
    if show:
        cv2.destroyAllWindows()
    write_players(out, s.data)
    total_labels = sum(len(v) for v in s.data.values())
    print(f"Saved {total_labels} labels on {len(s.data)} frames to {out}")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Click players on sample frames")
    ap.add_argument("--video", default="data/sample_videos/sample.mp4")
    ap.add_argument("--out", default="evaluation/labels/players.csv")
    ap.add_argument("--frames", default="", help="comma separated frame numbers (default: evenly spaced)")
    ap.add_argument("--n", type=int, default=5, help="number of frames when --frames is not given")
    ap.add_argument("--width", type=int, default=1500, help="display width in pixels")
    a = ap.parse_args(argv)
    fr = [int(v) for v in a.frames.split(",") if v.strip()] or None
    run(a.video, a.out, fr, a.n, a.width)


if __name__ == "__main__":
    main()
