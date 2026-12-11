"""Reading and writing the hand-label CSV files."""
import csv
import os
from typing import Dict, List

PASS_FIELDS = ["time_s", "frame", "team", "completed"]
PLAYER_FIELDS = ["frame", "x", "y", "label"]


def read_passes(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [{"time_s": float(r["time_s"]), "frame": int(r["frame"]), "team": int(r["team"]),
                 "completed": r["completed"].strip().lower() in ("1", "true", "yes")} for r in csv.DictReader(f)]


def write_passes(path: str, rows: List[Dict]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PASS_FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["frame"]):
            w.writerow({"time_s": round(r["time_s"], 3), "frame": r["frame"], "team": r["team"], "completed": int(bool(r["completed"]))})


def read_players(path: str) -> Dict[int, List[Dict]]:
    out: Dict[int, List[Dict]] = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["frame"]), []).append({"x": float(r["x"]), "y": float(r["y"]), "label": r["label"].strip()})
    return out


def write_players(path: str, data: Dict[int, List[Dict]]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PLAYER_FIELDS)
        w.writeheader()
        for frame in sorted(data):
            for p in data[frame]:
                w.writerow({"frame": frame, "x": round(p["x"], 1), "y": round(p["y"], 1), "label": p["label"]})
