"""Score the pipeline output against your hand labels.

    python3 -m evaluation.run_eval

Reads output/spatial_data.json plus evaluation/labels/passes.csv and players.csv (whichever exist)
and writes evaluation/results.json, which the dashboard shows in its Evaluation tab.
"""
import argparse
import json
import os
from typing import Dict

import numpy as np

from .labels_io import read_passes, read_players
from .metrics import pass_metrics, player_metrics

TOLERANCES = (0.5, 1.0)


def frames_from_tracks(sa, wanted, tol: int = 2) -> Dict[int, Dict]:
    """One detection per track on each labelled frame (the stored sample nearest to it, within tol frames)."""
    out = {int(f): {"xy": [], "team": [], "gk": []} for f in wanted}
    for pid, frs in sa.player_frames.items():
        pos = sa.player_tracks.get(pid, [])
        team = sa.player_teams.get(pid, -1)
        fr = np.asarray(frs, dtype=int)
        if len(fr) == 0:
            continue
        for w in out:
            i = int(np.argmin(np.abs(fr - w)))
            if abs(int(fr[i]) - w) <= tol and i < len(pos) and pos[i] is not None:
                out[w]["xy"].append(pos[i])
                out[w]["team"].append(int(team))
                out[w]["gk"].append(pid in sa.goalkeeper_ids)
    for v in out.values():
        v["xy"] = np.array(v["xy"], dtype=float).reshape(-1, 2)
    return out


def evaluate(output_dir="output", labels_dir="evaluation/labels", fps: float = 25.0) -> Dict:
    from src.analysis.events import MatchEventEngine
    from src.analysis.heatmap import SpatialAnalytics

    sa = SpatialAnalytics.load_from_json(os.path.join(output_dir, "spatial_data.json"))
    engine = MatchEventEngine(sa, fps=fps)
    pred = [{"time_s": float(p["time_sec"]), "team": int(p["team_id"]), "completed": bool(p["is_completed"]),
             "frame": int(p["frame"])} for p in engine.all_passes]
    res: Dict = {"predicted_passes": pred}

    gt = read_passes(os.path.join(labels_dir, "passes.csv"))
    if gt:
        res["labelled_passes"] = gt
        res["passes"] = [pass_metrics(pred, gt, tol) for tol in TOLERANCES]

    lab = read_players(os.path.join(labels_dir, "players.csv"))
    if lab:
        res["players"] = player_metrics(frames_from_tracks(sa, lab.keys()), lab)
    res["clip"] = {"frames": int(sa.total_processed_frames or 0), "fps": fps}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score the pipeline against hand labels")
    ap.add_argument("--output", default="output")
    ap.add_argument("--labels", default="evaluation/labels")
    ap.add_argument("--out", default="evaluation/results.json")
    ap.add_argument("--fps", type=float, default=25.0)
    a = ap.parse_args(argv)
    res = evaluate(a.output, a.labels, a.fps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    f1 = lambda v: "n/a" if v is None else f"{v:.2f}"
    for m in res.get("passes", []):
        print(f"Passes (+/-{m['tolerance_s']} s): precision {f1(m['precision'])}  recall {f1(m['recall'])}  F1 {f1(m['f1'])}  "
              f"team {f1(m['team_accuracy'])}  outcome {f1(m['outcome_accuracy'])}  ({m['tp']} of {m['labelled']} labelled found, {m['fp']} extra)")
    if "players" in res:
        p = res["players"]
        print(f"Players: detection recall {f1(p['detection_recall'])}  precision {f1(p['detection_precision'])}  team accuracy {f1(p['team_accuracy'])}  "
              f"staff given a team {p['staff_given_a_team']}/{p['staff_labelled']}")
    if "passes" not in res and "players" not in res:
        print("No labels found. Run the labelling tools first.")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
