"""Train an expected-threat (xT) grid from StatsBomb open event data.

Method: Karun Singh's xT. The pitch is a 16 x 12 grid. For every cell we measure how often
a possession there ends in a shot, how often a shot scores, and where successful passes and
carries move the ball. xT is then solved by iteration:

    xT(cell) = p_shot * p_goal + p_move * sum(T[cell -> cell2] * xT(cell2))

Data: StatsBomb open data (https://github.com/statsbomb/open-data). Credit StatsBomb when you
publish anything built from it. Default competition is the 2018 FIFA World Cup (id 43, season 3).

    python3 scripts/train_xt.py --out src/analysis/xt_grid.json
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
NX, NY = 16, 12
SB_L, SB_W = 120.0, 80.0


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def cell(x, y):
    cx = int(np.clip(x / SB_L * NX, 0, NX - 1))
    cy = int(np.clip(y / SB_W * NY, 0, NY - 1))
    return cy * NX + cx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", type=int, default=43)
    ap.add_argument("--season", type=int, default=3)
    ap.add_argument("--out", default="src/analysis/xt_grid.json")
    args = ap.parse_args()

    matches = fetch(f"{RAW}/matches/{args.competition}/{args.season}.json")
    ids = [m["match_id"] for m in matches]
    print(f"{len(ids)} matches")
    with ThreadPoolExecutor(8) as ex:
        events = list(ex.map(lambda i: fetch(f"{RAW}/events/{i}.json"), ids))

    n = NX * NY
    moves = np.zeros(n)
    shots = np.zeros(n)
    goals = np.zeros(n)
    trans = np.zeros((n, n))
    for ev in events:
        for e in ev:
            t = e.get("type", {}).get("name")
            loc = e.get("location")
            if not loc:
                continue
            c = cell(loc[0], loc[1])
            if t == "Shot":
                shots[c] += 1
                if e["shot"]["outcome"]["name"] == "Goal":
                    goals[c] += 1
            elif t in ("Pass", "Carry"):
                end = e["pass"].get("end_location") if t == "Pass" else e["carry"].get("end_location")
                if not end:
                    continue
                moves[c] += 1
                failed = t == "Pass" and "outcome" in e["pass"]       # outcome present = incomplete, out, etc.
                if not failed:
                    trans[c, cell(end[0], end[1])] += 1

    total = moves + shots
    p_shot = np.divide(shots, total, out=np.zeros(n), where=total > 0)
    p_move = np.divide(moves, total, out=np.zeros(n), where=total > 0)
    p_goal = np.divide(goals, shots, out=np.zeros(n), where=shots > 0)
    T = np.divide(trans, moves[:, None], out=np.zeros((n, n)), where=moves[:, None] > 0)

    xt = np.zeros(n)
    for it in range(100):
        new = p_shot * p_goal + p_move * (T @ xt)
        if np.abs(new - xt).max() < 1e-9:
            break
        xt = new
    grid = xt.reshape(NY, NX)
    out = {"nx": NX, "ny": NY, "matches": len(ids), "source": "StatsBomb open data, 2018 FIFA World Cup",
           "grid": np.round(grid, 5).tolist()}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"iterations {it + 1}, min {grid.min():.4f}, max {grid.max():.4f}, saved {args.out}")


if __name__ == "__main__":
    main()
