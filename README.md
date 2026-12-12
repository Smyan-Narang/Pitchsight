# Pitchsight

Tactical analysis from a single broadcast football clip.

Give it a match video and it tracks every player and the ball, splits the two teams, places everyone on a 105 x 68 m pitch, and turns that into passes, physical numbers, team shape and pressing. Results open in a dashboard and export as a printable report.

<p align="center">
  <img src="docs/assets/shot-team-shape.png" width="32%" alt="Team shape tab">
  <img src="docs/assets/shot-pass-lab.png" width="32%" alt="Pass lab tab">
  <img src="docs/assets/shot-advanced.png" width="32%" alt="Advanced metrics tab">
</p>

## Features

- **Tracking.** Players, goalkeepers, referees and the ball are detected with YOLO11 and followed through camera pans and zooms. Referees and staff are filtered out.
- **Teams.** Kit colours are clustered into two sides, and goalkeepers are handled separately.
- **Pitch mapping.** Pitch markings are found in each frame and used to project players onto a 105 x 68 m pitch, so distances and speeds are in metres.
- **Passes.** Every pass is detected as completed or intercepted, with length, speed, duration, zones and a freeze-frame of the pitch at the kick.
- **Physical.** Distance, top speed, FIFA speed zones, high-speed running, sprints and a leaderboard for each player.
- **Team shape.** Average positions, occupancy heatmaps, defensive, midfield and attacking line heights, block length and width, and how close the nearest defender gets to the ball.
- **Advanced metrics.** Space control, passes that bypass opponents, pressing spells and how fast defenders close, what a team does after losing the ball, how in sync the defensive lines move, and an expected-threat value for every pass.
- **Report.** An automatic written brief plus a 4-page A4 report as HTML and PDF, in a dark Night theme and a light Print theme.

## The dashboard

| Tab | What it shows |
|---|---|
| Team shape | Average positions, heatmap, block depth and width, channel and depth split, line heights and pressing over time |
| Pass lab | Every pass with its stats, the pitch at the moment of the kick, the broadcast frame, CSV export |
| Player lens | Speed zones, sprints, distance, top speed and a sortable leaderboard |
| Match brief | Automatic takeaways, and HTML and PDF report downloads |
| Build-up and press | The team on the ball next to the team out of possession, with their lines, block length and nearest presser |
| Advanced metrics | Space control, line-breaking passes, pressing events, counter-press, line speed and sync, phases of play, and expected threat (xT) per pass |

## How it works

The project runs in two stages, and the dashboard never touches the video or the model.

1. **Analysis** (`main.py`). Pass 1 detects and tracks players and the ball, stitches broken tracks together, classifies teams, and estimates a pitch homography for each frame. Pass 2 renders the annotated replay and writes everything to `output/` as `spatial_data.json`, heatmaps and per-pass images.
2. **Dashboard** (`app.py`). A Streamlit app reads `output/` and computes passes, physical stats and team shape from it.

```
Pitchsight/
├── main.py                  analysis pipeline (video in, output/ out)
├── app.py                   Streamlit dashboard
├── requirements.txt         full install
├── requirements-demo.txt    light install for hosting the dashboard only
├── ui/theme.css             dashboard styling
├── configs/                 tracker settings
├── scripts/                 sample clip helper, xT training
├── evaluation/              hand-labelling tools and scoring
└── src/
    ├── detection/           YOLO player and ball detection
    ├── tracking/            player and ball tracking
    ├── team_assignment/     kit-colour team split
    ├── homography/          camera view to pitch mapping
    ├── analysis/            passes, physical stats, heatmaps, report
    ├── tactics/             line heights, block shape, pressing, shape board
    │                        (analysis/advanced.py holds the advanced metrics)
    └── utils/               drawing, video and colour helpers
```

## Setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/Smyan-Narang/Pitchsight.git
cd Pitchsight

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip3 install -r requirements.txt
```

Put a wide-angle or broadcast clip at `data/sample_videos/sample.mp4`. The detector weights (`yolo11m.pt`) download automatically on the first run.

## Run

```bash
# 1. analyse the clip
python3 main.py --video data/sample_videos/sample.mp4 --output output

# 2. open the dashboard
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

Options for `main.py`:

| Flag | Meaning |
|---|---|
| `--video` | input clip |
| `--output` | where results are written (default `output`) |
| `--frames N` | analyse only the first N frames, for a quick test |
| `--model` | detector weights (default `weights/yolo11m.pt`) |
| `--imgsz` | detection resolution (default 1280) |
| `--ocr` | also read jersey numbers (off by default, downloads an extra model) |

A 30 second clip takes roughly 20 minutes on a CPU, and much less on a GPU. Once `output/` exists you can reopen the dashboard at any time without re-running the analysis.

## Evaluation

The pass detector and the team assignment are scored against labels made by hand on the clip. Nothing is tuned on the labels.

1. Mark the passes while the clip plays (about 5 minutes): `python3 -m evaluation.label_passes --video data/sample_videos/sample.mp4`
2. Click the players on five frames (about 10 minutes): `python3 -m evaluation.label_players --video data/sample_videos/sample.mp4`
3. Score the output: `python3 -m evaluation.run_eval`

Use the same kit for team 1 and team 2 in both tools. The labels go to `evaluation/labels/` and the scores to `evaluation/results.json`, which the dashboard shows in its Evaluation tab. A detected pass counts as correct when it falls within 0.5 s (or 1 s) of a labelled one; precision, recall, F1, team accuracy and completed-or-not accuracy are reported, along with player detection recall and the team confusion matrix.

## Results

Scored against my own hand labels on one 30 second clip (25 fps, 1920x1080). Ten passes and five frames of players were labelled by one person, so one pass moves a pass metric by 10 points. Read these as a sanity check, not a benchmark.

| | Result |
|---|---|
| Player detection (recall / precision) | 96% / 98% |
| Team assignment | 98%, with referees and staff never given a team (0 of 14) |
| Pass precision, within 1 s | 62% before the contested-pass fix, 88% after |
| Pass recall, within 1 s | 80% before, 70% after |
| Pass F1, within 1 s | 0.70 before, 0.78 after |
| Completed vs incomplete | 50% before, 57% after |

The fix is in `src/analysis/events.py`. Ball ownership flips in scrums used to produce runs of fake short passes, so runs of two or more passes that are each at most 0.5 s and 5 m long are now kept apart as contested balls. The thresholds come from how the pipeline behaves, not from the labels. It trades some recall for precision.

## Hosting the dashboard

The analysis is too heavy to run live, so host the dashboard with results you computed earlier.

1. Run the analysis locally so `output/` is filled.
2. Push the project to GitHub with `output/` included. Leave out `venv/`, `weights/` and your source video.
3. On [Streamlit Community Cloud](https://streamlit.io/cloud), create an app from the repo and set `app.py` as the main file. Use `requirements-demo.txt` as its requirements file, which has no PyTorch.

When `ultralytics` isn't installed, or `FT_DEMO=1` is set, the app hides the run button and shows the saved results.

## Data

The expected-threat grid in `src/analysis/xt_grid.json` was trained with `scripts/train_xt.py` on 64 matches of the 2018 FIFA World Cup from [StatsBomb open data](https://github.com/statsbomb/open-data). StatsBomb is credited as the source of that data.

![StatsBomb](docs/assets/statsbomb-logo.png)

## Limits

- Only players the camera can see are counted, and a tracking ID switch splits one player into two tracks.
- The ball is placed on the ground plane, so lofted passes have approximate length and speed.
- Goalkeepers are found from kit and position. In a clip where no goalkeeper is visible, a false one can appear.
- Clips with tight close-ups and no pitch markings fall back to a rougher scale estimate.
- xT is learned from professional event data and applied to broadcast-tracked passes, so values are indicative and best read across many passes.
- Tested on 30 second broadcast and tactical clips. Wider testing across stadiums is still to do.
