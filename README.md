# futsal3Dtwin

3D reconstruction of futsal matches from a single fisheye camera, played back as a digital twin in Unreal Engine 5.5.

Code only. Match video, tracking/event data, body-model files (SMPL/SMPL-X), character assets and Unreal content (`.uasset`/`.umap`) are not in this repository and must be obtained separately under their own licences.

## Layout

| Folder | What it does |
|---|---|
| `Runner/` | Desktop window (PyQt5) and `pipeline.py` that run every stage for one match/quarter and show progress. Start with `Runner/start.sh`; see `Runner/README.md`. |
| `Reconstruction/scripts/` | Court calibration, player/ball positions, events, tracks, Unreal export, ball 3D, head-yaw (view direction). |
| `M4/` | Body motion: HMR2.0 per-player crops, GVHMR (`M4/gvhmr/`), lifting to world, smoothing, fusion with tracking, bone export, motion refinement. |
| `UnrealProject/FutsalTwin/` | Unreal C++ module (camera director, replay) and Python editor scripts that build animations and level sequences. |
| `Reconstruction/review/` | Small local web page to review results. |

## Setup

- Python 3.10+ with numpy, pandas, scipy, opencv, torch, smplx, PyQt5 (runner).
- A separate env with 4D-Humans (HMR2.0); GVHMR on a GPU server reachable by SSH.
- Unreal Engine 5.5 (`UnrealEditor-Cmd` on PATH or set in the runner config).
- Copy `Runner/runner_config.example.json` to `Runner/runner_config.json` and set the paths.
- Set `FUTSAL_PROJECT` to the project folder that holds the data (defaults to the current directory), and `GPU_HOST` to the SSH host of the GPU server.
- Check everything with `python3 Runner/pipeline.py --check-setup`.
