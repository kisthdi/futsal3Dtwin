# Futsal 3D Reconstruction runner

A small desktop window that runs the whole reconstruction of one match quarter, stage by stage, with a progress bar
for each stage and the live log underneath.

```
bash Runner/start.sh
```

## What it needs

Run **Check setup…** first: it lists every item below with ✓ or ✗.

| Group | Item |
|---|---|
| Python | Anaconda base Python (numpy, scipy, pandas, pyarrow, OpenCV, Pillow, smplx, PyTorch, pycocotools, PyQt5) |
| Python | `hmr2` conda environment: 4D-Humans (HMR2.0) with CUDA and its checkpoint in `~/.cache/4DHumans` |
| Models | SMPL body model `~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl` (non-commercial licence, not in git) |
| Models | Ch38 rest skeleton (`Reconstruction/export/664481WE_Q01/rest_ch38.json`), court sizes (`Reconstruction/configs/courts.json`) |
| Tools | NVIDIA GPU (tested on an RTX A4500, 20 GB), FFmpeg; Unreal Engine 5.5 only for the last stage |
| Tools | SSH access to the GPU server only when GVHMR runs there |
| Inputs per match | Match video, player positions zip, possession / status labels zip, SAM 3 player masks, ball tracker + event arrays (C03), camera calibration |

## Using it

1. **Match and quarter.** Pick them at the top. *New match…* adds a match that is not in the data yet.
2. **Inputs.** Every input the match needs is listed with ✓ or ✗.
   - **Add file… / Change…** uses another video, positions zip, labels zip or SAM 3 masks zip. The video is copied into `Video/`, the masks are extracted, and the zips are used where they are (recorded in `Runner/matches.json`).
   - The ball tracker / event arrays and the camera calibration come from the data partner and cannot be added here.
3. **Stages.**
   - **Tick all to-do** selects every stage that has not run yet. **Run ticked stages** runs them in order.
   - Finished stages are skipped unless **Re-run finished stages** is ticked.
   - A stage that was stopped or failed stays *to do*, even if it left files behind.
4. **Progress.** Each stage shows *to do*, *running*, *done*, *failed* or *blocked*; hover ⓘ for the reason.
   - The bar at the bottom shows the overall run and the elapsed time.
   - Logs are saved in `Reconstruction/runs/<match>_<quarter>/`.
5. **Stop** ends the running stage and the rest of the queue.

## Stages

| Part | Stage | Runs on | Script |
|---|---|---|---|
| Data | Camera calibration | CPU | `Reconstruction/scripts/calibrate_court_mask.py` |
| Data | Player positions | CPU | `Reconstruction/scripts/extract_old_q01.py` |
| Data | Possession / status labels | CPU | `Runner/pipeline.py` (from the labels zip) |
| Data | Event labels per frame | CPU | `Reconstruction/scripts/make_c03_dense.py` |
| Tracks | Unified tables, player tracks, ball track, export for Unreal | CPU | `build_unified.py`, `lift_players.py`, `lift_ball.py`, `export_ue.py` |
| Ball | 3D ball (tracker), 2D preview video | CPU | `ball3d.py`, `render_preview_2d.py` |
| Body motion | Body pose per frame (HMR2.0) | local GPU, hours | `M4/batch_infer_sam30.py` (hmr2 environment) |
| Body motion | GVHMR input, GVHMR | CPU, GPU server (hours) | `M4/prepare_q01_full_input.py`, `M4/gvhmr/run_gvhmr_quarters.sh` |
| Body motion | Lift, smooth, fuse, bones, rest pose, refine | CPU | `M4/lift_pose_to_world.py` … `M4/refine_motion.py` |
| Body motion | 3D ball (physics + foot contact) | CPU | `ball_hybrid.py` (needs the players' feet) |
| Unreal | Player-view cameras | CPU | `pov_yaw.py` |
| Unreal | Write animations into Unreal | Unreal headless | `ue_write_refined.py` |

The same stages run from a terminal:

```
python Runner/pipeline.py --match 664481WE --quarter Q04 --list
python Runner/pipeline.py --match 664481WE --quarter Q04 --stages positions,labels,events,unified
```

## Status of match 664481WE (2026-12-14)

| Quarter | Teams | Done | Left |
|---|---|---|---|
| Q01, Q04, Q07 | Blue vs Red | every stage up to the player-view cameras | writing the s3 animations into Unreal (left out on purpose) |
| Q02 | Red vs Yellow | data, tracks, ball tracker, 2D preview | body motion (Blue vs Red only, see *Current limits*) |
| Q04clip | Blue vs Red | test clip, every stage up to the player-view cameras | — |
| Q03, Q05, Q06, Q08, Q09 | include Yellow | — | data, tracks and ball can run; body motion cannot |

## Checking the setup and the whole chain

- **Check setup…** (or `python Runner/pipeline.py --match 664481WE --quarter Q04 --check-setup`) lists everything a run needs.
  - Python environments and packages; CUDA and the HMR2.0 checkpoint.
  - The SMPL body model, the Ch38 rest skeleton and the court sizes.
  - GPU, FFmpeg and Unreal; the inputs of the chosen match.
- **A short test clip** runs every stage in minutes instead of hours.
  - It reuses the quarter's existing GVHMR result, cut to the same frames.
  - It then appears as quarter `Q04clip` in the window.

```
python Runner/pipeline.py --match 664481WE --quarter Q04 --make-clip 120 60      # 60 s from 2:00
python Runner/pipeline.py --match 664481WE --quarter Q04clip --stages labels,events,unified,tracks,balltrack,export,ball3d,preview,hmr2,lift,smooth,fuse,bones,rest,refine,ball,pov
python Runner/compare_clip.py --match 664481WE --clip Q04clip                    # clip vs the full quarter, same frames
```

Result on 2026-12-14:
- **Run:** the clip ran through all 18 stages up to the player-view cameras. HMR2.0 took 11 min for the 1,800 frames.
- **Comparison with the full Q04 run:**
  - Tracks, character motion and 3D ball are identical.
  - HMR2.0 joint angles differ by a median of 0.08° (GPU rounding).

## Settings

`Runner/runner_config.json`, created on first run:

| Setting | What it is |
|---|---|
| `python_base` | Python for most stages |
| `python_hmr2` | Python for HMR2.0 |
| `unreal_cmd` | `UnrealEditor-Cmd` |
| `gpu_host` | SSH host for GVHMR |
| `refine_tag` | Version of the refined motion (`s3`) |

## Current limits

- **Blue vs Red only.** The body-motion and Unreal stages handle quarters where Blue plays Red, as Q01, Q04 and Q07 of 664481WE do. Quarters with the Yellow team can run the data, track and ball stages only.
- **Masks.** The SAM 3 player masks are on disk only for 664481WE. Other matches need the masks zip from the data partner (*Add file…*).
- **GVHMR server.** `M4/gvhmr/run_gvhmr_quarters.sh` sends GVHMR to the GPU server (`gpu_host` in `runner_config.json`). When that server is busy, wait or reuse an existing GVHMR result, as the test clip does.
- **Unreal animation names.** Animations are written as `<jersey>_<quarter>_full_ch38_<tag>`. Putting them into the replay level is still done in the editor.
