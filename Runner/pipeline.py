"""Stages of the futsal 3D reconstruction, as the runner UI (Runner/futsal_runner.py) and the command line run them.

Every stage is one existing script with its arguments, the Python environment it needs, and a done-check on its output,
so a finished stage is skipped unless it is asked to re-run. Inputs per match come from Reconstruction/configs/paths.json,
with per-match overrides in Runner/matches.json (written when files are added in the UI).

Command line:
  python Runner/pipeline.py --match 664481WE --quarter Q04 --list          status of every stage
  python Runner/pipeline.py --match 664481WE --quarter Q04 --stages positions,labels,unified
  python Runner/pipeline.py --match 664481WE --quarter Q04 --check-setup           environments, models, tools, inputs
  python Runner/pipeline.py --match 664481WE --quarter Q04 --make-clip 120 60      60 s test clip 'Q04clip'
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, glob, shutil, zipfile, argparse, subprocess, re

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
REC = f'{PROJ}/Reconstruction'
DEFAULT_CFG = {
    'python_base': 'python3',            # pandas, scipy, OpenCV, smplx, PyTorch
    'python_hmr2': os.path.expanduser('~/anaconda3/envs/hmr2/bin/python'),  # 4D-Humans (HMR2.0)
    'unreal_cmd': 'UnrealEditor-Cmd',
    'gpu_host': 'gpu-server',                                                  # SSH host for GVHMR
    'refine_tag': 's3',                                                 # refined_full_gv_<tag>
}
JERSEYS = ['B1', 'B2', 'B3', 'B4', 'B5', 'R1', 'R2', 'R3', 'R4', 'R5']   # the pose stages handle Blue vs Red quarters


def cfg():
    p = f'{HERE}/runner_config.json'
    if not os.path.exists(p): json.dump(DEFAULT_CFG, open(p, 'w'), indent=2)
    return {**DEFAULT_CFG, **json.load(open(p))}


def paths():
    return json.load(open(f'{REC}/configs/paths.json'))


def overrides(M=None):
    p = f'{HERE}/matches.json'
    o = json.load(open(p)) if os.path.exists(p) else {}
    return o.get(M, {}) if M else o


def set_override(M, key, value):
    p = f'{HERE}/matches.json'; o = overrides(); o.setdefault(M, {})[key] = value
    json.dump(o, open(p, 'w'), indent=2)


def matches():
    return sorted(set(paths()['video_files']) | set(overrides()))


# ---------------- inputs ----------------
def video(M):
    v = overrides(M).get('video') or paths()['video_files'].get(M)
    return v if not v or os.path.isabs(v) else f'{PROJ}/{v}'


def position_zip(M):
    z = overrides(M).get('position_zip') or paths()['old_position_zip']
    return z if os.path.isabs(z) else f'{PROJ}/{z}'


def labels_zip(M):
    z = overrides(M).get('labels_zip') or paths()['old_status_zip']
    return z if os.path.isabs(z) else f'{PROJ}/{z}'


def masks_dir(M):
    return f'{REC}/cache/sam30_masks/player_masks_sam30/{M}'


def quarters(M):
    """Quarters with position data for match M (from the position zip)."""
    try:
        with zipfile.ZipFile(position_zip(M)) as z:
            q = {n.split('/')[1].split('_')[1] for n in z.namelist() if n.count('/') >= 2 and n.split('/')[1].startswith(M + '_')}
        return sorted(q) + sorted(os.path.basename(f)[len(M) + 1:-len('_clip.json')] for f in glob.glob(f'{REC}/cache/{M}_*_clip.json'))
    except (FileNotFoundError, zipfile.BadZipFile, IndexError):
        return []


def _zip_has(zp, test):
    try:
        with zipfile.ZipFile(zp) as z: return any(test(n) for n in z.namelist())
    except (FileNotFoundError, zipfile.BadZipFile): return False


def _npz_has(name, key):
    try:
        import numpy as np
        return key in np.load(f'{REC}/cache/c03/{name}', allow_pickle=True).files
    except Exception: return False


def inputs(M):
    """[(key, title, ok, detail, can_add)] for match M."""
    v = video(M)
    return [
        ('video', 'Match video (fisheye)', bool(v and os.path.exists(v)), v or 'not set', True),
        ('position_zip', 'Player positions (vendor zip)', _zip_has(position_zip(M), lambda n: f'/{M}_' in n), position_zip(M), True),
        ('labels_zip', 'Possession / status labels (zip)', _zip_has(labels_zip(M), lambda n: os.path.basename(n).startswith(M + '_')), labels_zip(M), True),
        ('masks', 'SAM 3 player masks (for body pose)', os.path.exists(f'{masks_dir(M)}/links.json'), masks_dir(M), True),
        ('c03', 'Ball tracker + event labels (C03 arrays)', _npz_has('vendor_labels_poss.npz', f'owner/{M}') and _npz_has('vendor_ball_v21.npz', f'xy/{M}'),
         f'{REC}/cache/c03/', False),
        ('calib', 'Camera calibration', bool(glob.glob(f'{REC}/calib/{M}_mask.json') or glob.glob(f'{REC}/calib/{M}_iso.json')), f'{REC}/calib/{M}_mask.json', False),
    ]


def add_input(M, key, src, log=print):
    """Copy / extract a chosen file into place for match M."""
    if key == 'video':
        dst = f'{PROJ}/Video/{os.path.basename(src)}'
        if os.path.abspath(src) != os.path.abspath(dst): log(f'copying {src} -> {dst}'); shutil.copy2(src, dst)
        set_override(M, 'video', os.path.relpath(dst, PROJ))
    elif key in ('position_zip', 'labels_zip'):
        set_override(M, key, os.path.abspath(src))
    elif key == 'masks':
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if f'/{M}/' in f'/{n}']
            if not names: raise ValueError(f'no {M}/ folder in {src}')
            root = names[0][:names[0].index(f'{M}/')]
            for n in names:
                if n.endswith('/'): continue
                out = f'{masks_dir(M)}/{n[len(root) + len(M) + 1:]}'; os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(n) as a, open(out, 'wb') as b: shutil.copyfileobj(a, b)
            log(f'extracted {len(names)} files to {masks_dir(M)}')
    else:
        raise ValueError(f'{key} cannot be added here')


# ---------------- per-quarter helpers ----------------
def frame_range(M, Q):
    """First and last tracking frame of the quarter (from the extracted positions)."""
    import pandas as pd
    fs = glob.glob(f'{REC}/cache/{M}_{Q}_old_position/*.csv')
    if not fs: raise RuntimeError('positions not extracted yet (run "Player positions" first)')
    fr = pd.concat([pd.read_csv(f, usecols=['framenum']).framenum for f in fs])
    return int(fr.min()), int(fr.max())


def teams(M, Q):
    return sorted({os.path.basename(f).replace('position_analysis_result_', '')[0]
                   for f in glob.glob(f'{REC}/cache/{M}_{Q}_old_position/position_analysis_result_*.csv') if 'BALL' not in f})


def extract_labels(M, Q):
    """Possession / status CSVs of the match from the labels zip into cache/<M>_<Q>_old_labels/."""
    out = f'{REC}/cache/{M}_{Q}_old_labels'; os.makedirs(out, exist_ok=True); n = 0
    with zipfile.ZipFile(labels_zip(M)) as z:
        for name in z.namelist():
            b = os.path.basename(name)
            if b.startswith(M + '_') and b.endswith(('_possession.csv', '_status.csv')):
                with z.open(name) as a, open(f'{out}/{b}', 'wb') as f: shutil.copyfileobj(a, f)
                print('extracted', b); n += 1
    if not n: raise RuntimeError(f'no {M}_*_possession.csv / _status.csv in {labels_zip(M)}')


# ---------------- stages ----------------
def _env(M, Q, **kw):
    return {'MATCH': M, 'QUARTER': Q, 'PYTHONUNBUFFERED': '1', **kw}


def _py(script, *args, env=None, cwd=PROJ, py='python_base'):
    return lambda M, Q: dict(argv=[cfg()[py], '-u', script, *[a(M, Q) if callable(a) else a for a in args]], env=_env(M, Q, **(env or {})), cwd=cwd)


def _call(fn):
    """Stage done in-process (a pipeline.py function), run as a subprocess so the UI stays responsive."""
    return lambda M, Q: dict(argv=[cfg()['python_base'], '-u', __file__, '--match', M, '--quarter', Q, '--call', fn], env=_env(M, Q), cwd=PROJ)


def _ue(M, Q):
    S = f'{PROJ}/UnrealProject/FutsalTwin/Content/PythonScripts/ue_write_refined.py'; tag = cfg()['refine_tag']
    return dict(argv=[cfg()['unreal_cmd'], f'{PROJ}/UnrealProject/FutsalTwin/FutsalTwin.uproject', '-run=pythonscript', f'-script={S}', '-unattended', '-nosplash'],
                env=_env(M, Q, UE_MATCH=M, UE_QUARTER=Q, UE_REFINED_DIR=f'refined_full_gv_{tag}', UE_OUT_SUFFIX=f'_full_ch38_{tag}'), cwd=PROJ)


def _gvhmr(M, Q):
    return dict(argv=['bash', f'{PROJ}/M4/gvhmr/run_gvhmr_quarters.sh', Q], env=_env(M, Q, GPU_HOST=cfg()['gpu_host']), cwd=PROJ)


E = lambda M, Q: f'{REC}/export/{M}_{Q}'


def gv_dir(Q):
    """GVHMR results of quarter Q (Q01, the first quarter done, keeps them in pose/gvhmr)."""
    d = f'{REC}/pose/gvhmr_{Q.lower()}'
    return f'{REC}/pose/gvhmr' if Q == 'Q01' and not os.path.isdir(d) else d
q_ = lambda Q: Q.lower()
f0 = lambda M, Q: str(frame_range(M, Q)[0])
f1 = lambda M, Q: str(frame_range(M, Q)[1])
nfr = lambda M, Q: str(frame_range(M, Q)[1] - frame_range(M, Q)[0] + 1)
ex = lambda *p: (lambda M, Q: all(glob.glob(x(M, Q) if callable(x) else x) for x in p))

# id, title, where, group, build(M, Q) -> {argv, env, cwd}, done(M, Q) -> bool, progress regex (done / total)
STAGES = [
    dict(id='calibrate', title='Camera calibration', where='CPU', group='Data',
         run=_py('Reconstruction/scripts/calibrate_court_mask.py', '--match', lambda M, Q: M),
         done=lambda M, Q: bool(glob.glob(f'{REC}/calib/{M}_mask.json') or glob.glob(f'{REC}/calib/{M}_iso.json'))),
    dict(id='positions', title='Player positions', where='CPU', group='Data',
         run=lambda M, Q: _py('Reconstruction/scripts/extract_old_q01.py', Q, env={'POSITION_ZIP': position_zip(M)})(M, Q),
         done=ex(lambda M, Q: f'{REC}/cache/{M}_{Q}_old_position/*.csv')),
    dict(id='labels', title='Possession / status labels', where='CPU', group='Data', run=_call('extract_labels'),
         done=ex(lambda M, Q: f'{REC}/cache/{M}_{Q}_old_labels/*_possession.csv')),
    dict(id='events', title='Event labels per frame', where='CPU', group='Data',
         run=_py('Reconstruction/scripts/make_c03_dense.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, '--f0', f0, '--n', nfr),
         done=ex(lambda M, Q: f'{REC}/cache/{M}_{Q}_c03_dense.parquet')),
    dict(id='unified', title='Unified tables', where='CPU', group='Tracks',
         run=_py('Reconstruction/scripts/build_unified.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{REC}/tables/{M}_{Q}/players.parquet')),
    dict(id='tracks', title='Player tracks (court metres)', where='CPU', group='Tracks',
         run=_py('Reconstruction/scripts/lift_players.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{REC}/tracks/{M}_{Q}_players.parquet')),
    dict(id='balltrack', title='Ball track (court metres)', where='CPU', group='Tracks',
         run=_py('Reconstruction/scripts/lift_ball.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{REC}/tracks/{M}_{Q}_ball.parquet')),
    dict(id='export', title='Export tracks for Unreal', where='CPU', group='Tracks',
         run=_py('Reconstruction/scripts/export_ue.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{E(M, Q)}/players/*.csv', lambda M, Q: f'{E(M, Q)}/events.csv')),
    dict(id='ball3d', title='3D ball (tracker)', where='CPU', group='Ball',
         run=_py('Reconstruction/scripts/ball3d.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, '--f0', f0, '--f1', f1),
         done=ex(lambda M, Q: f'{E(M, Q)}/ball3d.csv')),
    dict(id='preview', title='2D preview video', where='CPU', group='Ball',
         run=_py('Reconstruction/scripts/render_preview_2d.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{REC}/qa/{M}_{Q}_preview_*.mp4')),
    dict(id='hmr2', title='Body pose, per frame (HMR2.0)', where='GPU · hours', group='Body motion',
         run=_py('M4/batch_infer_sam30.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, py='python_hmr2'),
         done=ex(lambda M, Q: f'{REC}/pose/{M}_{Q}_hmr2_sam30.npz'), progress=r'\[sam30\] (\d+)/(\d+)'),
    dict(id='gvhmr_input', title='Body pose input for GVHMR', where='CPU', group='Body motion',
         run=_py('M4/prepare_q01_full_input.py', lambda M, Q: Q),
         done=lambda M, Q: os.path.exists(f'/tmp/sam3db_{q_(Q)}_full_input/bboxes.json') or bool(glob.glob(f'{gv_dir(Q)}/*_gvhmr.npz')),
         progress=r'\[\s*(\d+)/(\d+)\]'),
    dict(id='gvhmr', title='Body pose, world motion (GVHMR)', where='GPU server · hours', group='Body motion', run=_gvhmr,
         done=lambda M, Q: len(glob.glob(f'{gv_dir(Q)}/*_gvhmr.npz')) >= len(JERSEYS)),
    dict(id='lift', title='Lift pose to the court', where='CPU', group='Body motion',
         run=_py('M4/lift_pose_to_world.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, '--suffix', '_sam30'),
         done=ex(lambda M, Q: f'{REC}/pose/{M}_{Q}_world_sam30.npz')),
    dict(id='smooth', title='Smooth pose', where='CPU', group='Body motion',
         run=_py('M4/smooth_pose.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, '--suffix', '_sam30'),
         done=ex(lambda M, Q: f'{REC}/pose/{M}_{Q}_world_smooth_sam30.npz')),
    dict(id='fuse', title='Fuse HMR2.0 + GVHMR', where='CPU', group='Body motion',
         run=_py('M4/fuse_gvhmr.py', '--src', 'world_smooth_sam30', '--gv-dir', lambda M, Q: gv_dir(Q)),
         done=ex(lambda M, Q: f'{REC}/pose/{M}_{Q}_world_smooth_sam30*_gvhmr.npz')),   # Q01 also has an MHR head-yaw step
    dict(id='bones', title='Bone rotations for the character', where='CPU', group='Body motion',
         run=_py('M4/export_bone_quats.py', '--match', lambda M, Q: M, '--quarter', lambda M, Q: Q, '--src', 'world_smooth_sam30_gvhmr', '--out-suffix', '_full_gv'),
         done=ex(lambda M, Q: f'{E(M, Q)}/pose_bones_full_gv/*.csv')),
    dict(id='rest', title='Character rest pose', where='CPU', group='Body motion', run=_call('copy_rest'),
         done=ex(lambda M, Q: f'{E(M, Q)}/rest_ch38.json')),
    dict(id='refine', title='Refine motion (feet, root, legs)', where='CPU', group='Body motion',
         run=lambda M, Q: _py('refine_motion.py', '--range', '_full_gv', '--tag', cfg()['refine_tag'], cwd=f'{PROJ}/M4')(M, Q),
         done=ex(lambda M, Q: f"{E(M, Q)}/refined_full_gv_{cfg()['refine_tag']}/*_meta.json")),
    dict(id='ball', title='3D ball (physics + foot contact)', where='CPU', group='Body motion',
         run=lambda M, Q: _py('Reconstruction/scripts/ball_hybrid.py', env={'QUARTER_F0': f0(M, Q)})(M, Q),
         done=ex(lambda M, Q: f'{E(M, Q)}/ball_full_ue_hybrid.json')),
    dict(id='pov', title='Player-view cameras', where='CPU', group='Unreal',
         run=_py('Reconstruction/scripts/pov_yaw.py', lambda M, Q: Q),
         done=ex(lambda M, Q: f'{E(M, Q)}/pov_yaw_ue.json')),
    dict(id='unreal', title='Write animations into Unreal', where='Unreal · headless', group='Unreal', run=_ue,
         done=lambda M, Q: bool(glob.glob(f"{PROJ}/UnrealProject/FutsalTwin/Content/SMPL/Anim/B1_{Q}_full_ch38_{cfg()['refine_tag']}.uasset"))),
]
BY_ID = {s['id']: s for s in STAGES}


def copy_rest(M, Q):
    src = f'{REC}/export/664481WE_Q01/rest_ch38.json'; dst = f'{E(M, Q)}/rest_ch38.json'
    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst); print('copied', dst)


# ---------------- setup check ----------------
def _imports(py, mods, extra=''):
    code = 'import importlib\nfor m in %r:\n    importlib.import_module(m)\n%s' % (mods, extra)
    try:
        r = subprocess.run([py, '-c', code], capture_output=True, text=True, timeout=300)
        return r.returncode == 0, (r.stdout.strip() or r.stderr.strip().splitlines()[-1] if r.returncode else r.stdout.strip()) or 'ok'
    except Exception as e:
        return False, str(e)


def check_setup(M=None):
    """[(group, item, ok, detail)]: environments, model files, tools, and the inputs of match M."""
    c = cfg(); out = []
    for k in ('python_base', 'python_hmr2'):
        out.append(('Python', k, os.path.exists(c[k]), c[k]))
    ok, d = _imports(c['python_base'], ['numpy', 'scipy', 'pandas', 'pyarrow', 'cv2', 'PIL', 'smplx', 'torch', 'pycocotools', 'PyQt5'])
    out.append(('Python', 'base packages (numpy, scipy, pandas, pyarrow, OpenCV, smplx, PyTorch, PyQt5)', ok, d))
    ok, d = _imports(c['python_hmr2'], ['torch', 'cv2', 'pycocotools', 'hmr2'],
                     'import torch, os\nfrom hmr2.models import DEFAULT_CHECKPOINT\n'
                     'print("CUDA", torch.cuda.is_available(), "| checkpoint", os.path.exists(DEFAULT_CHECKPOINT))\n'
                     'assert torch.cuda.is_available() and os.path.exists(DEFAULT_CHECKPOINT)')
    out.append(('Python', 'HMR2.0 environment (4D-Humans, CUDA, checkpoint)', ok, d))
    smpl = os.path.expanduser('~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl')
    out.append(('Models', 'SMPL body model (non-commercial licence)', os.path.exists(smpl), smpl))
    rest = f'{REC}/export/664481WE_Q01/rest_ch38.json'
    out.append(('Models', 'Ch38 character rest skeleton', os.path.exists(rest), rest))
    out.append(('Models', 'Court sizes (courts.json)', os.path.exists(f'{REC}/configs/courts.json'), f'{REC}/configs/courts.json'))
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.strip()
        out.append(('Tools', 'NVIDIA GPU', bool(g), g or 'not found'))
    except Exception as e:
        out.append(('Tools', 'NVIDIA GPU', False, str(e)))
    out.append(('Tools', 'FFmpeg', bool(shutil.which('ffmpeg')), shutil.which('ffmpeg') or 'not found'))
    out.append(('Tools', 'Unreal Editor (only for the last stage)', os.path.exists(c['unreal_cmd']), c['unreal_cmd']))
    out.append(('Tools', f"GPU server for GVHMR ({c['gpu_host']})", None, 'not checked (only needed when GVHMR runs there)'))
    if M:
        for k, t, ok, d, _ in inputs(M): out.append((f'Inputs {M}', t, ok, d))
    return out


# ---------------- short clip of a quarter (for testing the whole chain) ----------------
def make_clip(M, Q, start_s=120, dur_s=60, fps=30):
    """<Q>clip: dur_s seconds of quarter Q from start_s, as its own quarter. Positions are cut from Q's extracted
    positions; the existing GVHMR result of Q is cut to the same frames (the clip reuses it instead of re-running GVHMR)."""
    import pandas as pd, numpy as np
    C = f'{Q}clip'; a, _ = frame_range(M, Q); f0, n = a + int(start_s * fps), int(dur_s * fps)
    src, dst = f'{REC}/cache/{M}_{Q}_old_position', f'{REC}/cache/{M}_{C}_old_position'
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f'{src}/*.csv'):
        d = pd.read_csv(f); d[(d.framenum >= f0) & (d.framenum < f0 + n)].to_csv(f'{dst}/{os.path.basename(f)}', index=False)
    gs, gd = f'{REC}/pose/gvhmr_{Q.lower()}', f'{REC}/pose/gvhmr_{C.lower()}'
    if glob.glob(f'{gs}/*_gvhmr.npz'):
        os.makedirs(gd, exist_ok=True)
        for f in glob.glob(f'{gs}/*_gvhmr.npz'):
            g = np.load(f); i0 = f0 - int(g['first_frame'])
            np.savez(f'{gd}/{os.path.basename(f)}', **{k: (g[k][i0:i0 + n] if g[k].ndim and len(g[k]) == len(g['body_pose']) else g[k]) for k in g.files if k != 'first_frame'},
                     first_frame=np.array(f0))
    json.dump(dict(source=Q, first_frame=f0, frames=n, start_s=start_s, dur_s=dur_s), open(f'{REC}/cache/{M}_{C}_clip.json', 'w'))
    print(f'{M} {C}: frames {f0}..{f0 + n - 1} ({dur_s} s of {Q} from {start_s} s); positions -> {dst}; GVHMR -> {gd if glob.glob(gd) else "none"}')
    return C


def _marks(M, Q):
    return f'{REC}/runs/{M}_{Q}/started'


def mark(M, Q, sid, running):
    """A stage that started and never finished cleanly stays 'to do' even if it left files behind."""
    d = _marks(M, Q); os.makedirs(d, exist_ok=True); f = f'{d}/{sid}'
    if running: open(f, 'w').close()
    elif os.path.exists(f): os.remove(f)


def is_done(M, Q, sid):
    return not os.path.exists(f'{_marks(M, Q)}/{sid}') and BY_ID[sid]['done'](M, Q)


def check(M, Q, sid):
    """Why stage sid cannot run for M/Q yet ('' when it can)."""
    ok = {k: o for k, _, o, _, _ in inputs(M)}
    need = dict(calibrate=['video'], positions=['position_zip'], labels=['labels_zip'], events=['c03'], ball3d=['c03', 'calib'],
                hmr2=['video', 'masks'], gvhmr_input=['video', 'masks'], preview=['calib'])
    miss = [k for k in need.get(sid, []) if not ok.get(k)]
    if miss: return 'missing input: ' + ', '.join(miss)
    if BY_ID[sid]['group'] in ('Body motion', 'Unreal') and os.path.exists(f'{REC}/cache/{M}_{Q}_old_position'):
        t = teams(M, Q)
        if t and t != ['B', 'R']: return f'pose stages handle Blue vs Red quarters; {Q} has {"/".join(t)}'
    return ''


def run_stage(M, Q, sid, log=print):
    """Run one stage to completion (command line). Returns the exit code."""
    r = BY_ID[sid]['run'](M, Q)
    env = {**os.environ, **r['env']}
    mark(M, Q, sid, True)
    p = subprocess.Popen(r['argv'], cwd=r['cwd'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout: log(line.rstrip())
    rc = p.wait()
    if rc == 0: mark(M, Q, sid, False)
    return rc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', required=True); ap.add_argument('--quarter', required=True)
    ap.add_argument('--stages', default=''); ap.add_argument('--list', action='store_true'); ap.add_argument('--call'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--check-setup', action='store_true'); ap.add_argument('--make-clip', nargs=2, type=float, metavar=('START_S', 'DUR_S'))
    a = ap.parse_args(); M, Q = a.match, a.quarter
    if a.call: globals()[a.call](M, Q); return
    if a.check_setup:
        bad = 0
        for g, t, ok, d in check_setup(M):
            print(f"{'✓' if ok else ('–' if ok is None else '✗')} {g:14s} {t:70s} {d}"); bad += ok is False
        sys.exit(1 if bad else 0)
    if a.make_clip: make_clip(M, Q, *a.make_clip); return
    if a.list:
        for k, t, ok, d, _ in inputs(M): print(f"{'✓' if ok else '✗'} input  {t:42s} {d}")
        for s in STAGES:
            why = check(M, Q, s['id'])
            st = 'done' if is_done(M, Q, s['id']) else ('blocked: ' + why if why else 'to do')
            print(f"  {s['id']:12s} {s['title']:38s} {s['where']:18s} {st}")
        return
    for sid in [x for x in a.stages.split(',') if x]:
        if is_done(M, Q, sid) and not a.force: print(f'== {sid}: done, skipped'); continue
        why = check(M, Q, sid)
        if why: print(f'== {sid}: {why}'); sys.exit(1)
        print(f'== {sid}'); rc = run_stage(M, Q, sid)
        if rc: print(f'== {sid} failed ({rc})'); sys.exit(rc)


if __name__ == '__main__':
    main()
