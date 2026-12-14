"""How far the head sits above / in front of the shoulder line, vs the Ch38 rest pose."""
import sys, numpy as np
sys.path.insert(0, 'M4'); import refine_motion as rm
rig = rm.Rig(f'{rm.EXP}/rest_ch38.json')
I = rig.idx

def measure(wp):
    sh = (wp[:, I['LeftArm']] + wp[:, I['RightArm']]) / 2
    up = rig.up
    hd = wp[:, I['Head']] - sh
    height = hd @ up
    torso = wp[:, I['Spine2']] - wp[:, I['Hips']]
    lean = np.degrees(np.arccos(np.clip((torso @ up) / np.linalg.norm(torso, axis=1), -1, 1)))
    neck = wp[:, I['Head']] - wp[:, I['Neck']]
    neck_tilt = np.degrees(np.arccos(np.clip((neck @ up) / np.linalg.norm(neck, axis=1), -1, 1)))
    return height, lean, neck_tilt

rest = rig.pos - rig.pos[I['Hips']]
h0, _, _ = measure(rest[None])
print(f'rest: head {h0[0]:.1f} cm above the shoulder line')
if __name__ == '__main__':
    for j in sys.argv[1].split(','):
        fr, pres, q, pel, yaw = rm.load_csv(j, '_full_gv')
        c, p, _ = rm.refine(rig, q[:6000], pel[:6000], yaw[:6000])
        h, lean, nt = measure(rm.fk(rig, c))
        print(f'{j}: head above shoulders p50 {np.median(h):5.1f} p10 {np.percentile(h, 10):5.1f} cm | '
              f'torso lean p50 {np.median(lean):4.1f} | head-neck tilt p50 {np.median(nt):4.1f} p90 {np.percentile(nt, 90):4.1f} deg')
