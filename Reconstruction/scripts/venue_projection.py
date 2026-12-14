"""Rebuild the venue from the single fisheye camera (projection mapping).

1. Background plate: median of frames over the quarter (players vanish); burned-in text painted out.
2. Proxy geometry in court metres: a ground rectangle over the turf and four vertical walls on the
   board line (turf edge found in the plate, lifted through the calibration), WALL_H tall.
3. Every texel of every surface is projected through the calibrated fisheye into the plate. Texels
   the camera never saw (behind it, outside the image) stay black/transparent, as in a real
   single-camera rebuild.
Writes Reconstruction/venue/<M>/{plate.png, ground.png, wall_*.png, venue.json}.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, argparse, numpy as np, cv2

PROJ = PROJECT_ROOT
sys.path.insert(0, f'{PROJ}/M5')
import head_direction as hd

WALL_H = 8.0          # m
GROUND_PPM, WALL_PPM = 60, 40


def plate(M, f0, f1, n=240):
    vid = json.load(open(f'{PROJ}/Reconstruction/configs/paths.json'))['video_files'][M]
    cap = cv2.VideoCapture(f'{PROJ}/{vid}'); st = []
    for f in np.linspace(f0, f1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if ok: st.append(im)
    P = np.median(np.stack(st), axis=0).astype(np.uint8)
    txt = np.zeros(P.shape[:2], np.uint8)
    txt[0:75, 0:560] = 255; txt[0:45, 1500:1920] = 255      # burned-in frame counter / timestamp
    return cv2.inpaint(P, txt, 7, cv2.INPAINT_TELEA)


def sample_surface(C, P, pts):
    """pts (h,w,3) court metres -> rgba texture sampled from the plate."""
    K, D, R, t = C
    h, w, _ = pts.shape
    X = pts.reshape(-1, 3)
    zc = (R @ X.T).T[:, 2] + t[2]
    uv = cv2.fisheye.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t, K, D)[0][:, 0]
    ok = (zc > 0.2) & (uv[:, 0] >= 0) & (uv[:, 0] < 1919) & (uv[:, 1] >= 0) & (uv[:, 1] < 1079)
    mx = uv[:, 0].reshape(h, w).astype(np.float32); my = uv[:, 1].reshape(h, w).astype(np.float32)
    rgb = cv2.remap(P, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = (ok.reshape(h, w) * 255).astype(np.uint8)
    a = cv2.erode(a, np.ones((3, 3), np.uint8))
    rgb[a == 0] = 0
    return np.dstack([rgb, a])


def board_line(C, P):
    """turf edge in the plate -> (x_min, x_max, y_min, y_max) of the board rectangle."""
    hsv = cv2.cvtColor(P, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 60)).astype(np.uint8) * 255
    g = cv2.morphologyEx(cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g); k = 1 + np.argmax(st[1:, 4])
    cnt, _ = cv2.findContours(((lab == k) * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    xy = hd.lift(C, max(cnt, key=len)[:, 0].astype(float), 0.0)
    xy = xy[np.hypot(*xy.T) < 40]
    ends = (np.abs(xy[:, 1]) > 2.5) & (np.abs(xy[:, 1]) < 5.5); sides = np.abs(xy[:, 0]) < 8.0   # away from the goal mouths (nets break the turf)
    return (np.percentile(xy[ends & (xy[:, 0] < 0), 0], 5), np.percentile(xy[ends & (xy[:, 0] > 0), 0], 95),
            np.percentile(xy[sides & (xy[:, 1] < 0), 1], 5), np.percentile(xy[sides & (xy[:, 1] > 0), 1], 95))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE')
    ap.add_argument('--frames', default='11300,33400')
    ap.add_argument('--far_offset', type=float, default=0.0)     # push walls back to become a backdrop (m)
    ap.add_argument('--end_offset', type=float, default=0.0)
    ap.add_argument('--wall_h', type=float, default=WALL_H)
    a = ap.parse_args(); M = a.match
    od = f'{PROJ}/Reconstruction/venue/{M}'; os.makedirs(od, exist_ok=True)
    C = hd.calib(M)
    P = cv2.imread(f'{od}/plate.png') if os.path.exists(f'{od}/plate.png') else plate(M, *map(int, a.frames.split(',')))
    cv2.imwrite(f'{od}/plate.png', P)
    x0, x1, y0, y1 = board_line(C, P)
    print(f'board rectangle x {x0:.2f}..{x1:.2f}  y {y0:.2f}..{y1:.2f} m')

    # ground: row 0 = far side (y1), column 0 = x0
    gw, gh = int((x1 - x0) * GROUND_PPM), int((y1 - y0) * GROUND_PPM)
    gx, gy = np.meshgrid(np.linspace(x0, x1, gw), np.linspace(y1, y0, gh))
    ground = sample_surface(C, P, np.dstack([gx, gy, np.zeros_like(gx)]))
    cv2.imwrite(f'{od}/ground.png', ground)

    # walls, seen from inside the court: u runs left -> right for a viewer facing the wall, row 0 = top
    X0, X1, Y1 = x0 - a.end_offset, x1 + a.end_offset, y1 + a.far_offset
    walls = {'far': ((X0, Y1), (X1, Y1)), 'right': ((X1, Y1), (X1, y0)),
             'near': ((X1, y0), (X0, y0)), 'left': ((X0, y0), (X0, Y1))}
    meta = dict(match=M, board=dict(x0=x0, x1=x1, y0=y0, y1=y1), wall_h=a.wall_h, walls={},
                backdrop=dict(far_offset=a.far_offset, end_offset=a.end_offset))
    for name, (a0, a1) in walls.items():
        L = np.hypot(a1[0] - a0[0], a1[1] - a0[1])
        w, h = int(L * WALL_PPM), int(a.wall_h * WALL_PPM)
        s = np.linspace(0, 1, w); z = np.linspace(a.wall_h, 0, h)
        S, Z = np.meshgrid(s, z)
        X = a0[0] + (a1[0] - a0[0]) * S; Y = a0[1] + (a1[1] - a0[1]) * S
        tex = sample_surface(C, P, np.dstack([X, Y, Z]))
        cv2.imwrite(f'{od}/wall_{name}.png', tex)
        meta['walls'][name] = dict(a=list(a0), b=list(a1), length=L, seen=float((tex[..., 3] > 0).mean()))
        print(f'wall {name}: {L:.1f} m, {100 * (tex[..., 3] > 0).mean():.0f}% seen by the camera')
    json.dump(meta, open(f'{od}/venue.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
