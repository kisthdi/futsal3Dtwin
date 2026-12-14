"""Clean futsal court texture for UE (replaces the projected turf photo on the ground plane).

Layout measured from the real court (projected plate, Reconstruction/venue/<M>/ground.png):
  boundary 26.7 x 13.1 m (courts.json), halfway line + centre spot, NO centre circle,
  penalty "D" at each end: arcs of radius D_R around points D_C either side of the goal centre on the goal
  line, joined by a straight segment (depth 4.5 m on the centre line; the arcs meet the goal line at +-5.0 m),
  corner arcs r = 0.25 m. Lines 8 cm, white.
Turf: the video's green with 1.5 m mowing stripes and fine grain. The texture covers exactly the ground plane
(the board rectangle in venue.json), so the UE ground actor keeps its placement.
Writes Reconstruction/venue/<M>/court_ue.png.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import json, argparse, numpy as np, cv2

PROJ = PROJECT_ROOT
PPM = 100
LINE = 0.08
D_R, D_C = 4.5, 0.5          # arcs meet the goal line at +-5.0 m (far side paint reads ~0.4 m tighter: fisheye stretch)
TURF = np.array([22,125,72], float)        # BGR albedo (lit material, scene exposure -1 EV)
STRIPE, GRAIN = 0.035, 0.035


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE'); a = ap.parse_args()
    b = json.load(open(f'{PROJ}/Reconstruction/venue/{a.match}/venue.json'))['board']
    c = json.load(open(f'{PROJ}/Reconstruction/configs/courts.json'))[a.match]
    (X0, X1), (Y0, Y1) = c['x_m'], c['y_m']
    W, H = int((b['x1'] - b['x0']) * PPM), int((b['y1'] - b['y0']) * PPM)
    xs = b['x0'] + (np.arange(W) + 0.5) / PPM; ys = b['y1'] - (np.arange(H) + 0.5) / PPM      # row 0 = far side
    Xg, Yg = np.meshgrid(xs, ys)
    rng = np.random.default_rng(0)
    stripe = 1 + STRIPE * np.sign(np.sin(np.pi * (Xg - X0) / 1.5))
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * GRAIN
    blotch = cv2.GaussianBlur(rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 6)
    blotch = cv2.resize(blotch, (W, H)) * 0.6 * GRAIN
    outside = (Xg < X0) | (Xg > X1) | (Yg < Y0) | (Yg > Y1)
    tone = stripe * (1 + grain + blotch) * np.where(outside, 0.9, 1.0)
    img = np.clip(TURF[None, None] * tone[..., None], 0, 255)

    # lines: distance fields -> anti-aliased coverage
    def seg(p, q):
        (x1, y1), (x2, y2) = p, q; v = np.array([x2 - x1, y2 - y1]); L2 = v @ v
        t = np.clip(((Xg - x1) * v[0] + (Yg - y1) * v[1]) / L2, 0, 1)
        return np.hypot(Xg - (x1 + t * v[0]), Yg - (y1 + t * v[1]))
    def arc(cx, cy, r, a0, a1):
        ang = np.arctan2(Yg - cy, Xg - cx); d = np.abs(np.hypot(Xg - cx, Yg - cy) - r)
        inside = ((ang - a0) % (2 * np.pi)) <= ((a1 - a0) % (2 * np.pi))
        return np.where(inside, d, 1e9)
    D = [seg((X0, Y0), (X1, Y0)), seg((X0, Y1), (X1, Y1)), seg((X0, Y0), (X0, Y1)), seg((X1, Y0), (X1, Y1)),
         seg((0, Y0), (0, Y1)), np.maximum(np.hypot(Xg, Yg) - 0.10, 0)]
    for s, gx in ((1, X0), (-1, X1)):                       # s: direction into the pitch
        D.append(seg((gx + s * D_R, -D_C), (gx + s * D_R, D_C)))
        if s > 0:
            D += [arc(gx, D_C, D_R, 0, np.pi / 2), arc(gx, -D_C, D_R, -np.pi / 2, 0)]
        else:
            D += [arc(gx, D_C, D_R, np.pi / 2, np.pi), arc(gx, -D_C, D_R, np.pi, 3 * np.pi / 2)]
    for cx, cy, a0 in ((X0, Y0, 0), (X1, Y0, np.pi / 2), (X1, Y1, np.pi), (X0, Y1, 3 * np.pi / 2)):
        D.append(arc(cx, cy, 0.25, a0, a0 + np.pi / 2))
    dist = np.min(np.stack(D), 0)
    cov = np.clip((LINE / 2 - dist) * PPM + 0.5, 0, 1)
    img = img * (1 - cov[..., None]) + np.array([232, 234, 236.0]) * cov[..., None]
    out = f'{PROJ}/Reconstruction/venue/{a.match}/court_ue.png'
    cv2.imwrite(out, np.dstack([img.astype(np.uint8), np.full((H, W), 255, np.uint8)]))
    print(out, W, 'x', H)


if __name__ == '__main__':
    main()
