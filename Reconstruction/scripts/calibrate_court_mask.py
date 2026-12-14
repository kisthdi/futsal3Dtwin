"""Fisheye court calibration for any match: vendor foot points + the C03 field mask.

1. Initial fit exactly as calibrate_court_iso.py (fx = fy): vendor foot pixel <-> court position
   pairs from the vendor position files (first quarter with data).
2. Refinement: jointly minimise
     - vendor residuals (px, robust), which fix where along the court things are, and
     - the distance from the projected court outline (courts.json size) to the edge of the
       match's field mask (C03 data/vendor_field_mask, 255 inside the court), which fixes the
       court shape. Vendor coordinates are nominal and biased near the lines; the mask is not.
Writes Reconstruction/calib/<M>_mask.json (same keys as <M>_iso.json) and a QA overlay
Reconstruction/qa/calib/<M>_mask.jpg.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, io, re, json, zipfile, argparse, numpy as np, pandas as pd, cv2
from scipy.optimize import least_squares
from calibrate_court_iso import pack, project_fisheye, initial_guess, residuals as vendor_res

PROJ = PROJECT_ROOT
W, H = 1920, 1080
BOUND_W = 3.0          # weight of one outline sample vs one vendor point (both in px)
N_OUTLINE = 400


def vendor_pairs(match, quarter, stride, court):
    z = zipfile.ZipFile(f'{PROJ}/Position - OLD/position_data_all_matches.zip')
    rows = []
    for n in z.namelist():
        if f'/{match}_{quarter}/' in n and n.endswith('.csv') and 'BALL' not in n:
            d = pd.read_csv(io.BytesIO(z.read(n)))[['framenum', 'foot_x', 'foot_y', 'x_position', 'y_position']].dropna()
            rows.append(d.iloc[::stride])
    d = pd.concat(rows)
    d = d[(d.foot_x >= 0) & (d.foot_x < W) & (d.foot_y >= 0) & (d.foot_y < H)]      # same cleaning as the iso fit
    d = d[d.x_position.between(*court['x_m']) & d.y_position.between(*court['y_m'])]
    return d[['x_position', 'y_position']].to_numpy(float), d[['foot_x', 'foot_y']].to_numpy(float)


def outline(xr, yr, n=N_OUTLINE):
    (x0, x1), (y0, y1) = xr, yr
    per = n // 4
    t = np.linspace(0, 1, per, endpoint=False)
    sides = [np.c_[x0 + (x1 - x0) * t, np.full(per, y0)], np.c_[np.full(per, x1), y0 + (y1 - y0) * t],
             np.c_[x1 - (x1 - x0) * t, np.full(per, y1)], np.c_[np.full(per, x0), y1 - (y1 - y0) * t]]
    return np.vstack(sides)


def edge_distance(mask):
    edge = cv2.Canny(mask, 50, 150)
    return cv2.distanceTransform(255 - edge, cv2.DIST_L2, 5)


def sample(dt, uv):
    u = np.clip(uv[:, 0], 0, W - 1.001); v = np.clip(uv[:, 1], 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int); a, b = u - u0, v - v0
    return (dt[v0, u0] * (1 - a) * (1 - b) + dt[v0, u0 + 1] * a * (1 - b)
            + dt[v0 + 1, u0] * (1 - a) * b + dt[v0 + 1, u0 + 1] * a * b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', required=True); ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--stride', type=int, default=15)
    a = ap.parse_args(); M = a.match
    court = json.load(open(f'{PROJ}/Reconstruction/configs/courts.json'))[M]
    xy, uv = vendor_pairs(M, a.quarter, a.stride, court)
    mask = cv2.imread(f'{PROJ}/Reconstruction/field_masks/{M}_field_mask.png', 0)
    dt = edge_distance(mask)
    O = outline(court['x_m'], court['y_m'])
    O3 = np.c_[O, np.zeros(len(O))]

    p0 = initial_guess((W, H), court['size_m'])
    lo = [200, W * 0.3, H * 0.2, -1, -1, -1, -1, -np.pi, -np.pi, -np.pi, -60, -60, -30]   # as calibrate_court_iso
    hi = [3000, W * 0.7, H * 0.8, 1, 1, 1, 1, np.pi, np.pi, np.pi, 60, 60, 60]
    s1 = least_squares(vendor_res, p0, args=(xy, uv), bounds=(lo, hi), method='trf', max_nfev=1500)

    def joint(p):   # both terms RMS-normalised; BOUND_W = weight of the outline term
        K, D, R, t = pack(p)
        rb = sample(dt, project_fisheye(K, D, R, t, O3))
        return np.r_[vendor_res(p, xy, uv) / np.sqrt(2 * len(xy)), BOUND_W * rb / np.sqrt(len(O))]
    s2 = least_squares(joint, s1.x, bounds=(lo, hi), method='trf', max_nfev=1500)

    def report(p):
        K, D, R, t = pack(p)
        ev = np.linalg.norm(vendor_res(p, xy, uv).reshape(-1, 2), axis=1)
        eb = sample(dt, project_fisheye(K, D, R, t, O3))
        return np.median(ev), np.median(eb), np.percentile(eb, 90)
    r1, r2 = report(s1.x), report(s2.x)
    K, D, R, t = pack(s2.x)
    cam = -R.T @ t
    out = dict(match=M, court_id=court['court_id'], cam=court['cam'], image_size=[W, H], model='cv2.fisheye',
               iso_focal=True, court_size_m=court['size_m'], court_x_m=court['x_m'], court_y_m=court['y_m'],
               K=K.tolist(), D=D.tolist(), R=R.tolist(), t=t.tolist(), camera_position_m=cam.tolist(),
               metrics=dict(vendor_px_median=r2[0], outline_px_median=r2[1], outline_px_p90=r2[2],
                            vendor_only=dict(vendor_px_median=r1[0], outline_px_median=r1[1], outline_px_p90=r1[2])))
    os.makedirs(f'{PROJ}/Reconstruction/calib', exist_ok=True)
    json.dump(out, open(f'{PROJ}/Reconstruction/calib/{M}_mask.json', 'w'), indent=2)

    # QA overlay: mask edge (magenta), refined court lines (yellow), halfway line + centre circle
    vid = json.load(open(f'{PROJ}/Reconstruction/configs/paths.json'))['video_files'][M]
    cap = cv2.VideoCapture(f'{PROJ}/{vid}'); cap.set(cv2.CAP_PROP_POS_FRAMES, 6000); ok, im = cap.read()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cnts, -1, (255, 0, 255), 3)
    xc = (court['x_m'][0] + court['x_m'][1]) / 2
    lines = [O, np.c_[np.full(60, xc), np.linspace(*court['y_m'], 60)],
             np.c_[xc + 3 * np.cos(np.linspace(0, 2 * np.pi, 80)), 3 * np.sin(np.linspace(0, 2 * np.pi, 80))]]
    for L in lines:
        p = project_fisheye(K, D, R, t, np.c_[L, np.zeros(len(L))]).astype(int)
        cv2.polylines(im, [p], L is O or L is lines[2], (0, 255, 255), 3)
    cv2.putText(im, f'{M}  outline err median {r2[1]:.1f}px (vendor-only {r1[1]:.1f})  vendor err {r2[0]:.1f}px',
                (30, 1050), 0, 1.1, (255, 255, 255), 3)
    os.makedirs(f'{PROJ}/Reconstruction/qa/calib', exist_ok=True)
    cv2.imwrite(f'{PROJ}/Reconstruction/qa/calib/{M}_mask.jpg', cv2.resize(im, (1280, 720)))
    print(f'{M}: outline median {r1[1]:.1f} -> {r2[1]:.1f} px (p90 {r1[2]:.1f} -> {r2[2]:.1f}) | vendor median {r1[0]:.1f} -> {r2[0]:.1f} px '
          f'| f={K[0, 0]:.0f} cam=({cam[0]:.1f},{cam[1]:.1f},{cam[2]:.1f}) m')


if __name__ == '__main__':
    main()
