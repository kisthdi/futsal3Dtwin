"""
Build the fisheye-to-canonical-topdown remap LUT for a match, using its
calibration. Render one QA image (with court lines + player foot markers).
"""
import os, json, argparse, numpy as np, cv2, pandas as pd, glob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--frame', type=int, default=22000)
    ap.add_argument('--px_per_m', type=int, default=50)
    args = ap.parse_args()

    paths = json.load(open('Reconstruction/configs/paths.json'))
    calib = json.load(open(f'Reconstruction/calib/{args.match}.json'))
    K = np.array(calib['K']); D = np.array(calib['D'])
    R = np.array(calib['R']); t = np.array(calib['t'])
    L, Wc = calib['court_size_m']
    xrng = calib['court_x_m']; yrng = calib['court_y_m']

    ppm = args.px_per_m
    W_out = int(round((xrng[1]-xrng[0]) * ppm))
    H_out = int(round((yrng[1]-yrng[0]) * ppm))
    print(f'canonical output: {W_out} x {H_out}  ({ppm} px/m)')

    # Build a grid of court-plane points (world X,Y,0)
    ys, xs = np.mgrid[0:H_out, 0:W_out].astype(np.float64)
    Xm = xrng[0] + (xs + 0.5) / ppm
    Ym = yrng[1] - (ys + 0.5) / ppm    # image Y grows down; court Y+ points "away", so flip
    XYZ = np.stack([Xm, Ym, np.zeros_like(Xm)], axis=-1).reshape(-1,3)

    rvec,_ = cv2.Rodrigues(R)
    img_pts,_ = cv2.fisheye.projectPoints(XYZ.reshape(-1,1,3), rvec, t.reshape(3,1), K, D)
    img_pts = img_pts.reshape(H_out, W_out, 2).astype(np.float32)
    map_x = img_pts[...,0]
    map_y = img_pts[...,1]

    os.makedirs('Reconstruction/calib', exist_ok=True)
    np.save(f'Reconstruction/calib/{args.match}_remap_x.npy', map_x)
    np.save(f'Reconstruction/calib/{args.match}_remap_y.npy', map_y)

    # Render a QA frame
    v = paths['video_files'][args.match]
    cap = cv2.VideoCapture(v)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, fr = cap.read(); cap.release()
    assert ok
    warped = cv2.remap(fr, map_x, map_y, cv2.INTER_LINEAR, borderValue=(30,30,30))

    # Overlay court lines (per FIFA-ish futsal markings): outer rectangle, halfway line, centre spot.
    def m2px(xm, ym):
        u = int(round((xm - xrng[0]) * ppm))
        v = int(round((yrng[1] - ym) * ppm))
        return u, v
    lw = 2
    for a,b in [((xrng[0], yrng[0]),(xrng[1], yrng[0])),
                ((xrng[0], yrng[1]),(xrng[1], yrng[1])),
                ((xrng[0], yrng[0]),(xrng[0], yrng[1])),
                ((xrng[1], yrng[0]),(xrng[1], yrng[1])),
                ((0, yrng[0]),(0, yrng[1]))]:
        cv2.line(warped, m2px(*a), m2px(*b), (0,255,255), lw)
    cv2.circle(warped, m2px(0,0), int(round(3.0*ppm)), (0,255,255), lw)

    # Overlay this frame's players (from OLD CSVs) as dots
    cache = f'Reconstruction/cache/{args.match}_{args.quarter}_old_position'
    for f in sorted(glob.glob(os.path.join(cache,'position_analysis_result_*.csv'))):
        base = os.path.basename(f).replace('position_analysis_result_','').replace('.csv','')
        df = pd.read_csv(f)
        row = df[df.framenum == args.frame]
        if row.empty: continue
        row = row.iloc[0]
        u,vv = m2px(row.x_position, row.y_position)
        colr = (0,0,255) if base.startswith('R') else (255,0,0) if base.startswith('B') else \
               (0,255,255) if base.startswith('Y') else (255,255,255)
        cv2.circle(warped, (u,vv), 10, colr, -1)
        cv2.putText(warped, base, (u+8, vv-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    os.makedirs('Reconstruction/qa', exist_ok=True)
    outp = f'Reconstruction/qa/{args.match}_normalized_f{args.frame}.jpg'
    cv2.imwrite(outp, warped, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f'wrote {outp}   canonical size {warped.shape[1]}x{warped.shape[0]}')

if __name__ == '__main__':
    main()
