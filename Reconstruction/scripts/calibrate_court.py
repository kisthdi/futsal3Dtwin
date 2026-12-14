"""
Fit a fisheye camera model for one match, using the OLD Position CSVs as
ground-truth (pixel_foot ↔ court_meter) correspondences. Assumes players'
feet are on the ground plane Z=0. Emits Reconstruction/calib/<M>.json.
"""
import os, sys, json, glob, argparse, numpy as np, pandas as pd, cv2
from scipy.optimize import least_squares

def load_corr(cache_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(cache_dir, 'position_analysis_result_*.csv'))):
        base = os.path.basename(f).replace('position_analysis_result_', '').replace('.csv','')
        if base == 'BALL':  # ball isn't on the ground; skip for ground-plane fit
            continue
        df = pd.read_csv(f)[['framenum','foot_x','foot_y','x_position','y_position']].dropna()
        df['jersey'] = base
        rows.append(df)
    return pd.concat(rows, ignore_index=True)

def project_fisheye(K, D, R, t, XYZ):
    """XYZ: (N,3) world -> (N,2) image pixels via cv2.fisheye."""
    rvec, _ = cv2.Rodrigues(R)
    pts = XYZ.reshape(-1,1,3).astype(np.float64)
    img, _ = cv2.fisheye.projectPoints(pts, rvec, t.reshape(3,1), K, D)
    return img.reshape(-1,2)

def pack(params, image_size):
    # params: fx, fy, cx, cy, k1..k4, rx, ry, rz, tx, ty, tz
    fx, fy, cx, cy, k1, k2, k3, k4, rx, ry, rz, tx, ty, tz = params
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float64)
    D = np.array([k1,k2,k3,k4], dtype=np.float64)
    R,_ = cv2.Rodrigues(np.array([rx,ry,rz]))
    t = np.array([tx,ty,tz])
    return K,D,R,t

def residuals(params, XY_court, uv_pix, image_size):
    K,D,R,t = pack(params, image_size)
    XYZ = np.column_stack([XY_court, np.zeros(len(XY_court))])
    try:
        uv_hat = project_fisheye(K,D,R,t, XYZ)
    except cv2.error:
        return np.full(uv_pix.size, 1e6)
    return (uv_hat - uv_pix).ravel()

def initial_guess(image_size, court_size_m):
    W,H = image_size
    fx = fy = 0.5 * W  # rough for wide-angle
    cx, cy = W/2, H/2
    k = [0.0]*4
    # Camera above/behind one short side, looking across the court, elevated ~4 m
    # World frame: X along long axis (court length), Y along short axis, Z up.
    # Camera roughly at ( -court_length/2 - 3, 0, 4 ), looking toward +X, downward.
    L, Wc = court_size_m
    cam_pos = np.array([-L/2 - 3.0, 0.0, 4.0])
    # camera Z (optical axis) points from cam toward court centre (0,0,0)
    fwd = -cam_pos / np.linalg.norm(cam_pos)
    up_world = np.array([0,0,1.0])
    right = np.cross(fwd, up_world); right /= np.linalg.norm(right)
    down  = np.cross(fwd, right)
    # OpenCV camera: X right, Y down, Z forward (into scene)
    Rcw = np.stack([right, down, fwd], axis=0)  # world -> cam
    t = -Rcw @ cam_pos
    rvec, _ = cv2.Rodrigues(Rcw)
    return [fx, fy, cx, cy, *k, *rvec.ravel(), *t.ravel()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--stride', type=int, default=15, help='subsample every Nth row for speed')
    ap.add_argument('--holdout', type=float, default=0.2)
    args = ap.parse_args()

    paths = json.load(open('Reconstruction/configs/paths.json'))
    courts = json.load(open('Reconstruction/configs/courts.json'))
    M, Q = args.match, args.quarter
    ci = courts[M]; L, Wc = ci['size_m']

    cache = f'Reconstruction/cache/{M}_{Q}_old_position'
    df = load_corr(cache)
    print(f'total per-player-frame rows: {len(df)}')
    # Subsample
    df = df.iloc[::args.stride].reset_index(drop=True)
    # Filter garbage: foot inside image, meters inside court
    W,H = 1920, 1080
    df = df[(df.foot_x >= 0) & (df.foot_x < W) & (df.foot_y >= 0) & (df.foot_y < H)]
    df = df[(df.x_position >= ci['x_m'][0]) & (df.x_position <= ci['x_m'][1])]
    df = df[(df.y_position >= ci['y_m'][0]) & (df.y_position <= ci['y_m'][1])]
    df = df.reset_index(drop=True)
    print(f'after clean: {len(df)} correspondences across {df.jersey.nunique()} players')
    print(f'court x range in samples: [{df.x_position.min():.2f}, {df.x_position.max():.2f}]')
    print(f'court y range in samples: [{df.y_position.min():.2f}, {df.y_position.max():.2f}]')

    rng = np.random.default_rng(0)
    mask = rng.random(len(df)) < (1.0 - args.holdout)
    train = df[mask]; test = df[~mask]
    print(f'train {len(train)}  test {len(test)}')

    XY_tr = train[['x_position','y_position']].to_numpy(np.float64)
    uv_tr = train[['foot_x','foot_y']].to_numpy(np.float64)
    XY_te = test[['x_position','y_position']].to_numpy(np.float64)
    uv_te = test[['foot_x','foot_y']].to_numpy(np.float64)

    p0 = initial_guess((W,H), (L, Wc))
    # Bounds: keep intrinsics + distortion loosely constrained.
    lo = [ 200,  200,  W*0.3, H*0.2, -1, -1, -1, -1,  -np.pi, -np.pi, -np.pi,  -60, -60, -30]
    hi = [3000, 3000,  W*0.7, H*0.8,  1,  1,  1,  1,   np.pi,  np.pi,  np.pi,   60,  60,  60]
    print('initial residual (px RMS):', np.sqrt(np.mean(residuals(p0, XY_tr, uv_tr, (W,H))**2)))

    res = least_squares(residuals, p0, bounds=(lo,hi),
                        args=(XY_tr, uv_tr, (W,H)),
                        method='trf', max_nfev=800, verbose=2, xtol=1e-10, ftol=1e-10)
    K,D,R,t = pack(res.x, (W,H))

    # Train / test residuals in pixels
    uv_hat_tr = project_fisheye(K,D,R,t, np.column_stack([XY_tr, np.zeros(len(XY_tr))]))
    err_tr = np.linalg.norm(uv_hat_tr - uv_tr, axis=1)
    uv_hat_te = project_fisheye(K,D,R,t, np.column_stack([XY_te, np.zeros(len(XY_te))]))
    err_te = np.linalg.norm(uv_hat_te - uv_te, axis=1)
    print(f'\nPIXEL error (foot reprojection):')
    print(f'  train  median={np.median(err_tr):6.2f}  p90={np.percentile(err_tr,90):6.2f}  p99={np.percentile(err_tr,99):7.2f}')
    print(f'  test   median={np.median(err_te):6.2f}  p90={np.percentile(err_te,90):6.2f}  p99={np.percentile(err_te,99):7.2f}')

    # Round-trip: pixel foot -> court meters via inverse fisheye + ground plane
    def pix_to_ground(uv, K, D, R, t):
        und = cv2.fisheye.undistortPoints(uv.reshape(-1,1,2).astype(np.float64), K, D).reshape(-1,2)
        # Ray in camera coords: (u_und, v_und, 1)
        rays_cam = np.column_stack([und, np.ones(len(und))])
        # Ray in world: cam_pos + s*(R^T @ rays_cam)
        R_inv = R.T
        cam_pos_w = -R_inv @ t
        rays_w = (R_inv @ rays_cam.T).T
        # Intersect z=0: s = -cam_pos_w[2] / rays_w[:,2]
        with np.errstate(divide='ignore', invalid='ignore'):
            s = -cam_pos_w[2] / rays_w[:,2]
        XY = cam_pos_w[:2] + s[:,None] * rays_w[:,:2]
        return XY, s

    XY_tr_hat, s_tr = pix_to_ground(uv_tr, K, D, R, t)
    XY_te_hat, s_te = pix_to_ground(uv_te, K, D, R, t)
    m_err_tr = np.linalg.norm(XY_tr_hat - XY_tr, axis=1)
    m_err_te = np.linalg.norm(XY_te_hat - XY_te, axis=1)
    print(f'\nMETER error (pixel -> ground plane, versus OLD ground truth):')
    print(f'  train  median={np.median(m_err_tr):5.3f} m  p90={np.percentile(m_err_tr,90):5.3f}  p99={np.percentile(m_err_tr,99):5.3f}')
    print(f'  test   median={np.median(m_err_te):5.3f} m  p90={np.percentile(m_err_te,90):5.3f}  p99={np.percentile(m_err_te,99):5.3f}')

    # Camera position in world
    R_inv = R.T; cam_pos_w = -R_inv @ t
    print(f'\nRecovered camera position (m): x={cam_pos_w[0]:.2f} y={cam_pos_w[1]:.2f} z={cam_pos_w[2]:.2f}')
    print(f'Focal length: fx={K[0,0]:.1f} fy={K[1,1]:.1f}  principal ({K[0,2]:.1f}, {K[1,2]:.1f})')
    print(f'Distortion k1..k4: {D.tolist()}')

    out = {
        'match': M, 'quarter': Q,
        'image_size': [W, H],
        'court_size_m': [L, Wc],
        'court_x_m': ci['x_m'], 'court_y_m': ci['y_m'],
        'model': 'cv2.fisheye',
        'K': K.tolist(), 'D': D.tolist(),
        'R': R.tolist(), 't': t.tolist(),
        'camera_position_m': cam_pos_w.tolist(),
        'metrics': {
            'pixel_error_median_train': float(np.median(err_tr)),
            'pixel_error_p90_train': float(np.percentile(err_tr,90)),
            'pixel_error_median_test': float(np.median(err_te)),
            'pixel_error_p90_test': float(np.percentile(err_te,90)),
            'meter_error_median_train': float(np.median(m_err_tr)),
            'meter_error_p90_train': float(np.percentile(m_err_tr,90)),
            'meter_error_median_test': float(np.median(m_err_te)),
            'meter_error_p90_test': float(np.percentile(m_err_te,90)),
            'n_train': int(len(train)), 'n_test': int(len(test)),
        }
    }
    os.makedirs('Reconstruction/calib', exist_ok=True)
    outp = f'Reconstruction/calib/{M}.json'
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'\nwrote {outp}')

if __name__ == '__main__':
    main()
