"""
Emit UE-ready player tracks for a quarter.
Input: unified players.parquet (already x_m, y_m per jersey per frame from OLD).
Steps: light temporal smoothing + heading (yaw) from velocity, per-jersey.
Output: Reconstruction/tracks/<M>_<Q>_players.parquet
        columns: frame, t_s, jersey, team, number, x_m, y_m, vx, vy, speed, yaw_deg
"""
import os, json, argparse, numpy as np, pandas as pd

def smooth1(x, k=5):
    if k <= 1 or len(x) < k: return x
    pad = k // 2
    xx = np.pad(x, (pad,pad), mode='edge')
    kern = np.ones(k)/k
    return np.convolve(xx, kern, mode='valid')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--smooth_k', type=int, default=7)
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    df = pd.read_parquet(f'Reconstruction/tables/{M}_{Q}/players.parquet')
    out_parts = []
    for jersey, g in df.groupby('jersey'):
        g = g.sort_values('frame').reset_index(drop=True)
        x = smooth1(g['x_m'].to_numpy(), args.smooth_k)
        y = smooth1(g['y_m'].to_numpy(), args.smooth_k)
        vx = np.gradient(x) * args.fps
        vy = np.gradient(y) * args.fps
        speed = np.hypot(vx, vy)
        # Heading only well-defined when moving; else keep previous
        yaw = np.degrees(np.arctan2(vy, vx))
        # Latch yaw when nearly still (<0.4 m/s)
        yaw_out = np.zeros_like(yaw)
        last = 0.0
        for i, sp in enumerate(speed):
            if sp > 0.4: last = yaw[i]
            yaw_out[i] = last
        out_parts.append(pd.DataFrame({
            'frame': g['frame'].to_numpy(),
            't_s':   g['t_s'].to_numpy(),
            'jersey': jersey,
            'team':   g['team'].iloc[0],
            'number': int(g['number'].iloc[0]),
            'x_m': x.astype(np.float32),
            'y_m': y.astype(np.float32),
            'vx':  vx.astype(np.float32),
            'vy':  vy.astype(np.float32),
            'speed':   speed.astype(np.float32),
            'yaw_deg': yaw_out.astype(np.float32),
        }))
    out = pd.concat(out_parts, ignore_index=True).sort_values(['frame','jersey']).reset_index(drop=True)
    os.makedirs('Reconstruction/tracks', exist_ok=True)
    outp = f'Reconstruction/tracks/{M}_{Q}_players.parquet'
    out.to_parquet(outp, index=False)
    print(f'wrote {outp}   rows={len(out)}   jerseys={sorted(out.jersey.unique())}')
    print(f'speed p50={np.median(out.speed):.2f} p95={np.percentile(out.speed,95):.2f} max={out.speed.max():.2f} m/s')
if __name__ == '__main__':
    main()
