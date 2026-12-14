"""
Ball 3D lifting — physics-aware version.

Rules:
  1. Default state: ball rolling on the ground (z = BALL_R). This is the norm
     in futsal (the ball spends most of the time on the floor).
  2. In-flight (aerial) segments come only from EVIDENCE of a lift:
       - Shot: OLD possession row with is_shooting=True
       - Long chip: consecutive touches by different players with high 2D speed
         and enough flight time
  3. When in flight, the ball follows a real projectile parabola:
         z(t) = BALL_R + vz0*t - 0.5*g*t^2
     vz0 is chosen so the ball returns to BALL_R at the end of the flight,
     capped at a maximum realistic launch speed (7 m/s).
  4. Ball x,y are lightly smoothed to remove per-frame jitter.

Output: Reconstruction/tracks/<M>_<Q>_ball.parquet
        columns: frame, t_s, x_m, y_m, z_m, in_flight
"""
import os, json, argparse, numpy as np, pandas as pd

BALL_R = 0.11
G = 9.81
MAX_VZ0 = 7.0             # cap so short passes don't launch to the roof
GROUND_PASS_SPEED = 12.0  # m/s: below this, treat as rolling even if a touch gap exists
MIN_FLIGHT_S = 0.2        # segments shorter than this stay on ground

def smooth1(x, k=5):
    if k <= 1 or len(x) < k: return x
    pad = k // 2
    xx = np.pad(x, (pad, pad), mode='edge')
    kern = np.ones(k) / k
    return np.convolve(xx, kern, mode='valid')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    ball = pd.read_parquet(f'Reconstruction/tables/{M}_{Q}/ball.parquet').sort_values('frame').reset_index(drop=True)
    poss = pd.read_csv     (f'Reconstruction/tables/{M}_{Q}/possession.csv').sort_values('start_frame').reset_index(drop=True)

    # Smooth x,y
    frames = ball.frame.to_numpy()
    x = smooth1(ball.x_m.to_numpy(np.float64), 5)
    y = smooth1(ball.y_m.to_numpy(np.float64), 5)
    z = np.full_like(x, BALL_R)
    in_flight = np.zeros(len(ball), dtype=bool)

    # Fast lookup: frame -> row index
    frame_to_i = {int(f): i for i, f in enumerate(frames)}

    for i in range(len(poss) - 1):
        a = poss.iloc[i]
        b = poss.iloc[i+1]
        f_start = int(a.end_frame)
        f_end   = int(b.start_frame)
        if f_end - f_start < 3: continue

        dt = (f_end - f_start) / args.fps
        if dt < MIN_FLIGHT_S: continue

        # Bounding positions from smoothed 2D
        if f_start not in frame_to_i or f_end not in frame_to_i: continue
        i0, i1 = frame_to_i[f_start], frame_to_i[f_end]
        x0, y0 = x[i0], y[i0]
        x1, y1 = x[i1], y[i1]
        d = np.hypot(x1 - x0, y1 - y0)
        speed_2d = d / dt

        is_shot = bool(a.is_shooting) if pd.notna(a.is_shooting) else False
        # Aerial: only annotated shots. Very long, very fast, is-onetouch chips also.
        is_ot   = bool(a.is_onetouch) if pd.notna(a.is_onetouch) else False
        aerial = is_shot or (is_ot and speed_2d >= 20.0 and dt >= 0.5)
        if not aerial:
            continue

        # Choose vz0
        # Ballistic condition: z(dt)=BALL_R  =>  vz0 = 0.5 * g * dt
        vz0 = 0.5 * G * dt
        if is_shot:
            vz0 = min(vz0 * 1.6, MAX_VZ0)   # shots ride higher
        else:
            vz0 = min(vz0, MAX_VZ0 * 0.6)   # chip passes stay moderate

        # Interpolate x,y linearly between the two touches; apply parabola z
        m = (frames > f_start) & (frames < f_end)
        f_local = frames[m]
        T = f_end - f_start
        u = (f_local - f_start) / T
        # local time for physics = u * dt
        tl = u * dt
        z_local = BALL_R + vz0 * tl - 0.5 * G * tl * tl
        # If any sample goes below BALL_R (would happen if vz0 * tl < 0.5 g tl^2), clamp
        z_local = np.maximum(z_local, BALL_R)
        # Linear x,y between the two anchor points
        x_local = x0 + (x1 - x0) * u
        y_local = y0 + (y1 - y0) * u

        z[m]  = z_local
        x[m]  = x_local
        y[m]  = y_local
        in_flight[m] = True

    out = pd.DataFrame({
        'frame': ball.frame.astype(np.int32),
        't_s':   ball.t_s.astype(np.float32),
        'x_m':   x.astype(np.float32),
        'y_m':   y.astype(np.float32),
        'z_m':   z.astype(np.float32),
        'in_flight': in_flight,
    })
    os.makedirs('Reconstruction/tracks', exist_ok=True)
    outp = f'Reconstruction/tracks/{M}_{Q}_ball.parquet'
    out.to_parquet(outp, index=False)
    print(f'wrote {outp}   rows={len(out)}  in_flight={int(in_flight.sum())}  z_max={z.max():.2f} m  z_p95={np.percentile(z,95):.2f}')

if __name__ == '__main__':
    main()
