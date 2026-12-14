"""
Render a 2D top-down preview MP4 of a reconstructed quarter, from the exported
tracks. Draws a synthetic court + player dots (team-colored, numbered) + ball
(size scaled by z_m) + a HUD showing current event/possession/status.
This is the same data UE will consume; if the preview looks right, UE will too.
"""
import os, json, argparse, subprocess, tempfile, numpy as np, pandas as pd, cv2, glob

def m2px(xm, ym, ppm, xrng, yrng):
    u = int(round((xm - xrng[0]) * ppm))
    v = int(round((yrng[1] - ym) * ppm))
    return u, v

def load_export(root):
    court = json.load(open(f'{root}/court.json'))
    teams = json.load(open(f'{root}/teams.json'))
    meta  = json.load(open(f'{root}/meta.json'))
    ball  = pd.read_csv(f'{root}/ball.csv')
    events= pd.read_csv(f'{root}/events.csv')
    players = {}
    for p in sorted(glob.glob(f'{root}/players/*.csv')):
        j = os.path.basename(p).replace('.csv','')
        players[j] = pd.read_csv(p).set_index('frame')
    return court, teams, meta, ball, events, players

def draw_court(canvas, court, ppm, xrng, yrng):
    grass = (35, 96, 43)
    canvas[:] = grass
    L = court['size_m'][0]; Wc = court['size_m'][1]
    W = int(round((xrng[1]-xrng[0])*ppm)); H = int(round((yrng[1]-yrng[0])*ppm))
    white = (240,240,240); lw = 2
    for a,b in [((xrng[0],yrng[0]),(xrng[1],yrng[0])),
                ((xrng[0],yrng[1]),(xrng[1],yrng[1])),
                ((xrng[0],yrng[0]),(xrng[0],yrng[1])),
                ((xrng[1],yrng[0]),(xrng[1],yrng[1])),
                ((0, yrng[0]),(0, yrng[1]))]:
        cv2.line(canvas, m2px(*a,ppm,xrng,yrng), m2px(*b,ppm,xrng,yrng), white, lw)
    cv2.circle(canvas, m2px(0,0,ppm,xrng,yrng), int(round(3.0*ppm)), white, lw)
    # Penalty arcs (radius 6 m centred at goal-line midpoints)
    for gx in (xrng[0], xrng[1]):
        cx, cy = m2px(gx, 0, ppm, xrng, yrng)
        cv2.ellipse(canvas, (cx,cy), (int(6*ppm),int(6*ppm)), 0,
                    -90 if gx>0 else 90, 90 if gx>0 else 270, white, lw)
    # Goal markers
    for gx in (xrng[0], xrng[1]):
        p1 = m2px(gx, -1.5, ppm, xrng, yrng); p2 = m2px(gx, 1.5, ppm, xrng, yrng)
        cv2.line(canvas, p1, p2, (255,235,120), 4)

def active_events(events, frame):
    m = (events.start_frame <= frame) & (events.end_frame >= frame)
    return events[m]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--ppm', type=int, default=40)
    ap.add_argument('--start_s', type=float, default=0.0)
    ap.add_argument('--dur_s', type=float, default=60.0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    root = f'Reconstruction/export/{args.match}_{args.quarter}'
    court, teams, meta, ball, events, players = load_export(root)
    xrng = court['x_m']; yrng = court['y_m']
    ppm = args.ppm
    W = int(round((xrng[1]-xrng[0])*ppm))
    H = int(round((yrng[1]-yrng[0])*ppm))
    HUD_H = 80
    total_H = H + HUD_H
    F0 = meta['frame_range'][0]
    f_start = F0 + int(round(args.start_s * args.fps))
    f_end   = min(meta['frame_range'][1], f_start + int(round(args.dur_s * args.fps)))
    print(f'render frames {f_start}..{f_end}  canvas {W}x{total_H}  {ppm} px/m')

    ball_by_f = ball.set_index('frame')

    tmpdir = tempfile.mkdtemp(prefix='reco_prev_')
    out_mp4 = args.out or f'Reconstruction/qa/{args.match}_{args.quarter}_preview_{int(args.start_s)}s.mp4'
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (W, total_H))

    canvas0 = np.zeros((H, W, 3), dtype=np.uint8)
    draw_court(canvas0, court, ppm, xrng, yrng)

    for f in range(f_start, f_end+1):
        canvas = canvas0.copy()
        # Players
        for j, df in players.items():
            if f not in df.index: continue
            row = df.loc[f]
            team = j[0]; num = j[1:]
            col_bgr = tuple(int(c) for c in teams[team]['primary'][::-1])
            u,v = m2px(float(row.x_m), float(row.y_m), ppm, xrng, yrng)
            cv2.circle(canvas, (u,v), 14, col_bgr, -1)
            cv2.circle(canvas, (u,v), 14, (20,20,20), 2)
            # heading
            yaw = float(row.yaw_deg)
            hx = int(u + 20*np.cos(np.deg2rad(yaw)))
            hy = int(v - 20*np.sin(np.deg2rad(yaw)))
            cv2.line(canvas, (u,v), (hx,hy), col_bgr, 3)
            cv2.putText(canvas, num, (u-6, v+5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        tuple(int(c) for c in teams[team]['secondary'][::-1]), 2)
        # Ball
        if f in ball_by_f.index:
            bx = ball_by_f.loc[f]
            u,v = m2px(float(bx.x_m), float(bx.y_m), ppm, xrng, yrng)
            r_ball = 6 + int(4 * float(bx.z_m))     # inflate a bit when in air
            cv2.circle(canvas, (u,v), r_ball, (60, 200, 255), -1)
            cv2.circle(canvas, (u,v), r_ball, (20,20,20), 2)
            if bool(bx.in_flight):
                cv2.circle(canvas, (u,v), r_ball+4, (255,255,255), 1)
        # Combine with HUD
        frame = np.zeros((total_H, W, 3), dtype=np.uint8)
        frame[:H] = canvas
        frame[H:] = (30,30,30)
        t_s = (f - F0)/args.fps
        cv2.putText(frame, f'{args.match} {args.quarter}   f={f}   t={t_s:6.2f}s',
                    (10, H+28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230,230,230), 2)
        ae = active_events(events, f)
        lines = []
        for _, e in ae.iterrows():
            lines.append(f'{e.kind}: {e.label} [{e.player}]')
        text = '  |  '.join(lines[:3])
        cv2.putText(frame, text[:200], (10, H+58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,220,255), 1)
        writer.write(frame)
    writer.release()
    print(f'wrote {out_mp4}')

if __name__ == '__main__':
    main()
