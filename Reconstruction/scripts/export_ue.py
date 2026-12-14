"""
Package a quarter's tracks + events into an export folder for Unreal Engine.
UE DataTable-friendly CSVs, one per player and one for the ball.
All units are meters, right-handed, court centered at origin, X = long axis, Y = short axis.
The UE side will convert to UE's cm+left-handed at import time (100x + Y flip).
"""
import os, json, argparse, pandas as pd, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    courts = json.load(open('Reconstruction/configs/courts.json'))
    ci = courts[M]

    players = pd.read_parquet(f'Reconstruction/tracks/{M}_{Q}_players.parquet')
    ball    = pd.read_parquet(f'Reconstruction/tracks/{M}_{Q}_ball.parquet')
    status  = pd.read_csv     (f'Reconstruction/tables/{M}_{Q}/status.csv')
    poss    = pd.read_csv     (f'Reconstruction/tables/{M}_{Q}/possession.csv')

    F0 = int(min(players.frame.min(), ball.frame.min()))
    F1 = int(max(players.frame.max(), ball.frame.max()))
    dur = (F1 - F0 + 1) / args.fps

    outroot = f'Reconstruction/export/{M}_{Q}'
    os.makedirs(f'{outroot}/players', exist_ok=True)

    for jersey, g in players.groupby('jersey'):
        g = g.sort_values('frame')[['frame','t_s','x_m','y_m','yaw_deg','speed']].copy()
        # Rebase t_s to 0 at quarter start
        g['t_s'] = (g['frame'] - F0) / args.fps
        g.to_csv(f'{outroot}/players/{jersey}.csv', index=False, float_format='%.4f')

    b = ball.sort_values('frame')[['frame','t_s','x_m','y_m','z_m','in_flight']].copy()
    b['t_s'] = (b['frame'] - F0) / args.fps
    b.to_csv(f'{outroot}/ball.csv', index=False, float_format='%.4f')

    # Events: normalize both status + possession into a single events file
    ev = []
    for _, r in status.iterrows():
        ev.append({
            'kind':'status',
            'start_frame': int(r.start_frame), 'end_frame': int(r.end_frame),
            'start_t_s': (int(r.start_frame)-F0)/args.fps,
            'end_t_s':   (int(r.end_frame)  -F0)/args.fps,
            'label': str(r.status),
            'sub':   str(r.in_play_type) if pd.notna(r.in_play_type) else '',
            'player': str(r.in_play_player) if pd.notna(r.in_play_player) else '',
        })
    for _, r in poss.iterrows():
        ev.append({
            'kind':'possession',
            'start_frame': int(r.start_frame), 'end_frame': int(r.end_frame),
            'start_t_s': (int(r.start_frame)-F0)/args.fps,
            'end_t_s':   (int(r.end_frame)  -F0)/args.fps,
            'label': 'shot' if bool(r.is_shooting) else ('block' if bool(r.is_block) else ('onetouch' if bool(r.is_onetouch) else 'possession')),
            'sub':   '',
            'player': str(r.owner_player) if pd.notna(r.owner_player) else '',
        })
    events = pd.DataFrame(ev).sort_values(['start_frame','end_frame']).reset_index(drop=True)
    events.to_csv(f'{outroot}/events.csv', index=False, float_format='%.3f')

    # Court definition (UE will build the plane and line decal from this)
    court = {
        'match': M,
        'court_id': ci['court_id'],
        'camera_class': ci['cam'],
        'size_m':  ci['size_m'],
        'x_m': ci['x_m'], 'y_m': ci['y_m'],
        'origin': 'center',
        'axes': {'X':'long', 'Y':'short', 'Z':'up'},
        'markings': {
            'outer_rect': True,
            'halfway_line_x_m': 0.0,
            'center_circle_radius_m': 3.0,
            'penalty_arc_radius_m': 6.0,
            'goal_line_offset_m': ci['size_m'][0]/2,   # long-axis half length
        }
    }
    json.dump(court, open(f'{outroot}/court.json','w'), indent=2)

    # Team colors (R = red, B = blue, Y = yellow); numbers 1..5
    teams = {
        'R': {'primary':[220, 40, 40],  'secondary':[255,255,255]},
        'B': {'primary':[ 40, 90,220],  'secondary':[255,255,255]},
        'Y': {'primary':[240,215, 60],  'secondary':[ 30, 30, 30]},
    }
    json.dump(teams, open(f'{outroot}/teams.json','w'), indent=2)

    meta = {
        'match': M, 'quarter': Q, 'fps': args.fps,
        'frame_range': [F0, F1],
        'duration_s': dur,
        'players_present': sorted(players.jersey.unique().tolist()),
        'units': 'meters', 'origin': 'center of court',
        'axes': 'X=long, Y=short, Z=up',
        'ue_convention_note': 'UE side scales by 100 and flips Y for left-handed cm.',
        'files': {
            'players_dir': 'players/*.csv',
            'ball': 'ball.csv',
            'events': 'events.csv',
            'court': 'court.json',
            'teams': 'teams.json',
        }
    }
    json.dump(meta, open(f'{outroot}/meta.json','w'), indent=2)
    print(f'== exported {outroot}')
    print(f'  players/*.csv  ({len(players.jersey.unique())} files)')
    print(f'  ball.csv       ({len(b)} rows)')
    print(f'  events.csv     ({len(events)} rows)  status+possession combined')
    print(f'  court.json  teams.json  meta.json')
    print(f'  quarter duration {dur:.1f} s   frames [{F0}..{F1}]')

if __name__ == '__main__':
    main()
