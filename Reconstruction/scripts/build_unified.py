"""
Build a unified per-quarter table set from OLD Position (already in meters,
per-jersey) + OLD Status/Possession events + C03 dense state.

Outputs to Reconstruction/tables/<match>_<quarter>/:
  players.parquet    (frame, t_s, jersey, team, x_m, y_m, foot_x, foot_y, tid)
  ball.parquet       (frame, t_s, x_m, y_m, foot_x, foot_y, is_interp)
  status.csv         (start_frame, end_frame, status, in_play_type, in_play_player)
  possession.csv     (start_frame, end_frame, owner_player, is_onetouch, is_shooting, is_block)
  state.parquet      (frame, inplay, state, evt, ipoop, poss, owner, touch_start, touch_end, ...)
  meta.json
"""
import os, json, glob, argparse, pandas as pd, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    pos_dir = f'Reconstruction/cache/{M}_{Q}_old_position'
    lab_dir = f'Reconstruction/cache/{M}_{Q}_old_labels'
    dense_pq = f'Reconstruction/cache/{M}_{Q}_c03_dense.parquet'

    # Players
    frames = []
    for f in sorted(glob.glob(os.path.join(pos_dir, 'position_analysis_result_*.csv'))):
        base = os.path.basename(f).replace('position_analysis_result_','').replace('.csv','')
        if base == 'BALL': continue
        df = pd.read_csv(f)
        df['jersey'] = base
        df['team']   = base[0]           # R / B / Y
        df['number'] = int(base[1:])
        df = df.rename(columns={
            'framenum':'frame',
            'unix_timestamp':'t_s',
            'x_position':'x_m',
            'y_position':'y_m',
        })
        frames.append(df[['frame','t_s','jersey','team','number',
                          'x_m','y_m','foot_x','foot_y','cx','cy','tid']])
    players = pd.concat(frames, ignore_index=True).sort_values(['frame','jersey']).reset_index(drop=True)

    # Ball
    ball_csv = os.path.join(pos_dir, 'position_analysis_result_BALL.csv')
    ball = pd.read_csv(ball_csv).rename(columns={
        'framenum':'frame','unix_timestamp':'t_s',
        'x_position':'x_m','y_position':'y_m','is_interpolated':'is_interp'
    })[['frame','t_s','x_m','y_m','foot_x','foot_y','cx','cy','is_interp']]

    # Status / possession
    status = pd.read_csv(glob.glob(os.path.join(lab_dir, '*_status.csv'))[0]).rename(columns={'참고':'note'})
    poss   = pd.read_csv(glob.glob(os.path.join(lab_dir, '*_possession.csv'))[0]).rename(columns={'참고':'note'})
    # Clip status/poss to this quarter frame range
    F0, F1 = int(players.frame.min()), int(players.frame.max())
    status = status[(status.end_frame >= F0) & (status.start_frame <= F1)].reset_index(drop=True)
    poss   = poss  [(poss.end_frame   >= F0) & (poss.start_frame   <= F1)].reset_index(drop=True)

    # Dense state
    state = pd.read_parquet(dense_pq)
    state = state[(state.frame >= F0) & (state.frame <= F1)].reset_index(drop=True)

    # Identity map: tid -> jersey (per-track majority)
    id_map = (players.groupby('tid')['jersey']
              .agg(lambda s: s.value_counts().index[0])
              .to_dict())

    outdir = f'Reconstruction/tables/{M}_{Q}'
    os.makedirs(outdir, exist_ok=True)
    players.to_parquet(f'{outdir}/players.parquet', index=False)
    ball.to_parquet   (f'{outdir}/ball.parquet',    index=False)
    state.to_parquet  (f'{outdir}/state.parquet',   index=False)
    status.to_csv     (f'{outdir}/status.csv',      index=False)
    poss.to_csv       (f'{outdir}/possession.csv',  index=False)
    json.dump({
        'match': M, 'quarter': Q, 'fps': args.fps,
        'frame_range': [F0, F1],
        'duration_s': (F1 - F0 + 1)/args.fps,
        'players_present': sorted(players.jersey.unique().tolist()),
        'n_touches': int(len(poss)),
        'n_status_spans': int(len(status)),
        'identity_map_tid_to_jersey': {int(k):v for k,v in id_map.items()},
    }, open(f'{outdir}/meta.json','w'), indent=2)

    print('== unified tables written to', outdir)
    print(f'   players.parquet   rows={len(players):>7}   jerseys={sorted(players.jersey.unique().tolist())}')
    print(f'   ball.parquet      rows={len(ball):>7}   frames=[{int(ball.frame.min())},{int(ball.frame.max())}]')
    print(f'   state.parquet     rows={len(state):>7}')
    print(f'   status.csv        rows={len(status):>7}')
    print(f'   possession.csv    rows={len(poss):>7}')
    print(f'   quarter duration  {(F1-F0+1)/args.fps:.1f} s  [{F0}..{F1}]')

if __name__ == '__main__':
    main()
