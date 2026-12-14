"""Extract 664481WE per-player + ball CSVs of one quarter (argv[1], default Q01) from the OLD zip into a cache."""
import zipfile, os, sys, json, pandas as pd
paths = json.load(open('Reconstruction/configs/paths.json'))
MATCH = os.environ.get('MATCH', '664481WE'); Q = sys.argv[1] if len(sys.argv) > 1 else 'Q01'   # env MATCH selects the match
cache_dir = f'Reconstruction/cache/{MATCH}_{Q}_old_position'
os.makedirs(cache_dir, exist_ok=True)
zpath = os.environ.get('POSITION_ZIP', paths['old_position_zip'])   # env POSITION_ZIP: another position zip
prefix = f'position_data_1-9Q/{MATCH}_{Q}/'
with zipfile.ZipFile(zpath) as z:
    members = [n for n in z.namelist() if n.startswith(prefix) and n.endswith('.csv')]
    for m in members:
        with z.open(m) as fp:
            df = pd.read_csv(fp)
        out = os.path.join(cache_dir, os.path.basename(m))
        df.to_csv(out, index=False)
        print(f'{os.path.basename(m):40s}  rows={len(df):>6}  frames=[{df.framenum.min()},{df.framenum.max()}]')
print('cached to', cache_dir)
