"""Review tool server: serves Reconstruction/review/ and records labels to labels.jsonl (append-only; the latest
label per sample wins, so answers can be changed). A head-direction 'wrong' with a tap: the tapped crop pixel is
mapped back to the video frame, lifted to the 1.55 m head plane, and turned into the true yaw and our error.
Run: python3 Reconstruction/review/server.py   ->  http://<this computer>:8766/
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, time, http.server, socketserver, numpy as np, cv2
PROJ = PROJECT_ROOT
sys.path.insert(0, f'{PROJ}/M5')
import head_direction as hd
HERE = os.path.dirname(os.path.abspath(__file__)); LAB = f'{HERE}/labels.jsonl'
SAMPLES = {s['id']: s for k in ('head', 'killer') for s in json.load(open(f'{HERE}/samples.json'))[k]}
SCAN = json.load(open(f'{HERE}/scan_samples.json')) if os.path.exists(f'{HERE}/scan_samples.json') else []   # build_scan_review.py
SAMPLES.update({s['id']: s for s in SCAN})
CAL = {}


def true_yaw(s, click):
    """click: [x, y] in the displayed (scaled) crop -> yaw (deg) the player is actually looking."""
    A = np.array(s['aff']); Ainv = cv2.invertAffineTransform(A)
    c = np.array(click, float) / s['scale']; uv = Ainv[:, :2] @ c + Ainv[:, 2]
    C = CAL.setdefault(s['match'], hd.calib(s['match']))
    p = hd.lift(C, [uv], 1.55)[0]; v = p - np.array(s['h3'])
    return float(np.degrees(np.arctan2(v[1], v[0])))


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=HERE, **k)
    def log_message(self, *a): pass
    def _json(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith('/api/scan_samples'):          # blind: no group, receiver or model numbers
            return self._json([dict(id=s['id'], type='scan', video=s['video'], mates=sorted(s['mates'], key=int)) for s in SCAN])
        if self.path.startswith('/api/labels'):
            out = {}
            if os.path.exists(LAB):
                for line in open(LAB): r = json.loads(line); out[r['id']] = r
            return self._json(out)
        return super().do_GET()
    def do_POST(self):
        if not self.path.startswith('/api/label'): return self._json({'error': 'unknown'}, 404)
        r = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        s = SAMPLES.get(r.get('id'))
        if s is None: return self._json({'error': 'unknown sample'}, 400)
        r['ts'] = time.time()
        if s['type'] == 'head' and r.get('click'):
            ty = true_yaw(s, r['click']); r['true_yaw'] = round(ty, 1)
            r['error_deg'] = round(float((ty - s['yaw'] + 180) % 360 - 180), 1)
        with open(LAB, 'a') as fp: fp.write(json.dumps(r) + '\n')
        return self._json(r)


if __name__ == '__main__':
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(('0.0.0.0', 8766), H) as srv:
        print('review tool on http://0.0.0.0:8766/', flush=True); srv.serve_forever()
