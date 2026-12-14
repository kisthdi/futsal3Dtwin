"""Per-player Ch38 textures from the Opus appearance catalogue (players/appearance.json):
bib over the player's own shirt, their shorts, socks, shoes and skin tone.

Each region of Ch38's 1001 texture (Reconstruction/scripts/ch38_uv_labels.py) is recoloured to the
target colour times Ch38's own shading (luminance relative to the region median), so folds and seams
survive. On the torso the shading is blurred first, which removes Ch38's printed "7" and crest; the bib
number is then painted on the back and the chest. Alpha is 0 everywhere, so M_Ch38_Team with
UseAlphaMask=1 shows the texture as is.
Writes Reconstruction/venue/<M>/players/T_<J>.png (2048^2)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, json, argparse, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

PROJ = PROJECT_ROOT
S = 2048
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
# UV boxes (fractions of the texture) of the torso panels, from the label preview
BACK = (0.40, 0.62, 0.66, 0.99)     # x0, y0, x1, y1: lower-middle panel carries Ch38's back number
FRONT = (0.02, 0.15, 0.30, 0.53)    # upper-left panel with the chest crest
REGION = dict(torso=1, sleeve=2, shorts=3, socks=4, shoes=5, skin=6, lower_sleeve=7)


def hex2bgr(h):
    h = h.lstrip('#'); return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], float)


def recolor(base, lab, code, color, blur=0, lo=0.55, hi=1.35):
    m = lab == code
    if not m.any(): return
    L = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(float)
    if blur: L = cv2.GaussianBlur(L, (0, 0), blur)
    shade = np.clip(L / (np.median(L[m]) + 1e-6), lo, hi)
    out = np.clip(color[None, None, :] * shade[..., None], 0, 255)
    base[m] = out[m].astype(np.uint8)


def number(img, lab, txt, box, height_frac, color):
    x0, y0, x1, y1 = [int(v * S) for v in box]
    panel = lab[y0:y1, x0:x1] == 1
    ys, xs = np.where(panel)
    if not len(xs): return
    cx, cy = xs.mean() + x0, ys.min() + y0 + (ys.max() - ys.min()) * 0.42
    size = int((y1 - y0) * height_frac)
    pil = Image.fromarray(img[..., ::-1]); d = ImageDraw.Draw(pil)
    f = ImageFont.truetype(FONT, size)
    w = d.textlength(txt, font=f)
    d.text((cx - w / 2, cy - size * 0.62), txt, font=f, fill=tuple(int(c) for c in color[::-1]))
    img[:] = np.array(pil)[..., ::-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE')
    a = ap.parse_args()
    od = f'{PROJ}/Reconstruction/venue/{a.match}/players'
    A = json.load(open(f'{od}/appearance.json'))
    base0 = cv2.resize(cv2.imread(f'{PROJ}/Ch38_nonPBR.fbm/Ch38_1001_Diffuse.png'), (S, S), interpolation=cv2.INTER_AREA)
    lab = cv2.resize(np.load(f'{PROJ}/Reconstruction/cache/kit/uv_labels_1001.npy'), (S, S), interpolation=cv2.INTER_NEAREST)
    for j, p in A.items():
        img = base0.copy()
        recolor(img, lab, REGION['torso'], hex2bgr(p['bib']), blur=14, lo=0.75, hi=1.15)
        recolor(img, lab, REGION['sleeve'], hex2bgr(p['undershirt']))
        if p.get('sleeves') == 'long': recolor(img, lab, REGION['lower_sleeve'], hex2bgr(p['undershirt']))
        else: recolor(img, lab, REGION['lower_sleeve'], hex2bgr(p['skin']) * 0.95, blur=20, lo=0.8, hi=1.15)   # bare forearm
        recolor(img, lab, REGION['shorts'], hex2bgr(p['shorts']))
        socks = p['socks'] if p['socks'].startswith('#') else p['shorts']        # hidden under track pants
        recolor(img, lab, REGION['socks'], hex2bgr(socks))
        recolor(img, lab, REGION['shoes'], hex2bgr(p['shoes']), lo=0.35, hi=1.4)
        skin_ref = np.median(base0[lab == REGION['skin']].reshape(-1, 3), axis=0)
        m = lab == REGION['skin']                                   # skin: per-channel gain keeps face detail
        img[m] = np.clip(base0[m] * (hex2bgr(p['skin']) / (skin_ref + 1e-6)), 0, 255).astype(np.uint8)
        n = j[1:]
        number(img, lab, n, BACK, 0.42, hex2bgr(p['number']))
        number(img, lab, n, FRONT, 0.2, hex2bgr(p['number']))
        cv2.imwrite(f'{od}/T_{j}.png', np.dstack([img, np.zeros((S, S), np.uint8)]))
        print(j, 'ok')
    prev = [cv2.resize(cv2.imread(f'{od}/T_{j}.png'), (400, 400)) for j in A]
    cv2.imwrite(f'{od}/kits_preview.jpg', np.vstack([np.hstack(prev[:5]), np.hstack(prev[5:])]))


if __name__ == '__main__':
    main()
