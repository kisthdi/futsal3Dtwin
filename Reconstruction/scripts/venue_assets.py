"""Venue rebuilt as assets (from the Opus inventory, Reconstruction/venue/<M>/assets_opus.json, and the
measured board line): boards on all four sides, the far booth row with its striped awning and beam, the
ADC-MART banner, fence poles + see-through net panels with a top rail, floodlight housings, and the
objects behind the ends. Every textured face is projected from the background plate through the
calibrated fisheye (so it carries the real advertising, stripes, banner); the rest are plain colours.
The photo walls are pushed back to become a distant backdrop (venue_projection.py --far_offset 4
--end_offset 2.5 --wall_h 12).
Writes Reconstruction/venue/<M>/assets/{*.png, assets.json} (court metres; UE side: build_venue_assets.py).
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, argparse, numpy as np, cv2

PROJ = PROJECT_ROOT
sys.path.insert(0, f'{PROJ}/M5'); sys.path.insert(0, os.path.dirname(__file__))
import head_direction as hd
from venue_projection import sample_surface

PPM = 60
BOARD_H, FENCE_H, NET_OFF = 1.05, 5.0, 0.25
BOOTH_D, BOOTH_H, BOOTH_X1 = 1.5, 2.4, 4.4
AWN_LO, AWN_HI = (0.6, 2.3), (1.4, 3.3)        # (depth behind boards, z) of the awning's front and back edges
BANNER = dict(x=(4.0, 13.7), d=0.5, z=(BOARD_H, 3.55))
GAP = 0.03                                     # m between a textured face and the box behind it
OCC_MARGIN = 0.3                               # m above the board top: calibration error + board frame
DARK, POLE = (0.03, 0.035, 0.04), (0.02, 0.02, 0.02)


def quad_texture(C, P, p0, u, v, name, od, ppm=PPM, behind_far_board=None):
    """textured quad: corner p0 (bottom-left, court m), u = along (left->right seen from the court), v = up.
    behind_far_board = Y1: texels the camera sees only THROUGH the far boards (the ray crosses y = Y1 below
    BOARD_H) would carry the boards a second time; they are filled with the lowest clean texel above them."""
    p0, u, v = map(np.asarray, (p0, u, v))
    w, h = max(2, int(np.linalg.norm(u) * ppm)), max(2, int(np.linalg.norm(v) * ppm))
    S, T = np.meshgrid(np.linspace(0, 1, w), np.linspace(1, 0, h))            # row 0 = top
    pts = p0[None, None] + S[..., None] * u[None, None] + T[..., None] * v[None, None]
    tex = sample_surface(C, P, pts)
    if behind_far_board is not None:
        cam = -C[2].T @ C[3]                                                  # camera centre, court metres
        s = (behind_far_board - cam[1]) / (pts[..., 1] - cam[1])
        occ = (s > 0) & (s < 1) & (cam[2] + s * (pts[..., 2] - cam[2]) < BOARD_H + OCC_MARGIN)
        for c in range(w):
            rows = np.where(~occ[:, c])[0]
            if len(rows) and occ[:, c].any():
                last = rows.max(); tex[last + 1:, c] = np.median(tex[max(0, last - 6):last + 1, c], 0)   # continue the facade down
        print(f'  {name}: {occ.mean():.0%} occluded by the boards -> filled')
    cv2.imwrite(f'{od}/{name}.png', tex)
    return dict(name=name, shape='quad', p0=p0.tolist(), u=u.tolist(), v=v.tolist(), tex=f'{name}.png', seen=float((tex[..., 3] > 0).mean()))


def box(name, lo, hi, color, emissive=0.0):
    return dict(name=name, shape='box', lo=list(lo), hi=list(hi), color=list(color), emissive=emissive)


def cyl(name, x, y, z0, z1, r, color):
    return dict(name=name, shape='cyl', x=x, y=y, z0=z0, z1=z1, r=r, color=list(color))


def net(name, p0, u, v, cell=0.08, color=(0.02, 0.02, 0.02), opacity=0.55):
    return dict(name=name, shape='net', p0=list(p0), u=list(u), v=list(v), cell=cell, color=list(color), opacity=opacity)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE'); a = ap.parse_args(); M = a.match
    vd = f'{PROJ}/Reconstruction/venue/{M}'; od = f'{vd}/assets'; os.makedirs(od, exist_ok=True)
    C = hd.calib(M); P = cv2.imread(f'{vd}/plate.png')
    b = json.load(open(f'{vd}/venue.json'))['board']; X0, X1, Y0, Y1 = b['x0'], b['x1'], b['y0'], b['y1']
    A = []
    # boards: textured front faces (seen from the court) + thin dark bodies
    A.append(quad_texture(C, P, (X0, Y1, 0), (X1 - X0, 0, 0), (0, 0, BOARD_H), 'board_far', od))
    A.append(quad_texture(C, P, (X0, Y0, 0), (0, Y1 - Y0, 0), (0, 0, BOARD_H), 'board_left', od))
    A.append(quad_texture(C, P, (X1, Y1, 0), (0, Y0 - Y1, 0), (0, 0, BOARD_H), 'board_right', od))
    # bodies sit GAP behind the textured faces: coplanar faces z-fight (the boards flicker grey <-> photo)
    A += [box('board_far_body', (X0, Y1 + GAP, 0), (X1, Y1 + 0.06, BOARD_H), DARK),
          box('board_left_body', (X0 - 0.06, Y0, 0), (X0 - GAP, Y1, BOARD_H), DARK),
          box('board_right_body', (X1 + GAP, Y0, 0), (X1 + 0.06, Y1, BOARD_H), DARK),
          box('board_near', (X0, Y0 - 0.06, 0), (X1, Y0, BOARD_H), (0.03, 0.06, 0.07))]      # near side: unseen, dark with teal
    # far booth row: front facade (projected), dark roof slab, striped awning (projected), beam
    bx1 = min(BOOTH_X1, X1)
    A.append(quad_texture(C, P, (X0, Y1 + BOOTH_D, 0), (bx1 - X0, 0, 0), (0, 0, BOOTH_H), 'booth_front', od, behind_far_board=Y1))
    A.append(box('booth_block', (X0, Y1 + BOOTH_D + GAP, 0), (bx1, Y1 + BOOTH_D + 2.0, BOOTH_H), DARK))
    lo = np.array([X0, Y1 + AWN_LO[0], AWN_LO[1]]); hi = np.array([X0, Y1 + AWN_HI[0], AWN_HI[1]])
    A.append(quad_texture(C, P, lo, (bx1 - X0, 0, 0), hi - lo, 'awning', od))
    A.append(box('beam_far', (X0, Y1 + 1.5, 3.5), (X1, Y1 + 1.7, 3.7), POLE))
    # banner
    A.append(quad_texture(C, P, (BANNER['x'][0], Y1 + BANNER['d'], BANNER['z'][0]), (BANNER['x'][1] - BANNER['x'][0], 0, 0),
                          (0, 0, BANNER['z'][1] - BANNER['z'][0]), 'banner_adcmart', od, behind_far_board=Y1))
    # fence: poles, net panels (see-through), top rail; near side left open (camera side)
    yf, xl, xr = Y1 + NET_OFF, X0 - NET_OFF, X1 + NET_OFF
    for k, x in enumerate([xl, -12.2, -6.05, 0.05, 6.1, 12.3, xr]): A.append(cyl(f'pole_far_{k}', x, yf, 0, FENCE_H, 0.06, POLE))
    for side, x in (('left', xl), ('right', xr)):
        for k, y in enumerate(np.arange(Y0, Y1 + 0.01, 3.4)): A.append(cyl(f'pole_{side}_{k}', x, float(y), 0, FENCE_H, 0.05, POLE))
    A.append(net('net_far', (xl, yf, BOARD_H), (xr - xl, 0, 0), (0, 0, FENCE_H - BOARD_H)))
    A.append(net('net_left', (xl, Y0, BOARD_H), (0, yf - Y0, 0), (0, 0, FENCE_H - BOARD_H)))
    A.append(net('net_right', (xr, yf, BOARD_H), (0, Y0 - yf, 0), (0, 0, FENCE_H - BOARD_H)))
    # top rails (a 5 m beam) are left out: orbit / follow cameras swing outside the fence and the rail cuts the frame
    if False: A += [box('rail_far', (xl, yf - 0.05, FENCE_H - 0.1), (xr, yf + 0.05, FENCE_H), POLE),
          box('rail_left', (xl - 0.05, Y0, FENCE_H - 0.1), (xl + 0.05, yf, FENCE_H), POLE),
          box('rail_right', (xr - 0.05, Y0, FENCE_H - 0.1), (xr + 0.05, yf, FENCE_H), POLE)]
    # floodlights (far corners, ~6.5 m): glowing housings
    for s, x in (('L', -14.1), ('R', 14.1)):
        A.append(box(f'flood_{s}', (x - 0.35, 7.85, 6.3), (x + 0.35, 8.15, 6.7), (1.0, 0.97, 0.9), emissive=25.0))
        A.append(cyl(f'flood_pole_{s}', x, 8.2, 0, 6.3, 0.08, POLE))
    # behind the ends
    A += [box('bench_orange', (X0 - 1.6, -6.6, 0), (X0 - 0.3, -2.1, 1.75), (0.85, 0.32, 0.08)),
          box('box_blue', (X1 + 0.4, -5.7, 0), (X1 + 1.6, -4.1, 1.5), (0.22, 0.3, 0.4)),
          box('hedge_right', (X1 + 0.3, -2.0, 0), (X1 + 0.9, Y1, 1.3), (0.08, 0.2, 0.06))]
    json.dump(dict(match=M, board=b, assets=A), open(f'{od}/assets.json', 'w'), indent=1)
    print(f'{len(A)} assets ->', od)
    for x in A:
        if x['shape'] == 'quad': print(f"  {x['name']}: {x['seen']:.0%} seen")


if __name__ == '__main__':
    main()
