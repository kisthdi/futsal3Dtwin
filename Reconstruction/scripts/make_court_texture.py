"""
Generate a painted-line texture for the futsal court (transparent PNG),
sized to a specific match's exact court dimensions.

Coordinate system: origin at center. X = long axis (left-right). Y = short axis.
Output resolution: `px_per_m` px per world metre (default 100).
Alpha channel is 0 for turf, 255 for painted line.
"""
import os, json, argparse, numpy as np
from PIL import Image, ImageDraw

def m_to_px(x_m, y_m, ppm, W_px, H_px):
    u = int(round(W_px/2 + x_m * ppm))
    v = int(round(H_px/2 - y_m * ppm))
    return u, v

def draw_court(court, ppm, line_w_m=0.08):
    L, Wc = court['size_m']
    x0, x1 = court['x_m']; y0, y1 = court['y_m']
    W_px = int(round((x1-x0) * ppm))
    H_px = int(round((y1-y0) * ppm))
    lw = max(2, int(round(line_w_m * ppm)))
    img = Image.new('RGBA', (W_px, H_px), (0,0,0,0))
    d = ImageDraw.Draw(img)
    white = (255,255,255,255)

    def line(a, b, w=lw):
        d.line([m_to_px(*a, ppm, W_px, H_px),
                m_to_px(*b, ppm, W_px, H_px)], fill=white, width=w)
    def circle(cx, cy, r, w=lw, fill=None):
        c1 = m_to_px(cx - r, cy + r, ppm, W_px, H_px)
        c2 = m_to_px(cx + r, cy - r, ppm, W_px, H_px)
        bbox = [c1[0], c1[1], c2[0], c2[1]]
        if fill is not None:
            d.ellipse(bbox, fill=fill)
        else:
            d.ellipse(bbox, outline=white, width=w)
    def arc(cx, cy, r, start_deg, end_deg, w=lw):
        c1 = m_to_px(cx - r, cy + r, ppm, W_px, H_px)
        c2 = m_to_px(cx + r, cy - r, ppm, W_px, H_px)
        bbox = [c1[0], c1[1], c2[0], c2[1]]
        # PIL angles: 0 = 3-o'clock, clockwise. Convert from math (0 = +X, CCW).
        # Image Y is flipped, so CCW in world = CW in image = PIL default. Angles negated.
        d.arc(bbox, -end_deg, -start_deg, fill=white, width=w)

    # Outer rectangle
    line((x0, y0), (x1, y0))
    line((x0, y1), (x1, y1))
    line((x0, y0), (x0, y1))
    line((x1, y0), (x1, y1))

    # Halfway line
    line((0, y0), (0, y1))

    # Center circle (r=3m) + center spot (r=0.1m fill)
    circle(0, 0, 3.0)
    circle(0, 0, 0.15, fill=white)

    # Penalty arcs (r=6m from each goal line midpoint) — futsal "D"
    # Left goal at (x0, 0), right goal at (x1, 0)
    arc(x0, 0, 6.0, -90.0, 90.0)   # right-facing arc
    arc(x1, 0, 6.0, 90.0, 270.0)   # left-facing arc

    # 6-m penalty mark on both sides
    circle(x0 + 6.0, 0, 0.15, fill=white)
    circle(x1 - 6.0, 0, 0.15, fill=white)

    # 10-m second penalty mark
    circle(x0 + 10.0, 0, 0.12, fill=white)
    circle(x1 - 10.0, 0, 0.12, fill=white)

    # Corner arcs (quarter circles r=0.25 m)
    for cx, cy, s, e in [(x0, y0, 0, 90), (x0, y1, 270, 360), (x1, y0, 90, 180), (x1, y1, 180, 270)]:
        arc(cx, cy, 0.25, s, e)

    return img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--ppm', type=int, default=100)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    courts = json.load(open('Reconstruction/configs/courts.json'))
    court = courts[args.match]
    img = draw_court(court, args.ppm)
    out = args.out or f'Reconstruction/qa/{args.match}_court_lines.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out)
    print(f'wrote {out}   {img.size[0]}x{img.size[1]} px  ({args.ppm} px/m)  court {court["size_m"]}')

if __name__ == '__main__':
    main()
