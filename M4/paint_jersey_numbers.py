import json, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
G = json.load(open('/tmp/kit/ch38_geom.json'))
uv = np.array(G['Ch38_Shirt']['uv']); xyz = np.array(G['Ch38_Shirt']['xyz'])
B = {k: np.array(v) for k, v in G['bones'].items()}
up = B['Neck'] - B['Hips']; up /= np.linalg.norm(up)
fwd = (B['LeftToeBase'] - B['LeftFoot']) + (B['RightToeBase'] - B['RightFoot'])
fwd -= up * (fwd @ up); fwd /= np.linalg.norm(fwd)
lat = np.cross(up, fwd)
tex0 = cv2.imread('/tmp/kit/diffuse_4k.png'); H, W = tex0.shape[:2]
nrm = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
cen = xyz.mean(1)

def uv_to_3d(p):
    a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]; v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0*v0).sum(1); d01 = (v0*v1).sum(1); d11 = (v1*v1).sum(1); d20 = (v2*v0).sum(1); d21 = (v2*v1).sum(1)
    den = d00*d11 - d01*d01 + 1e-20; w1 = (d11*d20 - d01*d21)/den; w2 = (d00*d21 - d01*d20)/den; w0 = 1 - w1 - w2
    i = np.where((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6))[0]
    return None if len(i) == 0 else w0[i[0]]*xyz[i[0], 0] + w1[i[0]]*xyz[i[0], 1] + w2[i[0]]*xyz[i[0], 2]

def dark_pts(box):  # box in 1024-preview coords (x0, x1, y0, y1)
    S = H / 1024; x0, x1, y0, y1 = [int(v * S) for v in box]
    g = cv2.cvtColor(tex0[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); ys, xs = np.where(g < 110)
    pts = np.stack([(xs + x0 + .5) / W, 1 - (ys + y0 + .5) / H], 1)[::7]
    return np.array([q for q in (uv_to_3d(p) for p in pts) if q is not None]), (x0, x1, y0, y1)

P7, box7 = dark_pts((500, 630, 700, 860))
c_back = P7.mean(0); c_back = c_back - lat * ((c_back - B['Hips']) @ lat)          # centre laterally
Pc, _ = dark_pts((190, 240, 245, 295))                                             # chest crest
crest = Pc.mean(0); crest_lat = (crest - B['Hips']) @ lat
chest_h = (crest - B['Hips']) @ up
# front number: mirror side of crest, same height; project onto the shirt surface later via ray-free plane test
c_front = B['Hips'] + up * chest_h - lat * crest_lat + fwd * 0.12
print(f'crest lateral={crest_lat:.3f} height={chest_h:.3f}; back centre height={(c_back-B["Hips"])@up:.3f}')

def glyph(txt, px=600):
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', px)
    l, t, r, b = f.getbbox(txt); pad = int(px * 0.08)
    im = Image.new('L', (r - l + 2*pad, b - t + 2*pad), 0); d = ImageDraw.Draw(im)
    d.text((pad - l, pad - t), txt, fill=255, font=f, stroke_width=int(px*0.05), stroke_fill=255)
    allm = np.array(im, np.float32) / 255.0
    im2 = Image.new('L', im.size, 0); ImageDraw.Draw(im2).text((pad - l, pad - t), txt, fill=255, font=f)
    return allm, np.array(im2, np.float32) / 255.0

def paint(tex, alpha, txt, centre, side, height_m):
    global G_ALL, G_FILL
    G_ALL, G_FILL = glyph(txt); g = G_ALL; gh, gw = g.shape; scale = gh / height_m; half_w = gw / scale / 2; half_h = height_m / 2
    horiz = -lat if side < 0 else lat       # viewer's right: behind → person's right
    rel = cen - centre
    sel = np.where((np.abs(rel @ horiz) < half_w + .05) & (np.abs(rel @ up) < half_h + .05) &
                   ((nrm @ fwd) * side > 0.2) & ((rel @ fwd) * side > -0.15))[0]
    for i in sel:
        tu = uv[i] * [W, H]; tu[:, 1] = H - tu[:, 1]
        x0, y0 = np.floor(tu.min(0)).astype(int); x1, y1 = np.ceil(tu.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); p = np.stack([xs.ravel() + .5, ys.ravel() + .5], 1)
        a, b, c = tu; v0, v1, v2 = b - a, c - a, p - a
        den = v0[0]*v1[1] - v1[0]*v0[1]
        if abs(den) < 1e-9: continue
        w1 = (v2[:, 0]*v1[1] - v1[0]*v2[:, 1]) / den; w2 = (v0[0]*v2[:, 1] - v2[:, 0]*v0[1]) / den; w0 = 1 - w1 - w2
        ins = (w0 >= -.01) & (w1 >= -.01) & (w2 >= -.01)
        if not ins.any(): continue
        P = w0[ins, None]*xyz[i, 0] + w1[ins, None]*xyz[i, 1] + w2[ins, None]*xyz[i, 2]
        s = (P - centre) @ horiz; t = -((P - centre) @ up)
        gx = (s * scale + gw / 2).astype(int); gy = (t * scale + gh / 2).astype(int)
        ok = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
        px, py = p[ins][ok, 0].astype(int), p[ins][ok, 1].astype(int)
        # bilinear coverage of fill (1.0) and outline+fill (>0) masks
        fx = s[ok] * scale + gw / 2 - .5; fy = t[ok] * scale + gh / 2 - .5
        x0g = np.clip(np.floor(fx).astype(int), 0, gw - 2); y0g = np.clip(np.floor(fy).astype(int), 0, gh - 2)
        ax = np.clip(fx - x0g, 0, 1); ay = np.clip(fy - y0g, 0, 1)
        def bil(img): return (img[y0g, x0g]*(1-ax)*(1-ay) + img[y0g, x0g+1]*ax*(1-ay) + img[y0g+1, x0g]*(1-ax)*ay + img[y0g+1, x0g+1]*ax*ay)
        cov_all = bil(G_ALL); cov_fill = bil(G_FILL)
        keep = (cov_all > 0.01) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        px, py, ca, cf = px[keep], py[keep], cov_all[keep], cov_fill[keep]
        base_c = tex[py, px].astype(np.float32)
        col = base_c * (1 - ca)[:, None] + np.array([25, 25, 28.])[None] * (ca - cf)[:, None] + np.array([248, 248, 248.])[None] * cf[:, None]
        tex[py, px] = np.clip(col, 0, 255).astype(np.uint8)
        alpha[py, px] = np.minimum(alpha[py, px], (255 * (1 - ca)).astype(np.uint8))

# erase the old 7: inpaint its dark pixels inside the back box
x0, x1, y0, y1 = box7
m = np.zeros((H, W), np.uint8)
m[y0:y1, x0:x1] = (cv2.cvtColor(tex0[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 150).astype(np.uint8) * 255
m = cv2.dilate(m, np.ones((9, 9), np.uint8))
sub = cv2.inpaint(tex0[y0-40:y1+40, x0-40:x1+40], m[y0-40:y1+40, x0-40:x1+40], 12, cv2.INPAINT_TELEA)
base = tex0.copy(); base[y0-40:y1+40, x0-40:x1+40] = sub
cv2.imwrite('/tmp/kit/base_no7.png', base)
# erase the chest crest (bibs cover it)
for box in [(185, 245, 240, 300)]:
    S = H / 1024; bx0, bx1, by0, by1 = [int(v * S) for v in box]
    m2 = np.zeros((H, W), np.uint8)
    m2[by0:by1, bx0:bx1] = (cv2.cvtColor(base[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY) < 170).astype(np.uint8) * 255
    m2 = cv2.dilate(m2, np.ones((9, 9), np.uint8))
    base[by0-40:by1+40, bx0-40:bx1+40] = cv2.inpaint(base[by0-40:by1+40, bx0-40:bx1+40], m2[by0-40:by1+40, bx0-40:bx1+40], 12, cv2.INPAINT_TELEA)
# black shorts: fill every Ch38_Shorts triangle in UV space with dark cloth, keeping texture shading
suv = np.array(G['Ch38_Shorts']['uv'])
smask = np.zeros((H, W), np.uint8)
for tri in suv:
    q = np.round(np.stack([tri[:, 0] * W, (1 - tri[:, 1]) * H], 1)).astype(np.int32)
    cv2.fillConvexPoly(smask, q, 255)
smask = cv2.dilate(smask, np.ones((5, 5), np.uint8)) > 0
shade = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
dark = (np.array([30, 28, 26.])[None, None] * (0.6 + 0.6 * shade[..., None]))
base[smask] = np.clip(dark[smask], 0, 255).astype(np.uint8)
cv2.imwrite('/tmp/kit/base_bib.png', base)
c_front2 = B['Hips'] + up * 0.40 + fwd * 0.12
# exact shirt mask in UV space: tint only shirt texels (alpha=255), nothing else
shuv = np.array(G['Ch38_Shirt']['uv']); shirt = np.zeros((H, W), np.uint8)
for tri in shuv:
    q = np.round(np.stack([tri[:, 0] * W, (1 - tri[:, 1]) * H], 1)).astype(np.int32); cv2.fillConvexPoly(shirt, q, 255)
shirt = cv2.dilate(shirt, np.ones((5, 5), np.uint8))
print('shirt texels', int((shirt > 0).sum()))
for n in range(1, 6):
    tex = base.copy(); alpha = shirt.copy()
    paint(tex, alpha, str(n), c_back, -1, 0.20)
    paint(tex, alpha, str(n), c_front2, +1, 0.20)
    cv2.imwrite(f'/tmp/kit/Ch38_Diffuse_N{n}.png', np.dstack([tex, alpha]))
    print('wrote number', n)
