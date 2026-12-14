"""Futsal ball texture (equirectangular, for UE's sphere UVs): truncated-icosahedron panels
(12 pentagons + 20 hexagons) = Voronoi cells of the 12 icosahedron vertices and 20 face centres.
Yellow hexagons, dark-navy pentagons, dark seams, subtle panel shading.
Writes Reconstruction/venue/futsal_ball.png (2048 x 1024)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, cv2, itertools
W, H = 2048, 1024
phi = (1 + 5 ** 0.5) / 2
V = np.array([p for s1 in (-1, 1) for s2 in (-1, 1) for p in ((0, s1, s2 * phi), (s1, s2 * phi, 0), (s2 * phi, 0, s1))], float)
V /= np.linalg.norm(V, axis=1, keepdims=True)
faces = [f for f in itertools.combinations(range(12), 3) if all(np.dot(V[a], V[b]) > 0.4 for a, b in itertools.combinations(f, 2))]
Fc = np.array([V[list(f)].mean(0) for f in faces]); Fc /= np.linalg.norm(Fc, axis=1, keepdims=True)
C = np.vstack([V, Fc]); pent = np.r_[np.ones(12, bool), np.zeros(len(Fc), bool)]
lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi; lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
LO, LA = np.meshgrid(lon, lat)
D = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
dots = D @ C.T
# pentagons are a little smaller than hexagons on a real ball
dots[:, :12] -= 0.012
top2 = np.sort(dots, 1)[:, -2:]; cell = np.argmax(dots, 1)
seam = (top2[:, 1] - top2[:, 0]) < 0.012
yellow, navy, seamc = np.array([40, 215, 250.0]), np.array([80, 35, 20.0]), np.array([25, 25, 30.0])   # BGR
col = np.where(pent[cell][:, None], navy, yellow)
shade = 0.9 + 0.1 * top2[:, 1]
img = col * shade[:, None]; img[seam] = seamc
cv2.imwrite(f'{PROJECT_ROOT}/Reconstruction/venue/futsal_ball.png', img.reshape(H, W, 3).astype(np.uint8))
print('ok', len(faces), 'faces')
