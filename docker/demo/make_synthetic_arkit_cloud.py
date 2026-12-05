#!/usr/bin/env python3
"""Synthetic ARKit-style feature-point cloud of a small box on a table.

No recorded ARKit point cloud is published with dexnet-ar, so this generates a
stand-in in the same convention the repo's scripts assume:
  * ARKit world frame, metres, Y is HEIGHT (depth_v2.py: "AR Kit default: Y is
    HEIGHT"); the table plane lies below y = -0.33 (cutPlane.py cuts y < -0.33);
  * the object sits inside the "campbells" bounds used by depth.py
    (-0.69 < x < -0.41, -0.55 < z < -0.21);
  * one point per line, space separated, with extra trailing columns
    (clean.py keeps only the first three fields and drops lines with fewer
    than 4 fields);
  * ARKit-like artefacts: sparse texture points on the table, denser points on
    the object, 1-2 mm noise and ~3 % floating outliers.
Writes "<out>" (raw recorder-style) and "<out>.gt.json" (ground truth).
"""
import json
import sys

import numpy as np

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
out = sys.argv[1] if len(sys.argv) > 1 else "dasaniOG.txt"

TABLE_Y = -0.345
CX, CZ = -0.55, -0.38           # object centre (x, z)
W, L, H = 0.035, 0.10, 0.06     # box size along x, z and height (m)

# table: sparse feature points (~1 cm spacing), 0.5 m x 0.5 m around object
n_tab = 2500
tab = np.c_[rng.uniform(CX - 0.25, CX + 0.25, n_tab),
            TABLE_Y + rng.normal(0, 0.0015, n_tab),
            rng.uniform(CZ - 0.25, CZ + 0.25, n_tab)]
# drop table points under the box footprint
under = (np.abs(tab[:, 0] - CX) < W / 2) & (np.abs(tab[:, 2] - CZ) < L / 2)
tab = tab[~under]

# box surface: top + 4 sides, area-weighted, ~3 mm spacing
faces = []
def face(n, fx, fy, fz):
    u, v = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    return np.c_[fx(u, v), fy(u, v), fz(u, v)]
top_y = TABLE_Y + H
area = {"top": W * L, "sx": L * H, "sz": W * H}
dens = 1900 / (area["top"] + 2 * area["sx"] + 2 * area["sz"])
faces.append(face(int(dens * area["top"]),
                  lambda u, v: CX - W / 2 + W * u, lambda u, v: top_y + 0 * u,
                  lambda u, v: CZ - L / 2 + L * v))
for s in (-1, 1):
    faces.append(face(int(dens * area["sx"]),
                      lambda u, v, s=s: CX + s * W / 2 + 0 * u,
                      lambda u, v: TABLE_Y + H * u,
                      lambda u, v: CZ - L / 2 + L * v))
    faces.append(face(int(dens * area["sz"]),
                      lambda u, v: CX - W / 2 + W * u,
                      lambda u, v: TABLE_Y + H * v,
                      lambda u, v, s=s: CZ + s * L / 2 + 0 * u))
obj = np.vstack(faces) + rng.normal(0, 0.001, (sum(len(f) for f in faces), 3))

# floating outliers (ARKit drift / spurious features)
n_out = int(0.03 * (len(tab) + len(obj)))
outl = np.c_[rng.uniform(CX - 0.25, CX + 0.25, n_out),
             rng.uniform(TABLE_Y, TABLE_Y + 0.25, n_out),
             rng.uniform(CZ - 0.25, CZ + 0.25, n_out)]

pts = np.vstack([tab, obj, outl])
rng.shuffle(pts)
with open(out, "w") as f:
    for i, p in enumerate(pts):
        # x y z <feature id> <confidence> : extra fields like a raw recorder dump
        f.write("%.6f %.6f %.6f %d 1.0\n" % (p[0], p[1], p[2], i))
json.dump({"table_y": TABLE_Y, "center_xz": [CX, CZ], "size_wlh": [W, L, H],
           "n_table": int(len(tab)), "n_object": int(len(obj)),
           "n_outliers": int(n_out)}, open(out + ".gt.json", "w"), indent=1)
print("[synth] %s: %d points (table %d, object %d, outliers %d)"
      % (out, len(pts), len(tab), len(obj), n_out))
