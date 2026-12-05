#!/usr/bin/env python3
"""Dex-Net 4.0 (FC-GQ-CNN parallel-jaw) grasp planning on the depth image
produced by dexnet-ar's depth_v2.py from the (synthetic) ARKit point cloud.

usage: plan_grasp.py <workdir> <outdir>

Inputs in <workdir>:
  depth_v2.npy   inpainted depth image written by run_upstream.py depth_v2.py
  campbells.txt  scene point cloud given to depth_v2.py (to reproduce its
                 mean-centring and camera)
  cerealCut.txt  object points left by cutPlane.py (table cut, outliers
                 removed, smoothed) -> projected into the image as segmask
  dasaniOG.txt.gt.json  ground truth of the synthetic scene
Camera: exactly the one in depth_v2.py (pyrender IntrinsicsCamera fx=fy=1122,
cx=511.5, cy=384, 1200x1200 viewport, pose = translation (0, 0, 0.4) with
points re-ordered to [x, z, y] and centred on their mean).
Model: released FC-GQCNN-4.0-PJ (Dex-Net 4.0 parallel jaw), inference only.
Prints "[demo] RESULT: PASS|FAIL".
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from autolab_core import (YamlConfig, BinaryImage, CameraIntrinsics,  # noqa
                          ColorImage, DepthImage, RgbdImage)
from visualization import Visualizer2D as vis  # noqa: E402
from gqcnn.grasping import (RgbdImageState,  # noqa: E402
                            FullyConvolutionalGraspingPolicyParallelJaw)
import cv2  # noqa: E402

GQ = os.environ.get("GQCNN_DIR", "/opt/gqcnn")
FX = FY = 1122.0
CX, CY = 511.5, 384.0
CAM_Z = 0.4


def load_xyz(fn):
    return np.array([[float(s) for s in l.split(" ")[:3]]
                     for l in open(fn) if l.strip()])


def project(pts_xyz, mean_xzy):
    p = pts_xyz[:, [0, 2, 1]] - mean_xzy          # depth_v2: [x, z, y] - mean
    X, Y, Z = p[:, 0], -p[:, 1], CAM_Z - p[:, 2]  # OpenGL cam -> OpenCV cam
    return FX * X / Z + CX, FY * Y / Z + CY, Z


def main():
    wd, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    gt = json.load(open(os.path.join(wd, "dasaniOG.txt.gt.json")))
    depth = np.load(os.path.join(wd, "depth_v2.npy")).astype(np.float32)
    h, w = depth.shape
    scene = load_xyz(os.path.join(wd, "campbells.txt"))
    mean = scene[:, [0, 2, 1]].mean(axis=0)
    obj = load_xyz(os.path.join(wd, "cerealCut.txt"))
    u, v, z = project(obj, mean)
    ok_px = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui, vi = u[ok_px].astype(int), v[ok_px].astype(int)
    err = np.abs(depth[vi, ui] - z[ok_px])
    print("[demo] depth image %dx%d, range %.3f-%.3f m; %d cutPlane object "
          "points project inside, |rendered-projected depth| median %.4f m"
          % (w, h, depth.min(), depth.max(), ok_px.sum(), np.median(err)),
          flush=True)

    # segmask: projected object points, closed into a blob
    seg = np.zeros((h, w), np.uint8)
    seg[vi, ui] = 255
    seg = cv2.dilate(seg, np.ones((15, 15), np.uint8))
    seg = cv2.erode(seg, np.ones((9, 9), np.uint8))
    print("[demo] segmask from cutPlane.py output: %d px" % (seg > 0).sum())

    # ground truth box in the image
    cx_, cz_ = gt["center_xz"]
    W, L, H = gt["size_wlh"]
    top = np.array([[cx_ + sx * W / 2, gt["table_y"] + H, cz_ + sz * L / 2]
                    for sx in (-1, 1) for sz in (-1, 1)])
    gu, gv, _ = project(top, mean)
    box = (gu.min(), gu.max(), gv.min(), gv.max())
    print("[demo] ground-truth box top in image: u %.0f-%.0f v %.0f-%.0f "
          "(width %.0f px across x, length %.0f px)"
          % (box[0], box[1], box[2], box[3], box[1] - box[0],
             box[3] - box[2]))

    gpus = [d.name for d in __import__("tensorflow.python.client.device_lib",
                                       fromlist=["x"]).list_local_devices()
            if d.device_type == "GPU"]
    print("[demo] TensorFlow %s, GPUs: %s" % (tf.__version__, gpus or "none"),
          flush=True)

    # FC-GQ-CNN on the full 1200x1200 render needs a [64,16,590,590]
    # activation (cuDNN launch failure) -> plan on a 640x480 crop centred on
    # the segmented object (intrinsics shifted accordingly), like the
    # 516x386 PhoXi images Dex-Net 4.0 was run on.
    CW, CH = 640, 480
    ys, xs = np.nonzero(seg)
    x0 = int(np.clip(xs.mean() - CW / 2, 0, w - CW))
    y0 = int(np.clip(ys.mean() - CH / 2, 0, h - CH))
    depth = depth[y0:y0 + CH, x0:x0 + CW].copy()
    seg = seg[y0:y0 + CH, x0:x0 + CW].copy()
    box = (box[0] - x0, box[1] - x0, box[2] - y0, box[3] - y0)
    h, w = CH, CW
    print("[demo] planning crop: x %d-%d, y %d-%d of the depth_v2 image"
          % (x0, x0 + CW, y0, y0 + CH))
    camera_intr = CameraIntrinsics("phoxi", fx=FX, fy=FY, cx=CX - x0,
                                   cy=CY - y0, height=h, width=w)
    config = YamlConfig(os.path.join(GQ, "cfg/examples/fc_gqcnn_pj.yaml"))
    pcfg = config["policy"]
    pcfg["metric"]["gqcnn_model"] = os.path.join(GQ, "models",
                                                 "FC-GQCNN-4.0-PJ")
    pcfg["metric"]["fully_conv_gqcnn_config"]["im_height"] = h
    pcfg["metric"]["fully_conv_gqcnn_config"]["im_width"] = w
    depth_im = DepthImage(depth, frame="phoxi")
    color_im = ColorImage(np.zeros((h, w, 3), np.uint8), frame="phoxi")
    segmask = BinaryImage(seg, frame="phoxi")
    state = RgbdImageState(RgbdImage.from_color_and_depth(color_im, depth_im),
                           camera_intr, segmask=segmask)
    policy = FullyConvolutionalGraspingPolicyParallelJaw(pcfg)
    t0 = time.time()
    action = policy(state)
    dt = time.time() - t0
    g, q = action.grasp, float(action.q_value)
    in_box = (box[0] - 5 <= g.center.x <= box[1] + 5 and
              box[2] - 5 <= g.center.y <= box[3] + 5)
    ang = np.rad2deg(g.angle) % 180.0
    across = min(ang, 180 - ang) < 30   # jaw axis ~ image x = box width
    print("[demo] FC-GQCNN-4.0-PJ grasp: center=(%.1f, %.1f)px (full image)"
          " depth=%.3fm angle=%.1fdeg width=%.3fm Q=%.3f plan_time=%.2fs"
          % (g.center.x + x0, g.center.y + y0, g.depth, np.rad2deg(g.angle), g.width,
             q, dt))
    print("[demo] grasp centre on the box top: %s; jaw axis across the %.0f mm"
          " side: %s" % (in_box, W * 1000, across))
    vmin, vmax = np.percentile(depth, 1), np.percentile(depth, 99)
    vis.figure(size=(10, 10))
    vis.imshow(depth_im, vmin=vmin, vmax=vmax)
    vis.grasp(g, scale=2.5, show_center=False, show_axis=True)
    vis.title("dexnet-ar synthetic ARKit cloud -> FC-GQCNN-4.0-PJ Q=%.3f" % q)
    vis.savefig(os.path.join(out, "grasp_fcgqcnn_pj.png"))
    plt.close("all")
    cv2.imwrite(os.path.join(out, "segmask.png"), seg)
    good = np.isfinite(q) and 0 <= q <= 1 and g.depth > 0 and in_box
    print("[demo] grasp on object: %s (Q=%.3f)" % (good, q))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
