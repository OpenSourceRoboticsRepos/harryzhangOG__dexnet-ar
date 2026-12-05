# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The "vision part" of the ICRA 2020 paper "Dex-Net AR: Distributed Deep Grasp Planning Using a Commodity Cellphone and Augmented Reality App" (Zhang et al.). An iPhone ARKit app records a point cloud of an object on a table. Python scripts clean it and convert it into a depth image, and Dex-Net 4.0 (GQ-CNN, not in this repo) plans a grasp on that image. The README says the grasping part used Dex-Net 4.0, and suggests retraining it on AR point-cloud data.

There is no package, no build system, no tests and no sample data. Every script is a flat program with hard-coded input/output file names, read relative to the current directory.

## Files

- `ARKitPointCloudRecorder/`: Xcode/Swift/Metal iOS app, based on CurvSurf/ARKitPointCloudRecorder. On "Stop" it writes `pcdCloud.txt` as a Swift array description (`[[x, y, z], ...]`) in the app's Documents folder. Saving `cameraMotion.txt`/`cameraIntrinsics.txt` is commented out. It needs an iPhone with iOS 11+ and Xcode, so it cannot run in Linux/Docker.
- `clean.py`: `dasaniOG.txt` -> `dasani.txt`. Keeps the first 3 space-separated fields of each line. **A line with fewer than 4 fields is dropped** (it writes the line only when it meets the 3rd space).
- `cutPlane.py`: `cerealBowl.txt` -> `cerealCut.txt`. Removes the table (`y < -0.33`, ARKit Y is height), removes points whose nearest neighbour is > 4 mm away, then projects each 5-NN neighbourhood onto its local PCA plane (smoothing). The output is the object only.
- `knnProcess.py`: `campbells.txt` -> `filtered_data.txt`. Computes a probabilistic local-density outlier score (zeroing up to 201 points with a sorted-score threshold) and a local-plane projection. It is buggy but runs: `distance.euclidean(temp, point[0])` compares a 3-vector with a scalar, which works only with SciPy <= 1.6. `normalAverage` averages the whole cloud for every point, O(N^2). It prints debug lines for every neighbour.
- `depth.py`: `campbells.txt`. Takes points inside hard-coded x/z bounds ("campbells" box), maps them to a 201x241 orthographic top-down grid (depth = -0.6*y + maxY), inpaints with `perception.DepthImage.inpaint`, then shows/saves `og.png`.
- `depth_v2.py`: `campbells.txt`. Reorders the points to [x, z, y] (ARKit Y-up -> Z-up) and centres them on their mean. Each point becomes a 0.5 mm sphere, which pyrender renders as a depth image (`IntrinsicsCamera` with PhoXi intrinsics fx=fy=1122, cx=511.5, cy=384, camera 0.4 m above, 1200x1200 viewport), then inpaints it. This is the Dex-Net input. The `np.save` is commented out.
- `cam_intrinsics.py`: parses ARKit `cameraIntrinsics.txt` (Swift description of `[simd_float3x3]`) into 3x3 arrays (ARKit matrices are column-major, so they come out transposed).
- `aruco.cpp`: fragment of a function `aruco()` (OpenCV contrib aruco old API, DICT_4X4_100, 33 mm marker). It has no includes and uses globals defined elsewhere (`intrinsics` with fx/fy/ppx/ppy/coeffs, `ir` frame with get_height/get_width/get_data in librealsense style, and `axes_`). The pose is left in a local `Eigen::Isometry3d`. `arucoDetect.cpp` only has the two includes.

Pipeline order (inferred, since the file names differ per script): recorder -> `clean.py` -> `cutPlane.py`/`knnProcess.py` -> `depth_v2.py` (or `depth.py`) -> Dex-Net 4.0 policy on the depth image.

## Docker (replication, not upstream)

`Dockerfile` (usage in its header) is ubuntu 20.04 + nvidia-tensorflow 1.15.5 (CUDA 11.8) + gqcnn v1.3.0 + the released FC-GQCNN-4.0-PJ/SUCTION weights (Google Drive model_zoo mirror, sha256-checked). On top of that it adds pyrender 0.1.45 + trimesh 3.9.43 + PyOpenGL 3.1.6 (EGL) and OpenCV 4.2 contrib + Eigen. It copies the repo, unmodified, to `/opt/dexnet-ar`.

```bash
docker build --progress=plain -t osrr/harryzhangog__dexnet-ar:demo .
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --name osrr_dexnetar \
    -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo
```

`docker/demo/run_demo.sh` (the default CMD) runs these steps in a temp dir:
1. `make_synthetic_arkit_cloud.py` writes a synthetic ARKit-style cloud (box 35x100x60 mm on a table at y=-0.345, inside depth.py's "campbells" bounds, sparse table points, 1 mm noise, 3 % outliers, 5 columns per line).
2. It runs the upstream scripts unmodified under the file names they expect.
3. `run_upstream.py` wraps the scripts with matplotlib Agg, `plt.show` -> PNG, a `perception.DepthImage` shim (now in autolab_core) and the SciPy <= 1.6 `_validate_vector`, and saves `filledDepth` as `.npy`.
4. `plan_grasp.py` runs the FC-GQCNN-4.0-PJ policy on the depth_v2 image. The segmask is the cutPlane output projected with depth_v2's camera. It checks that the grasp lies on the box.
5. `docker/aruco/aruco_harness.cpp` provides the missing globals, `#include`s the upstream `aruco.cpp` and checks its pose on a synthetic warped marker.

It prints `[demo] RESULT: PASS|FAIL`.

Gotchas: with trimesh >= ~3.2x, `uv_sphere(0.0005)` has 0 faces, so depth_v2 renders an empty image and `DepthImage.inpaint` loops forever (it only stops when no zero pixels are left). Keep trimesh 3.9.x. The inpaint step on 1200x1200 takes a while on CPU.

`plan_grasp.py` plans on a 640x480 crop around the object. On the full 1200x1200 render, FC-GQ-CNN needs a [64,16,590,590] activation, and TF/cuDNN reported "cuDNN launch failure" on the RTX 3090 (just before the GPU became unavailable on the host). CPU-only run (verified): drop `--gpus` and add `-e PYOPENGL_PLATFORM=osmesa`.
