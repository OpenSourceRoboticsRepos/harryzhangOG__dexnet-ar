---
venue: ICRA
year: 2020
repo: harryzhangOG__dexnet-ar
url: https://github.com/harryzhangOG/dexnet-ar
commit: 417d24c
paper: "Dex-Net AR: Distributed Deep Grasp Planning Using a Commodity Cellphone and Augmented Reality App"
languages: Python, C++ (fragment), Swift/Obj-C++/Metal (iOS app)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/{run_demo.sh,make_synthetic_arkit_cloud.py,run_upstream.py,plan_grasp.py}, docker/aruco/aruco_harness.cpp
base_image: ubuntu:20.04 (+ nvidia-tensorflow 1.15.5+nv22.12, gqcnn v1.3.0, same stack as the RAL 2019 fcgqcnn replication)
gpu_required: optional
data: synthetic (ARKit-style point cloud of a box on a table, 4490 pts); downloaded FC-GQCNN-4.0-PJ weights (model_zoo.zip 1.19 GB Google Drive mirror, 2.4 MB kept)
demo: unmodified clean.py -> cutPlane.py -> knnProcess.py -> depth.py / depth_v2.py on a synthetic ARKit cloud, Dex-Net 4.0 FC-GQCNN-4.0-PJ grasp on the depth_v2 image, aruco.cpp via a harness, cam_intrinsics.py parse
run_command: "docker build --progress=plain -t osrr/harryzhangog__dexnet-ar:demo . && docker run --rm --name osrr_dexnetar -e PYOPENGL_PLATFORM=osmesa -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo   (GPU: --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all instead of osmesa)"
result: partial
result_detail: "CPU run: all 6 upstream scripts + aruco fragment run on a synthetic ARKit cloud (cutPlane keeps 1492 pts, 98% on the object; depth_v2 1200x1200 depth image), FC-GQCNN-4.0-PJ grasp on the box Q=0.797 (axis along the box, not across); aruco pose err 0.85 deg; RESULT: PASS. No real ARKit data and no iOS app; GPU planning unverified (cuDNN launch failure, then host GPU unavailable)"
fixes: "no sample data -> synthetic ARKit-style cloud generator; perception.DepthImage moved to autolab_core -> injected shim module; knnProcess euclidean(vector, scalar) fails on SciPy>=1.7 -> legacy _validate_vector; trimesh>=3.2x drops faces of uv_sphere(0.0005) (empty render, infinite inpaint loop) -> trimesh 3.9.43; PyOpenGL 3.1.6 for EGL; aruco.cpp fragment -> harness that defines intrinsics/ir/axes_ and #includes it; plt.show -> savefig; FC-GQ-CNN on full 1200x1200 -> 640x480 crop with shifted intrinsics; Box model links dead -> Drive mirror (from fcgqcnn replication)"
image_size: 11.9 GB
build_minutes: 4 (base layers cached from the fcgqcnn replication; ~20 from scratch)
work_minutes: 60
date: "2026-12-05"
---

## Summary

dexnet-ar has the iPhone ARKit point-cloud recorder (Xcode project, cannot run here) and the "vision part" of Dex-Net AR: flat Python scripts that clean an ARKit cloud and render it into a depth image for Dex-Net 4.0, plus an ArUco pose fragment. Neither the repo nor the README provides any recorded ARKit cloud. So the demo generates a synthetic ARKit-style cloud (a 35x100x60 mm box on a table, in ARKit Y-up coordinates and inside the scripts' hard-coded bounds, with sparse noisy feature points and 3% floating outliers). It then runs every upstream script **unmodified** under the file names it expects, and plans a parallel-jaw grasp on the depth_v2.py image with the released Dex-Net 4.0 FC-GQCNN-4.0-PJ weights (inference only). The non-FC GQCNN-4.0-PJ is not in the surviving model mirror. The whole pipeline passes on CPU (OSMesa rendering + TF CPU) in about 40 s. The EGL GPU render also worked. GPU grasp planning failed on the full 1200x1200 image with a cuDNN launch failure. Right after that, the host GPU became unavailable (`nvidia-smi`: "Unable to determine the device handle for GPU0: Unknown Error"), so the GPU path with the final 640x480 crop could not be rerun. The result is partial: synthetic data instead of phone data, no iOS app, and GPU planning not verified.

## Repository

- HEAD `417d24c` ("Update README.md"). Files: `clean.py`, `cutPlane.py`, `knnProcess.py`, `depth.py`, `depth_v2.py`, `cam_intrinsics.py`, `aruco.cpp`, `arucoDetect.cpp`, `ARKitPointCloudRecorder/` (Swift/Obj-C++/Metal, based on CurvSurf/ARKitPointCloudRecorder; it writes `pcdCloud.txt` as a Swift array description).
- The scripts have hard-coded file names (`dasaniOG.txt`, `cerealBowl.txt`, `campbells.txt`), bounds and thresholds tuned to the authors' scenes (table at y < -0.33, "campbells" x/z box). Grasp planning itself is Dex-Net 4.0 from BerkeleyAutomation/gqcnn, not in the repo.
- Triage: no training. GQ-CNN is used only for inference with released weights.

## Steps

1. Read all the sources. Inferred the pipeline as recorder -> clean.py (keep x y z; lines with fewer than 4 fields are dropped) -> cutPlane.py (table cut + NN outlier removal + local-plane smoothing) / knnProcess.py (probabilistic outlier score + normal projection) -> depth.py (orthographic grid) / depth_v2.py (pyrender perspective depth with PhoXi intrinsics, camera 0.4 m above, inpaint) -> Dex-Net.
2. Models: downloaded the Google Drive `model_zoo.zip` (1.19 GB, the same mirror as the RAL 2019 fcgqcnn replication) and listed it. It has FC-GQCNN-4.0-PJ/SUCTION and GQCNN-2.0/2.1/3.0, but **no GQCNN-4.0-PJ**, so FC-GQCNN-4.0-PJ (Dex-Net 4.0 parallel jaw) is used.
3. Dockerfile: copied the fcgqcnn replication stack verbatim (base layers came from the build cache), then added pyrender 0.1.45, PyOpenGL 3.1.6, OpenCV 4.2 contrib + Eigen + OSMesa, and the repo in `/opt/dexnet-ar`. `aruco.cpp` is compiled at build time through `docker/aruco/aruco_harness.cpp`, and `arucoDetect.cpp` is syntax-checked.
4. `from perception import DepthImage`: autolab-perception 1.0.0 no longer has image classes. `docker/demo/run_upstream.py` injects a `perception` module that exposes `autolab_core.DepthImage`, replaces `plt.show` with savefig, and saves `filledDepth` to `.npy`.
5. knnProcess.py: `ValueError: Input vector should be 1-D.` from `distance.euclidean(temp, point[0])` (vector vs scalar). It works only with the SciPy <= 1.6 validator (squeeze + atleast_1d). The wrapper restores that validator, and the script then runs in about 9 s (89,804 debug lines).
6. depth_v2.py rendered an **empty** depth image, and `DepthImage.inpaint` (which loops until no zero pixel is left) spun forever at 100% CPU. Diagnosed with a radius sweep: with trimesh 3.23.5, `uv_sphere(0.0005)` has **0 faces** (removed as degenerate). trimesh 3.5.25 and 3.9.43 keep 1404 faces. Pinned trimesh 3.9.43, and then the render + inpaint takes 14 s.
7. GPU planning on the full 1200x1200 render: `cuDNN launch failure : input shape([64,16,590,590]) filter shape([5,5,16,16])` and `CUDA_ERROR_LAUNCH_FAILED`. `plan_grasp.py` now plans on a 640x480 crop centred on the segmented object, with cx/cy shifted. The next run failed in pyrender EGL with `Invalid device ID (0)`: `nvidia-smi` on the host reports "Unable to determine the device handle for GPU0: 0000:01:00.0: Unknown Error / No devices were found". I have no kernel log access and cannot reset the GPU. The EGL render on the GPU had worked in the run before (step 5 above, at about 20:38). From then on, only the CPU path could be run.
8. aruco harness: the first synthetic marker was mirrored (the marker's z axis must face the camera), so no marker was found. I added the 180-degree flip to the ground-truth pose. Now `aruco()` finds id 7, the rotation error is 0.85 deg, and t = (0.0204, -0.0104, 0.3060) vs ground truth (0.02, -0.01, 0.30).
9. cam_intrinsics.py: the input must have no trailing newline, because the parser strips exactly "])" from the last element. It then parses 3 matrices (column-major ARKit layout, so they come out transposed).

## Result

CPU run (final image, `-e PYOPENGL_PLATFORM=osmesa`, no `--gpus`):
```
[synth] dasaniOG.txt: 4490 points (table 2463, object 1897, outliers 130)
[demo] clean.py: 4490 raw lines -> 4490 x/y/z lines; first: -0.533639 -0.302000 -0.329961
[demo] cutPlane.py kept 1492 points, 98.0% inside the object box (scene had 1897 object pts, 130 outliers)
[run_upstream] /opt/dexnet-ar/knnProcess.py finished in 8.8s
[demo] knnProcess.py exit 0, stdout 89804 lines (debug prints), filtered_data.txt 4490 lines
[run_upstream] saved filledDepth (DepthImage) as depth_v1.npy shape=(201, 241) range=[-0.0385, 0.1133]
[run_upstream] saved filledDepth (DepthImage) as depth_v2.npy shape=(1200, 1200) range=[0.2001, 0.4229]
[demo] depth image 1200x1200, range 0.200-0.423 m; 1484 cutPlane object points project inside, |rendered-projected depth| median 0.0076 m
[demo] ground-truth box top in image: u 459-568 v 224-537 (width 110 px across x, length 313 px)
[demo] TensorFlow 1.15.5, GPUs: none
[demo] planning crop: x 186-826, y 142-622 of the depth_v2 image
[demo] FC-GQCNN-4.0-PJ grasp: center=(482.0, 226.0)px (full image) depth=0.366m angle=84.4deg width=0.050m Q=0.797 plan_time=3.92s
[demo] grasp centre on the box top: True; jaw axis across the 35 mm side: False
[aruco] ids=7 (expected 7) t=(0.0204 -0.0104 0.3060) gt=(0.0200 -0.0100 0.3000) rot err=0.85 deg
[aruco] OK
[demo] cam_intrinsics.py parsed 3 matrices; first: [[1590 0 0] [0 1590 0] [960 720 1]]
[demo] RESULT: PASS
```
Looking at `grasp_fcgqcnn_pj.png`: the box shows clearly in the inpainted depth image, the floating outliers show as blobs (depth_v2 renders the uncleaned scene), and the grasp sits at the end edge of the box with its axis along the box length. It is a plausible end-edge grasp but not the across-the-width grasp one would expect. Logs and outputs: `/data/ecervera/replication_scratch/harryzhangOG__dexnet-ar/{build*.log,run_gpu.log,run_cpu.log,out/}`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/harryzhangOG__dexnet-ar.git
cd harryzhangOG__dexnet-ar
docker build --progress=plain -t osrr/harryzhangog__dexnet-ar:demo .
# CPU (verified)
docker run --rm --name osrr_dexnetar -e PYOPENGL_PLATFORM=osmesa -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo
# GPU (EGL render verified; FC-GQ-CNN on the 640x480 crop not verified, GPU went down)
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --name osrr_dexnetar -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo
```

## Limitations / notes

- No ARKit recording is published, and the iOS recorder needs an iPhone + Xcode. All results come from a synthetic cloud built to match the scripts' conventions and hard-coded thresholds, so they say nothing about real ARKit noise or the paper's grasp success rates. No robot experiments.
- The input file for each script is my inference (the repo's names differ per script). depth_v2.py gets the full cleaned-by-clean.py scene (it needs the table), and cutPlane.py's object points give the segmask.
- Dex-Net 4.0 is the FC-GQCNN-4.0-PJ variant. The non-FC GQCNN-4.0-PJ weights are not in the surviving mirror. depth_v2's camera is 0.4 m from the scene, closer than Dex-Net's PhoXi training distribution (~0.6-0.8 m), which may explain the moderate Q (0.80) and the along-axis grasp.
- **Host GPU incident**: during the first GPU planning run (full 1200x1200 input, cuDNN launch failure), the RTX 3090 became unavailable to the host (`nvidia-smi`: Unknown Error, no devices). It was still unavailable at the end of the session. It may need a driver reset or reboot by an admin. Other replications that use the GPU are affected.
- The model download depends on the third-party Google Drive mirror (sha256-checked).
