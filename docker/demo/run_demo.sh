#!/usr/bin/env bash
# Dex-Net AR (ICRA 2020) headless demo: the repo's point-cloud -> depth-image
# pipeline on a synthetic ARKit-style cloud, then Dex-Net 4.0 grasp planning
# (released FC-GQCNN-4.0-PJ weights, inference only).
# Prints "[demo] RESULT: PASS|FAIL". Outputs go to ${OUT:-/out}.
set -u
SRC=${DEXNET_AR_DIR:-/opt/dexnet-ar}
DEMO=/opt/demo
OUT=${OUT:-/out}
WD=$(mktemp -d /tmp/dexnet_ar.XXXX)
mkdir -p "$OUT"
cd "$WD"
fail=0
step() { echo; echo "[demo] ===== $* ====="; }
chk() { if [ "$1" -ne 0 ]; then echo "[demo] step failed: $2"; fail=1; fi; }

step "0. synthetic ARKit point cloud (no recorded cloud is published)"
python3 $DEMO/make_synthetic_arkit_cloud.py dasaniOG.txt 0; chk $? synth

step "1. clean.py: keep x y z of each recorded point (dasaniOG.txt -> dasani.txt)"
python3 $SRC/clean.py; chk $? clean.py
n_raw=$(wc -l < dasaniOG.txt); n_clean=$(wc -l < dasani.txt)
echo "[demo] clean.py: $n_raw raw lines -> $n_clean x/y/z lines; first: $(head -1 dasani.txt)"
[ "$n_clean" -eq "$n_raw" ] || { echo "[demo] clean.py lost points"; fail=1; }
cp dasani.txt cerealBowl.txt; cp dasani.txt campbells.txt

step "2. cutPlane.py: cut table plane (y < -0.33), drop isolated points, local-plane smoothing (cerealBowl.txt -> cerealCut.txt)"
python3 $SRC/cutPlane.py; chk $? cutPlane.py
python3 - <<'EOF'
import json, numpy as np
gt = json.load(open("dasaniOG.txt.gt.json"))
p = np.loadtxt("cerealCut.txt")
cx, cz = gt["center_xz"]; W, L, H = gt["size_wlh"]
inb = (np.abs(p[:,0]-cx) < W/2+0.01) & (np.abs(p[:,2]-cz) < L/2+0.01) & (p[:,1] < gt["table_y"]+H+0.01)
print("[demo] cutPlane.py kept %d points, %.1f%% inside the object box (scene had %d object pts, %d outliers)"
      % (len(p), 100*inb.mean(), gt["n_object"], gt["n_outliers"]))
open("cut_frac.txt","w").write("%.3f" % inb.mean())
EOF
chk $? cutPlane-check

step "3. knnProcess.py: probabilistic outlier score + normal projection (campbells.txt -> filtered_data.txt)"
python3 $DEMO/run_upstream.py $SRC/knnProcess.py knn none > knnProcess.stdout 2>&1; rc=$?
tail -3 knnProcess.stdout; echo "[demo] knnProcess.py exit $rc, stdout $(wc -l < knnProcess.stdout) lines (debug prints), filtered_data.txt $( [ -f filtered_data.txt ] && wc -l < filtered_data.txt || echo missing) lines"
chk $rc knnProcess.py

step "4. depth.py: orthographic top-down depth grid of the 'campbells' bounds + perception inpaint"
python3 $DEMO/run_upstream.py $SRC/depth.py depth_v1 > depth_v1.stdout 2>&1; rc=$?
grep -v '^\[\[\|^ \[' depth_v1.stdout | tail -6; chk $rc depth.py

step "5. depth_v2.py: pyrender (EGL, or OSMesa on CPU) perspective depth render with PhoXi intrinsics + inpaint -> Dex-Net depth image"
python3 $DEMO/run_upstream.py $SRC/depth_v2.py depth_v2; chk $? depth_v2.py

step "6. Dex-Net 4.0 grasp planning (FC-GQCNN-4.0-PJ, released weights) on the depth_v2 image"
python3 $DEMO/plan_grasp.py "$WD" "$OUT"; chk $? plan_grasp

step "7. aruco.cpp (upstream fragment) on a synthetic marker image"
if [ -x /opt/aruco/aruco_harness ]; then
    /opt/aruco/aruco_harness; chk $? aruco
else echo "[demo] aruco harness not built"; fail=1; fi

step "8. cam_intrinsics.py on an ARKit-style cameraIntrinsics.txt"
python3 - <<'EOF'
# Swift prints [simd_float3x3] as "[simd_float3x3([[c0], [c1], [c2]]), ...]"
fr = ["simd_float3x3([[%.1f, 0.0, 0.0], [0.0, %.1f, 0.0], [%.1f, %.1f, 1.0]])" % (1590.+i, 1590.+i, 960.-i, 720.+i) for i in range(3)]
open("cameraIntrinsics.txt", "w").write("[" + ", ".join(fr) + "]")  # no trailing newline: the parser strips 2 chars
EOF
python3 -c "import runpy; g = runpy.run_path('$SRC/cam_intrinsics.py'); print('[demo] cam_intrinsics.py parsed %d matrices; first:' % len(g['out'])); print(g['out'][0])"
chk $? cam_intrinsics.py

cp -f *.png *.npy cerealCut.txt filtered_data.txt dasaniOG.txt "$OUT"/ 2>/dev/null
echo
echo "[demo] outputs in $OUT: $(ls $OUT | tr '\n' ' ')"
if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $fail
