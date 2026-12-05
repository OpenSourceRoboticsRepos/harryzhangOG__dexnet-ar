# =============================================================================
# Dex-Net AR (ICRA 2020, "Dex-Net AR: Distributed Deep Grasp Planning Using a
# Commodity Cellphone and Augmented Reality App", Zhang et al.)
# =============================================================================
# The repo holds the iPhone ARKit point-cloud recorder (Xcode/Swift, cannot run
# here) and the "vision part": Python scripts that clean an ARKit point cloud
# (clean.py, cutPlane.py, knnProcess.py) and turn it into a depth image for
# Dex-Net (depth.py, depth_v2.py), plus an ArUco pose fragment (aruco.cpp).
# No recorded ARKit cloud is published, so the demo generates a synthetic
# ARKit-style cloud (box on a table, sparse noisy feature points, outliers),
# runs the UNMODIFIED upstream scripts on it in their working-file convention,
# and plans a parallel-jaw grasp with Dex-Net 4.0 (released FC-GQCNN-4.0-PJ
# weights, inference only; the non-FC GQCNN-4.0-PJ is not in any surviving
# mirror).
#
# Base stack = the RAL 2019 fcgqcnn replication (gqcnn v1.3.0 on
# nvidia-tensorflow 1.15.5 / CUDA 11.8 for Ampere; Box model links are dead ->
# Google Drive model_zoo.zip mirror, sha256-checked). Added: pyrender/trimesh
# (EGL) for depth_v2.py, OpenCV 4.2 contrib + Eigen to compile aruco.cpp.
#
# BUILD (from this repo root):
#   docker build --progress=plain -t osrr/harryzhangog__dexnet-ar:demo .
# RUN (GPU: TF inference + EGL rendering; prints "[demo] RESULT: PASS|FAIL",
# PNG/NPY outputs in /out):
#   docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
#       --name osrr_dexnetar -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo
# CPU-only (verified, ~40 s): drop --gpus and add -e PYOPENGL_PLATFORM=osmesa
#   docker run --rm --name osrr_dexnetar -e PYOPENGL_PLATFORM=osmesa \
#       -v $PWD/out:/out osrr/harryzhangog__dexnet-ar:demo
# =============================================================================
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYOPENGL_PLATFORM=egl \
    TF_CPP_MIN_LOG_LEVEL=1 \
    GQCNN_DIR=/opt/gqcnn

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python3-tk git unzip ca-certificates \
        libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libspatialindex-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade "pip<24" "setuptools<70" wheel

# TensorFlow 1.15 with Ampere support (NVIDIA build, bundles CUDA 11.8 / cuDNN 8).
RUN python3 -m pip install --extra-index-url https://pypi.nvidia.com \
        "nvidia-tensorflow==1.15.5+nv22.12"

# gqcnn (code of the FC-GQ-CNN paper), pinned.
ARG GQCNN_COMMIT=499a609
RUN git clone https://github.com/BerkeleyAutomation/gqcnn.git ${GQCNN_DIR} \
    && cd ${GQCNN_DIR} && git checkout ${GQCNN_COMMIT}

# gqcnn runtime deps (gpu_requirements.txt minus tensorflow-gpu, already
# provided by nvidia-tensorflow). nvidia-tensorflow pulls numpy 1.24, whose
# removal of np.object breaks TF 1.15 import -> pin numpy 1.23.5.
# autolab-core 1.1.1 YamlConfig uses ruamel.yaml.load(), removed in 0.18.
RUN printf "numpy==1.23.5\nruamel.yaml==0.17.21\n" > /tmp/constraints.txt \
    && cat /tmp/constraints.txt \
    && python3 -m pip install -c /tmp/constraints.txt \
        "autolab-core==1.1.1" "autolab-perception==1.0.0" "visualization==1.0.0" \
        "opencv-python-headless<4.9" scipy matplotlib scikit-learn scikit-image \
        gputil psutil gdown \
    && cd ${GQCNN_DIR} && python3 -m pip install -c /tmp/constraints.txt --no-deps -e .

# Pretrained FC-GQ-CNN models (Box links are dead -> Google Drive mirror).
RUN cd /tmp && gdown "https://drive.google.com/uc?id=1fbC0sGtVEUmAy7WPT_J-50IuIInMR9oO" \
        -O model_zoo.zip --quiet \
    && unzip -j model_zoo.zip model_zoo/FC-GQCNN-4.0-PJ.zip model_zoo/FC-GQCNN-4.0-SUCTION.zip -d /tmp/fc \
    && rm model_zoo.zip \
    && echo "3653da2a2f772ddebe801501526d0be9cef9e59f8e9fae821f9f436709f55a61  /tmp/fc/FC-GQCNN-4.0-PJ.zip" | sha256sum -c \
    && echo "fb8226c7212381a91cf6bc16c71df7fa33a0f18a2dbc28e1cdf933eb1c53e48d  /tmp/fc/FC-GQCNN-4.0-SUCTION.zip" | sha256sum -c \
    && mkdir -p ${GQCNN_DIR}/models && cd ${GQCNN_DIR}/models \
    && unzip -q /tmp/fc/FC-GQCNN-4.0-PJ.zip && unzip -q /tmp/fc/FC-GQCNN-4.0-SUCTION.zip \
    && rm -rf /tmp/fc && ls ${GQCNN_DIR}/models


# --- dexnet-ar additions ------------------------------------------------------
# OpenCV 4.2 with contrib (cv::aruco old API used by aruco.cpp), Eigen, OSMesa
# for a CPU fallback of pyrender.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopencv-contrib-dev libopencv-dev libeigen3-dev libosmesa6 \
    && rm -rf /var/lib/apt/lists/*
# depth_v2.py: pyrender + trimesh. pyrender pins PyOpenGL 3.1.0, whose EGL
# platform is broken on recent drivers -> PyOpenGL 3.1.6 afterwards.
# trimesh >= 3.2x drops all faces of uv_sphere(0.0005) (degenerate-area
# filter), so depth_v2.py's 0.5 mm point spheres render nothing and the
# inpaint loop never ends -> trimesh 3.9.43 (keeps the 1404 faces).
RUN python3 -m pip install -c /tmp/constraints.txt "pyrender==0.1.45" "trimesh==3.9.43" \
    && python3 -m pip install -c /tmp/constraints.txt "PyOpenGL==3.1.6"

# the repo itself (unmodified)
COPY . /opt/dexnet-ar
COPY docker/demo /opt/demo
# aruco.cpp is a fragment (no main/includes/globals): compile it through a harness
RUN mkdir -p /opt/aruco \
    && g++ -O2 -std=c++14 -I/opt/dexnet-ar -I/usr/include/eigen3 -I/usr/include/opencv4 \
         /opt/dexnet-ar/docker/aruco/aruco_harness.cpp -o /opt/aruco/aruco_harness \
         $(pkg-config --libs opencv4) \
    && g++ -std=c++14 -I/usr/include/opencv4 -fsyntax-only -x c++ /opt/dexnet-ar/arucoDetect.cpp \
    && chmod +x /opt/demo/*.sh

ENV PYTHONPATH=/opt/gqcnn DEXNET_AR_DIR=/opt/dexnet-ar
WORKDIR /opt/dexnet-ar
CMD ["bash", "/opt/demo/run_demo.sh"]
