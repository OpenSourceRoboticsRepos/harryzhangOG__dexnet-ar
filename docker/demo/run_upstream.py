#!/usr/bin/env python3
"""Run one of the unmodified dexnet-ar scripts headless and keep its results.

usage: run_upstream.py <script.py> <tag> [<npy variable>]

* matplotlib uses Agg; plt.show() is replaced by savefig("<tag>_figN.png") so
  the figures the script would pop up are written to the working directory.
* depth.py / depth_v2.py do "from perception import DepthImage". In
  autolab-perception >= 1.0 the image classes moved to autolab_core, so a
  stand-in module 'perception' exposing autolab_core.DepthImage is injected
  (no upstream file is changed).
* scipy.spatial.distance._validate_vector is restored to its SciPy <= 1.6
  behaviour (squeeze + atleast_1d), which knnProcess.py relies on.
* the script runs in the current directory (it opens its hard-coded input
  files, e.g. campbells.txt, relative to cwd). After it ends, the variable
  named in argv[3] (default: filledDepth, the inpainted depth image) is saved
  as <tag>.npy.
"""
import runpy
import sys
import time
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

script, tag = sys.argv[1], sys.argv[2]
var = sys.argv[3] if len(sys.argv) > 3 else "filledDepth"

import autolab_core  # noqa: E402
shim = types.ModuleType("perception")
shim.DepthImage = autolab_core.DepthImage
sys.modules["perception"] = shim

# knnProcess.py calls distance.euclidean(<3-vector>, <scalar>). SciPy <= 1.6
# (the paper's era) squeezed inputs with np.atleast_1d and broadcast them;
# SciPy >= 1.7 raises "Input vector should be 1-D". Restore the old validator.
import scipy.spatial.distance as _ssd  # noqa: E402


def _validate_vector_legacy(u, dtype=None):
    u = np.atleast_1d(np.asarray(u, dtype=dtype, order="c").squeeze())
    if u.ndim == 1:
        return u
    raise ValueError("Input vector should be 1-D.")


_ssd._validate_vector = _validate_vector_legacy

_n = [0]


def _show(*a, **k):
    _n[0] += 1
    fn = "%s_fig%d.png" % (tag, _n[0])
    plt.savefig(fn)
    print("[run_upstream] plt.show() -> %s" % fn, flush=True)


plt.show = _show

t0 = time.time()
g = runpy.run_path(script, run_name="__main__")
print("[run_upstream] %s finished in %.1fs" % (script, time.time() - t0),
      flush=True)
if var in g:
    v = g[var]
    arr = np.asarray(getattr(v, "data", v), dtype=np.float32)
    np.save(tag + ".npy", arr)
    print("[run_upstream] saved %s (%s) as %s.npy shape=%s range=[%.4f, %.4f]"
          % (var, type(v).__name__, tag, arr.shape, arr.min(), arr.max()),
          flush=True)
