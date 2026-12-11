"""
GPU (CuPy) for the heavy array work of the meshing (object selection, binning, sheet filter, contact sheets):
the GPU node max-hzgg014 has two RTX PRO 6000 (96 GB each).

The code using it is written once against an "array module" (cupy or numpy) and an ndimage module (cupyx or scipy),
so the same lines run on the GPU and, as fallback, on the CPU (no GPU, out of GPU memory, AMBCAT_GPU=0).

    AMBCAT_GPU=auto    (default) GPU if CuPy finds one, else CPU
    AMBCAT_GPU=0       CPU only
    AMBCAT_GPU=numpy   test mode: the GPU code path with numpy / scipy (for machines without CUDA)

The GPU with the most free memory is used (chosen once per process).
"""

import os

import numpy as np

# ============================================================
# CONFIG
# ============================================================

MODE = os.environ.get("AMBCAT_GPU", "auto").lower()

# napari through VirtualGL (draw_on_gpu); AMBCAT_VGL_OPTIONS="..." replaces them (e.g. "-c proxy -d egl")
VGL_OPTIONS = os.environ.get("AMBCAT_VGL_OPTIONS", "-c proxy").split()

# ============================================================
# BACKEND
# ============================================================

_BACKEND = {}


class Backend:
    """xp (cupy / numpy), ndi (cupyx.scipy.ndimage / scipy.ndimage), name, plus a few helpers."""

    def __init__(self, xp, ndi, name, scatter_min, oom, device=None):
        self.xp, self.ndi, self.name, self.scatter_min, self.oom = xp, ndi, name, scatter_min, oom
        self.device = device

    def on_device(self):
        """Context for the chosen GPU: CuPy's current device is per thread (contact sheets draw in threads)."""

        import contextlib

        return self.xp.cuda.Device(self.device) if self.device is not None else contextlib.nullcontext()

    def host(self, a):
        """Array back to numpy (no copy for numpy)."""

        return a.get() if hasattr(a, "get") else np.asarray(a)

    def free_memory(self):
        """Free bytes on the GPU (memory pool emptied first); None for the numpy test mode."""

        if not self.name.startswith("GPU"):
            return None

        self.free()

        return self.xp.cuda.runtime.memGetInfo()[0]

    def free(self):
        """Releases cached GPU memory (after a big step or an out-of-memory error)."""

        if self.name.startswith("GPU"):
            self.xp.get_default_memory_pool().free_all_blocks()


def backend():
    """The GPU backend, or None (CPU). Chosen once per process."""

    if "b" in _BACKEND:
        return _BACKEND["b"]

    b = None

    if MODE == "numpy":
        from scipy import ndimage

        b = Backend(np, ndimage, "numpy (test mode)", lambda a, idx, v: np.minimum.at(a, idx, v), (MemoryError,))
        print("[GPU] test mode: GPU code path with numpy / scipy", flush=True)

    elif MODE not in ("0", "off", "cpu", "false", "no"):

        try:
            import cupy as cp
            import cupyx
            from cupyx.scipy import ndimage

            n = cp.cuda.runtime.getDeviceCount()

            if n:
                free = []
                for d in range(n):
                    with cp.cuda.Device(d):
                        free.append(cp.cuda.runtime.memGetInfo()[0])

                device = int(np.argmax(free))
                cp.cuda.Device(device).use()

                b = Backend(cp, ndimage, f"GPU {device}", cupyx.scatter_min,
                            (cp.cuda.memory.OutOfMemoryError, MemoryError), device)

                print(f"[GPU] meshing on GPU {device} of {n} ({free[device] / 1e9:.0f} GB free)", flush=True)

        except Exception as e:
            print(f"[GPU] no GPU for the meshing ({type(e).__name__}: {e}), CPU", flush=True)

    _BACKEND["b"] = b

    return b


def draw_on_gpu():
    """Starts this script again under VirtualGL (vglrun) so napari's OpenGL draws on the GPU instead of the
    software renderer (e.g. max-hzgg014 through FastX: glxinfo reports llvmpipe, vglrun glxinfo the RTX PRO 6000;
    without it windows are very slow to redraw after being minimized). Only with a display, vglrun and an NVIDIA device;
    AMBCAT_VGL=0 turns it off. Call at the start of a napari script (the process is replaced, same pid)."""

    # no X session manager link: libICE kills a window that was busy for minutes (see ambcat_style)
    os.environ.pop("SESSION_MANAGER", None)

    import shutil
    import sys

    if (os.environ.get("AMBCAT_VGL", "1").lower() in ("0", "off", "no", "false")
            or os.environ.get("VGL_ISACTIVE") == "1" or os.environ.get("AMBCAT_VGL_STARTED")
            or not os.environ.get("DISPLAY") or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
            or not os.path.exists("/dev/nvidia0") or shutil.which("vglrun") is None):
        return

    print("[GL] drawing on the GPU through VirtualGL (vglrun); AMBCAT_VGL=0 turns it off", flush=True)

    os.environ["AMBCAT_VGL_STARTED"] = "1"
    python = [sys.executable, "-u"]

    try:
        # -c proxy: finished frames go through the normal X connection (FastX / ssh -X). The default transport
        # wants a vglclient on the user's machine: "Could not connect to VGL client"
        os.execvp("vglrun", ["vglrun"] + VGL_OPTIONS + python + sys.argv)
    except OSError as e:
        print(f"[GL] vglrun failed ({e}), software drawing", flush=True)


def run(name, gpu_version, cpu_version):
    """gpu_version(backend) if there is a GPU backend, else (or when it runs out of memory) cpu_version()."""

    b = backend()

    if b is not None:
        try:
            with b.on_device():
                return gpu_version(b)
        except b.oom as e:
            b.free()
            print(f"[GPU] {name}: out of GPU memory ({type(e).__name__}), CPU instead", flush=True)

    return cpu_version()
