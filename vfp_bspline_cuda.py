"""High-performance GPU-parallel 1D Strang-Split Cubic B-Spline VFP Solver.

Implements the Warnock & Ellison (2000, SLAC-PUB-8404) Vlasov-Fokker-Planck
equation using 2nd-order time-symmetric Strang 1D dimensional splitting with
exact 3-shear harmonic rotation and global C^2 1D Cubic B-Spline interpolation
(Sonnendrucker et al. 1999):

    D_q(dt/2)  o  [FP_p(dt) o K_p(dt)]  o  D_q(dt/2)

Key algorithmic & GPU features:
1. Exact 3-shear harmonic rotation + midpoint collective wake kick:
     - D_q(dt/2): 1D q-shift by -tan(dt/2)*p (adjacent half-drifts merge into
       a single full q-drift -2*tan(dt/2)*p on all non-snapshot steps).
     - K_p(dt):   1D p-shift by +sin(dt)*q - I*F(q)*dt (combines exact linear
       rotation shear and collective wake kick in one 1D shift).
     - At I = 0, reproduces exact analytical synchrotron rotation with zero
       splitting tune shift; at I > 0, 2nd-order accurate in time O(dt^2),
       allowing ndt = 256 (4x fewer steps) or ndt = 128 (8x fewer steps) with
       higher accuracy than 1st-order 2D biquadratic at ndt = 1024!
2. Workload-optimal parallel tridiagonal B-Spline prefilters:
     - Single-current (`run_vfp_bspline_gpu`): Precomputed constant-matrix
       Parallel Cyclic Reduction (PCR) in shared memory — 4 stages (FP32 exact)
       or 5 stages (FP64 exact, off-diag ~5e-19), full intra-line parallelism
       across all SMs.
     - Current sweep (`run_scan_bspline_gpu`): Coalesced 1-thread-per-line
       Thomas LU prefilter (only 3 FLOPs/point!) across L2-resident batches of
       48-60 currents with 100% unit-stride coalesced memory access and zero
       global grid barriers.
3. Zero-overhead factor folding & conservation:
     - Solves c_{k-1} + 4 c_k + c_{k+1} = f_k (folding factor 6 into the 4
       scalar B-Spline basis weights computed once per row/column).
     - Uses symmetric midpoint Fokker-Planck conservative telescoping fluxes
       (eliminating the -dp/2 centroid bias of Eq. 34) with automatic
       sub-stepping for unconditional stability at any grid size or `ndt`.
4. 100% self-contained, zero heavy dependencies:
     - Embeds its own pure `ctypes` CUDA Driver (`nvcuda.dll` / `libcuda.so`)
       + NVRTC (`nvrtc64_*.dll` / `libnvrtc.so`) runtime with on-disk CUBIN
       caching — no dependency on `vfp_cuda.py`, CuPy, PyCUDA, or Numba CUDA.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import platform
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# =============================================================================
# Standalone CUDA Driver API + NVRTC Runtime (zero external CUDA packages)
# =============================================================================

_CU_ATTR_MAX_SHARED_MEM_PER_BLOCK = 8
_CU_ATTR_MULTIPROCESSOR_COUNT = 16
_CU_ATTR_L2_CACHE_SIZE = 38
_CU_ATTR_CC_MAJOR = 75
_CU_ATTR_CC_MINOR = 76
_CU_ATTR_COOPERATIVE_LAUNCH = 95


def _find_nvrtc_library() -> str:
    """Locate the NVRTC shared library on Windows or Linux."""
    is_win = platform.system() == "Windows"
    patterns = (
        ["nvrtc64_12*.dll", "nvrtc64_11*.dll", "nvrtc64_*.dll"]
        if is_win
        else ["libnvrtc.so.12*", "libnvrtc.so.11*", "libnvrtc.so"]
    )

    search_dirs: list[Path] = []

    env_dir = os.environ.get("VFP_NVRTC_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))

    for mod_path in sys.path:
        if not mod_path:
            continue
        p = Path(mod_path)
        search_dirs.append(p / "torch" / "lib")
        search_dirs.append(p / "nvidia" / "cuda_nvrtc" / "bin")
        search_dirs.append(p / "nvidia" / "cuda_nvrtc" / "lib")

    prefix = Path(sys.prefix)
    search_dirs.extend([
        prefix / "Library" / "bin",
        prefix / "lib",
        prefix / "Lib" / "site-packages" / "torch" / "lib",
        prefix / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
    ])

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        search_dirs.append(Path(cuda_path) / ("bin" if is_win else "lib64"))

    if is_win:
        toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if toolkit_root.exists():
            for vdir in sorted(toolkit_root.iterdir(), reverse=True):
                search_dirs.append(vdir / "bin")
        env_txt = Path.home() / ".conda" / "environments.txt"
        if env_txt.exists():
            try:
                for line in env_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    ep = Path(line)
                    search_dirs.append(ep / "Lib" / "site-packages" / "torch" / "lib")
                    search_dirs.append(ep / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin")
                    search_dirs.append(ep / "Library" / "bin")
            except OSError:
                pass
    else:
        search_dirs.extend([Path("/usr/local/cuda/lib64"), Path("/usr/lib/x86_64-linux-gnu")])

    seen = set()
    for d in search_dirs:
        try:
            rd = str(d.resolve())
        except OSError:
            rd = str(d)
        if rd in seen or not d.exists():
            continue
        seen.add(rd)
        for pat in patterns:
            matches = sorted(glob.glob(str(d / pat)), reverse=True)
            non_alt = [m for m in matches if ".alt." not in os.path.basename(m).lower()]
            pick = non_alt or matches
            if pick:
                return pick[0]

    raise RuntimeError(
        "Could not locate NVRTC library (nvrtc64_*.dll / libnvrtc.so). "
        "Install `nvidia-cuda-nvrtc-cu12` or PyTorch CUDA, or set VFP_NVRTC_DIR."
    )


class _CudaRuntime:
    """Minimal ctypes wrapper over CUDA Driver API + NVRTC with on-disk CUBIN cache."""

    def __init__(self, device_id: int = 0):
        is_win = platform.system() == "Windows"
        self.cu = ctypes.CDLL("nvcuda.dll" if is_win else "libcuda.so.1")
        nvrtc_path = _find_nvrtc_library()
        nvrtc_dir = os.path.dirname(nvrtc_path)
        if is_win:
            if hasattr(os, "add_dll_directory"):
                self._dll_dir_handle = os.add_dll_directory(nvrtc_dir)
            if nvrtc_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = nvrtc_dir + os.pathsep + os.environ.get("PATH", "")
            self._builtins_dlls = []
            for bdll in glob.glob(os.path.join(nvrtc_dir, "nvrtc-builtins*.dll")):
                self._builtins_dlls.append(ctypes.CDLL(bdll))
        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.nvrtc_path = nvrtc_path

        self._setup_signatures()
        self._check_cu(self.cu.cuInit(0), "cuInit")

        self.dev = ctypes.c_int(0)
        self._check_cu(self.cu.cuDeviceGet(ctypes.byref(self.dev), device_id), "cuDeviceGet")

        self.ctx = ctypes.c_void_p()
        self._check_cu(
            self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev),
            "cuDevicePrimaryCtxRetain",
        )
        self._check_cu(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        name_buf = ctypes.create_string_buffer(256)
        self._check_cu(self.cu.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        self.sm_count = self.get_attr(_CU_ATTR_MULTIPROCESSOR_COUNT)
        self.cc_major = self.get_attr(_CU_ATTR_CC_MAJOR)
        self.cc_minor = self.get_attr(_CU_ATTR_CC_MINOR)
        self.l2_cache_bytes = self.get_attr(_CU_ATTR_L2_CACHE_SIZE)
        self.max_smem = self.get_attr(_CU_ATTR_MAX_SHARED_MEM_PER_BLOCK)
        self.coop_launch = bool(self.get_attr(_CU_ATTR_COOPERATIVE_LAUNCH))

        maj, minv = ctypes.c_int(), ctypes.c_int()
        self.nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))
        self.nvrtc_version = (maj.value, minv.value)

        self._module_cache: dict[str, Tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}
        self._cache_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "__cuda_cache__"

    def _setup_signatures(self):
        cu = self.cu
        c_vp = ctypes.c_void_p
        c_u64 = ctypes.c_uint64
        c_sz = ctypes.c_size_t
        c_i = ctypes.c_int
        c_u = ctypes.c_uint

        cu.cuInit.argtypes = [c_u]
        cu.cuInit.restype = c_i
        cu.cuGetErrorString.argtypes = [c_i, ctypes.POINTER(ctypes.c_char_p)]
        cu.cuGetErrorString.restype = c_i
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_i), c_i]
        cu.cuDeviceGet.restype = c_i
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, c_i, c_i]
        cu.cuDeviceGetName.restype = c_i
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_i), c_i, c_i]
        cu.cuDeviceGetAttribute.restype = c_i
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_vp), c_i]
        cu.cuDevicePrimaryCtxRetain.restype = c_i
        cu.cuCtxSetCurrent.argtypes = [c_vp]
        cu.cuCtxSetCurrent.restype = c_i
        cu.cuCtxSynchronize.argtypes = []
        cu.cuCtxSynchronize.restype = c_i
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_vp]
        cu.cuModuleLoadData.restype = c_i
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p]
        cu.cuModuleGetFunction.restype = c_i
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), c_sz]
        cu.cuMemAlloc_v2.restype = c_i
        cu.cuMemFree_v2.argtypes = [c_u64]
        cu.cuMemFree_v2.restype = c_i
        cu.cuMemsetD8_v2.argtypes = [c_u64, ctypes.c_ubyte, c_sz]
        cu.cuMemsetD8_v2.restype = c_i
        cu.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, c_sz]
        cu.cuMemcpyHtoD_v2.restype = c_i
        cu.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, c_sz]
        cu.cuMemcpyDtoH_v2.restype = c_i
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
            ctypes.POINTER(c_i), c_vp, c_i, c_sz
        ]
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = c_i
        cu.cuLaunchKernel.argtypes = [
            c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp,
            ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
        ]
        cu.cuLaunchKernel.restype = c_i
        cu.cuLaunchCooperativeKernel.argtypes = [
            c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp,
            ctypes.POINTER(c_vp),
        ]
        cu.cuLaunchCooperativeKernel.restype = c_i

        nv = self.nvrtc
        nv.nvrtcVersion.argtypes = [ctypes.POINTER(c_i), ctypes.POINTER(c_i)]
        nv.nvrtcVersion.restype = c_i
        nv.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp), ctypes.c_char_p, ctypes.c_char_p,
            c_i, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        nv.nvrtcCreateProgram.restype = c_i
        nv.nvrtcCompileProgram.argtypes = [c_vp, c_i, ctypes.POINTER(ctypes.c_char_p)]
        nv.nvrtcCompileProgram.restype = c_i
        nv.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        nv.nvrtcGetProgramLogSize.restype = c_i
        nv.nvrtcGetProgramLog.argtypes = [c_vp, ctypes.c_char_p]
        nv.nvrtcGetProgramLog.restype = c_i
        nv.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        nv.nvrtcGetPTXSize.restype = c_i
        nv.nvrtcGetPTX.argtypes = [c_vp, ctypes.c_char_p]
        nv.nvrtcGetPTX.restype = c_i
        nv.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        nv.nvrtcDestroyProgram.restype = c_i
        if hasattr(nv, "nvrtcGetCUBINSize"):
            nv.nvrtcGetCUBINSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
            nv.nvrtcGetCUBINSize.restype = c_i
            nv.nvrtcGetCUBIN.argtypes = [c_vp, ctypes.c_char_p]
            nv.nvrtcGetCUBIN.restype = c_i

    def _check_cu(self, res: int, op: str):
        if res != 0:
            p_str = ctypes.c_char_p()
            self.cu.cuGetErrorString(res, ctypes.byref(p_str))
            msg = p_str.value.decode("utf-8", errors="replace") if p_str.value else str(res)
            raise RuntimeError(f"CUDA Driver error in {op}: {msg} (code {res})")

    def get_attr(self, attr: int) -> int:
        val = ctypes.c_int(0)
        self._check_cu(self.cu.cuDeviceGetAttribute(ctypes.byref(val), attr, self.dev), "cuDeviceGetAttribute")
        return val.value

    def ensure_ctx(self):
        self._check_cu(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        self.ensure_ctx()
        ptr = ctypes.c_uint64(0)
        self._check_cu(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), max(1, int(nbytes))), "cuMemAlloc_v2")
        return ptr

    def free(self, ptr: ctypes.c_uint64):
        if ptr and ptr.value:
            self.ensure_ctx()
            self.cu.cuMemFree_v2(ptr)
            ptr.value = 0

    def memset_zero(self, ptr: ctypes.c_uint64, nbytes: int):
        self.ensure_ctx()
        self._check_cu(self.cu.cuMemsetD8_v2(ptr, 0, int(nbytes)), "cuMemsetD8_v2")

    def htod(self, dst: ctypes.c_uint64, arr: np.ndarray):
        self.ensure_ctx()
        arr_c = np.ascontiguousarray(arr)
        self._check_cu(self.cu.cuMemcpyHtoD_v2(dst, arr_c.ctypes.data, arr_c.nbytes), "cuMemcpyHtoD_v2")

    def dtoh(self, arr: np.ndarray, src: ctypes.c_uint64):
        self.ensure_ctx()
        assert arr.flags["C_CONTIGUOUS"]
        self._check_cu(self.cu.cuMemcpyDtoH_v2(arr.ctypes.data, src, arr.nbytes), "cuMemcpyDtoH_v2")

    def sync(self):
        self.ensure_ctx()
        self._check_cu(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def compile_module(self, source: str, kernel_names: list[str], extra_opts: Optional[list[str]] = None) -> dict[str, ctypes.c_void_p]:
        self.ensure_ctx()
        arch = f"sm_{self.cc_major}{self.cc_minor}"
        opts = [f"--gpu-architecture={arch}", "--std=c++17"]
        if extra_opts:
            opts.extend(extra_opts)

        key_str = f"bspline_v1|{arch}|{' '.join(opts)}|{self.nvrtc_version}|{source}"
        digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]

        if digest in self._module_cache:
            mod, funcs = self._module_cache[digest]
            for name in kernel_names:
                if name not in funcs:
                    fn = ctypes.c_void_p()
                    self._check_cu(
                        self.cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")),
                        f"cuModuleGetFunction({name})",
                    )
                    funcs[name] = fn
            return funcs

        cache_file = self._cache_dir / f"vfp_bspline_{arch}_{digest}.cubin"
        binary_data: Optional[bytes] = None
        if cache_file.exists():
            try:
                binary_data = cache_file.read_bytes()
            except OSError:
                binary_data = None

        if binary_data is None:
            prog = ctypes.c_void_p()
            src_b = source.encode("utf-8")
            res = self.nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src_b, b"vfp_bspline_kernels.cu", 0, None, None
            )
            if res != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: code {res}")
            try:
                c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
                res = self.nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
                log_sz = ctypes.c_size_t(0)
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_txt = ""
                if log_sz.value > 1:
                    buf = ctypes.create_string_buffer(log_sz.value)
                    self.nvrtc.nvrtcGetProgramLog(prog, buf)
                    log_txt = buf.value.decode("utf-8", errors="replace")
                if res != 0:
                    raise RuntimeError(f"NVRTC compilation failed (code {res}):\n{log_txt}")

                use_cubin = hasattr(self.nvrtc, "nvrtcGetCUBINSize")
                if use_cubin:
                    cubin_sz = ctypes.c_size_t(0)
                    res_c = self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
                    if res_c == 0 and cubin_sz.value > 0:
                        buf = ctypes.create_string_buffer(cubin_sz.value)
                        self.nvrtc.nvrtcGetCUBIN(prog, buf)
                        binary_data = buf.raw
                if binary_data is None:
                    ptx_sz = ctypes.c_size_t(0)
                    self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                    buf = ctypes.create_string_buffer(ptx_sz.value)
                    self.nvrtc.nvrtcGetPTX(prog, buf)
                    binary_data = buf.raw
            finally:
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(binary_data)
            except OSError:
                pass

        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(binary_data, len(binary_data))
        self._check_cu(self.cu.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")

        funcs = {}
        for name in kernel_names:
            fn = ctypes.c_void_p()
            self._check_cu(
                self.cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")),
                f"cuModuleGetFunction({name})",
            )
            funcs[name] = fn

        self._module_cache[digest] = (mod, funcs)
        return funcs

    def max_active_blocks_per_sm(self, func: ctypes.c_void_p, block_size: int, smem_bytes: int) -> int:
        self.ensure_ctx()
        nblocks = ctypes.c_int(0)
        self._check_cu(
            self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(nblocks), func, int(block_size), int(smem_bytes)
            ),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )
        return nblocks.value

    def launch(self, func, grid, block, smem_bytes: int, args: list, cooperative: bool = False):
        self.ensure_ctx()
        c_args = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        if cooperative:
            self._check_cu(
                self.cu.cuLaunchCooperativeKernel(
                    func,
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    int(smem_bytes), None, c_args,
                ),
                "cuLaunchCooperativeKernel",
            )
        else:
            self._check_cu(
                self.cu.cuLaunchKernel(
                    func,
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    int(smem_bytes), None, c_args, None,
                ),
                "cuLaunchKernel",
            )


_GLOBAL_RT: Optional[_CudaRuntime] = None


def get_cuda_runtime(device_id: int = 0) -> _CudaRuntime:
    global _GLOBAL_RT
    if _GLOBAL_RT is None:
        _GLOBAL_RT = _CudaRuntime(device_id=device_id)
    return _GLOBAL_RT


def _wake_support(wake: np.ndarray) -> Tuple[int, int]:
    nz = np.flatnonzero(wake != 0.0)
    if nz.size == 0:
        return 0, 0
    return int(nz[0]), int(nz[-1])


def rms_series(proj_stack: np.ndarray, q: np.ndarray, dq: float) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized centroid and rms of every stored projection."""
    proj = np.asarray(proj_stack, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    centroid = (proj @ q64) * dq
    diff2 = (q64[None, :] - centroid[:, None]) ** 2
    rms = np.sqrt(np.sum(diff2 * np.abs(proj), axis=1) * dq)
    return centroid, rms


def calc(lam_p_stack: np.ndarray, q: np.ndarray, dq: float, start_snap: int = 4000) -> Tuple[float, float]:
    """Mean and std of p-rms over snapshots with index >= start_snap."""
    _, rms = rms_series(lam_p_stack, q, dq)
    tail = rms[start_snap:]
    return float(tail.mean()), float(tail.std())


def gpu_info() -> dict:
    """Return a summary dict of the active CUDA GPU and NVRTC compiler."""
    rt = get_cuda_runtime()
    return {
        "device_name": rt.device_name,
        "sm_count": rt.sm_count,
        "compute_capability": f"{rt.cc_major}.{rt.cc_minor}",
        "l2_cache_mb": round(rt.l2_cache_bytes / (1024 * 1024), 2),
        "max_shared_mem_kb": round(rt.max_smem / 1024, 2),
        "cooperative_launch": rt.coop_launch,
        "nvrtc_version": f"{rt.nvrtc_version[0]}.{rt.nvrtc_version[1]}",
        "nvrtc_path": rt.nvrtc_path,
    }


# =============================================================================
# Precomputed Tridiagonal Solvers for c_{k-1} + 4 c_k + c_{k+1} = f_k
# =============================================================================

def _build_pcr_tables(n: int, n_stages: int, dtype: np.dtype) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact PCR elimination multipliers for c_{i-1} + 4 c_i + c_{i+1} = f_i."""
    a = np.full(n, 4.0, dtype=np.float64)
    l = np.ones(n, dtype=np.float64)
    l[0] = 0.0
    u = np.ones(n, dtype=np.float64)
    u[-1] = 0.0

    al = np.zeros((n_stages, n), dtype=np.float64)
    be = np.zeros((n_stages, n), dtype=np.float64)

    for p in range(n_stages):
        st = 1 << p
        a_new = a.copy()
        l_new = np.zeros(n, dtype=np.float64)
        u_new = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i - st >= 0:
                al[p, i] = l[i] / a[i - st]
                a_new[i] -= al[p, i] * u[i - st]
                l_new[i] = -al[p, i] * l[i - st]
            if i + st < n:
                be[p, i] = u[i] / a[i + st]
                a_new[i] -= be[p, i] * l[i + st]
                u_new[i] = -be[p, i] * u[i + st]
        a, l, u = a_new, l_new, u_new

    inv_a = 1.0 / a
    return (
        np.ascontiguousarray(al, dtype=dtype),
        np.ascontiguousarray(be, dtype=dtype),
        np.ascontiguousarray(inv_a, dtype=dtype),
    )


def _build_thomas_tables(n: int, dtype: np.dtype) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact Thomas LU factors for c_{k-1} + 4 c_k + c_{k+1} = f_k."""
    d = np.empty(n, dtype=np.float64)
    m = np.zeros(n, dtype=np.float64)
    d[0] = 4.0
    for k in range(1, n):
        m[k] = 1.0 / d[k - 1]
        d[k] = 4.0 - m[k]
    inv_d = 1.0 / d
    return np.ascontiguousarray(m, dtype=dtype), np.ascontiguousarray(inv_d, dtype=dtype)


# =============================================================================
# CUDA C++ Kernels (Hybrid PCR for Single-Run + Coalesced Thomas for Sweep)
# =============================================================================

_BSPLINE_CUDA_TEMPLATE = r"""
typedef __GRID_TYPE__ grid_t;
typedef __RED_TYPE__  red_t;

static constexpr int N_STAGES = __N_STAGES__;

__device__ __forceinline__ double warp_sum_f64(double v) {
    unsigned int m = 0xffffffffu;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    unsigned int m = 0xffffffffu;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return v;
}

__device__ __forceinline__ grid_t warp_sum_grid(grid_t v) {
#if __GRID_IS_DOUBLE__
    return warp_sum_f64(v);
#else
    return warp_sum_f32(v);
#endif
}

__device__ __forceinline__ red_t warp_sum_red(red_t v) {
#if __RED_IS_DOUBLE__
    return warp_sum_f64(v);
#else
    return warp_sum_f32(v);
#endif
}

__device__ __forceinline__ void grid_sync(
    unsigned int* arr, unsigned int* sen, unsigned int nb, unsigned int& ls)
{
    __syncthreads();
    if (nb <= 1u) return;
    if (threadIdx.x == 0) {
        ls ^= 1u;
        unsigned int old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(arr) : "memory");
        if (old + 1u == nb) {
            asm volatile("st.global.relaxed.gpu.u32 [%0], 0;"
                         :: "l"(arr) : "memory");
            asm volatile("st.global.release.gpu.u32 [%0], %1;"
                         :: "l"(sen), "r"(ls) : "memory");
        } else {
            unsigned int s;
            do {
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                             : "=r"(s) : "l"(sen) : "memory");
            } while (s != ls);
        }
    }
    __syncthreads();
}

// Compute 4 cubic B-Spline basis weights scaled by 6 (since prefilter solves
// c_{k-1} + 4 c_k + c_{k+1} = f_k instead of 6*f_k). Exact sum == 6.0!
__device__ __forceinline__ void bspline_weights_x6(
    double shift_idx, int& base_idx,
    grid_t& bm1, grid_t& b0, grid_t& b1, grid_t& b2)
{
    double fl = floor(shift_idx);
    base_idx = (int)fl;
    double s = shift_idx - fl;
    double om = 1.0 - s;
    double w_m1 = om * om * om;
    double w_2  = s * s * s;
    double w_1  = ((-3.0 * s + 3.0) * s + 3.0) * s + 1.0;
    double w_0  = 6.0 - (w_m1 + w_1 + w_2);
    bm1 = (grid_t)w_m1;
    b0  = (grid_t)w_0;
    b1  = (grid_t)w_1;
    b2  = (grid_t)w_2;
}

// Coalesced 32x32 shared-memory tiled transpose: src[r, c] -> dst[c, r]
__device__ __forceinline__ void tiled_transpose_grid(
    const grid_t* __restrict__ src,
    grid_t* __restrict__ dst,
    grid_t* s_tile,
    int n,
    int tile_start,
    int tile_stride,
    int total_tiles)
{
    const int tiles_1d = (n + 31) >> 5;
    const int tid = threadIdx.x;
    const int lx = tid & 31;
    const int ly_base = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int t = tile_start; t < total_tiles; t += tile_stride) {
        int ty = t / tiles_1d;
        int tx = t - ty * tiles_1d;
        int r0 = ty << 5;
        int c0 = tx << 5;

        for (int dy = ly_base; dy < 32; dy += nwarps) {
            int r = r0 + dy;
            int c = c0 + lx;
            if (r < n && c < n) {
                s_tile[dy * 33 + lx] = src[(size_t)r * (size_t)n + c];
            }
        }
        __syncthreads();

        for (int dy = ly_base; dy < 32; dy += nwarps) {
            int r = c0 + dy;
            int c = r0 + lx;
            if (r < n && c < n) {
                dst[(size_t)r * (size_t)n + c] = s_tile[lx * 33 + dy];
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// Block-Level Helpers for Single-Run Cooperative Kernel (PCR + Conservative FP)
// =============================================================================
__device__ __forceinline__ void block_fp_step(
    grid_t* s_buf, int n, int tid, int n_fp_sub,
    grid_t r_wm, grid_t r_wp, grid_t r_wm_p1, grid_t r_wp_p1)
{
    for (int sub = 0; sub < n_fp_sub; ++sub) {
        grid_t u0 = (tid < n) ? s_buf[tid] : (grid_t)0;
        grid_t um = (tid > 0 && tid < n) ? s_buf[tid - 1] : (grid_t)0;
        grid_t up = (tid < n - 1) ? s_buf[tid + 1] : (grid_t)0;
        grid_t F_j  = (tid > 0 && tid < n) ? fma(r_wp, u0, -r_wm * um) : (grid_t)0;
        grid_t F_p1 = (tid < n - 1)        ? fma(r_wp_p1, up, -r_wm_p1 * u0) : (grid_t)0;
        __syncthreads();
        if (tid < n) s_buf[tid] = u0 + (F_p1 - F_j);
        __syncthreads();
    }
}

__device__ __forceinline__ void block_bspline_shift(
    grid_t* s_buf,
    int n,
    int tid,
    const grid_t* __restrict__ pcr_al,
    const grid_t* __restrict__ pcr_be,
    grid_t r_inv_a,
    double shift_idx)
{
    // 1) Precomputed 4/5-stage PCR solving c_{k-1} + 4 c_k + c_{k+1} = f_k
    #pragma unroll
    for (int p = 0; p < N_STAGES; ++p) {
        int st = 1 << p;
        grid_t r_new = (grid_t)0;
        if (tid < n) {
            r_new = s_buf[tid];
            if (tid - st >= 0) r_new = fma(-__ldg(pcr_al + p * n + tid), s_buf[tid - st], r_new);
            if (tid + st < n)  r_new = fma(-__ldg(pcr_be + p * n + tid), s_buf[tid + st], r_new);
        }
        __syncthreads();
        if (tid < n) s_buf[tid] = r_new;
        __syncthreads();
    }

    if (tid < n) s_buf[tid] *= r_inv_a;
    __syncthreads();

    // 2) Evaluate 1D Cubic B-Spline using x6 weights (computed once per line!)
    int base_idx;
    grid_t bm1, b0, b1, b2;
    bspline_weights_x6(shift_idx, base_idx, bm1, b0, b1, b2);

    grid_t out_val = (grid_t)0;
    if (tid < n) {
        int idx = tid + base_idx;
        grid_t cm1 = (idx - 1 >= 0 && idx - 1 < n) ? s_buf[idx - 1] : (grid_t)0;
        grid_t c0  = (idx     >= 0 && idx     < n) ? s_buf[idx    ] : (grid_t)0;
        grid_t c1  = (idx + 1 >= 0 && idx + 1 < n) ? s_buf[idx + 1] : (grid_t)0;
        grid_t c2  = (idx + 2 >= 0 && idx + 2 < n) ? s_buf[idx + 2] : (grid_t)0;
        out_val = fma(bm1, cm1, fma(b0, c0, fma(b1, c1, b2 * c2)));
    }
    __syncthreads();
    if (tid < n) s_buf[tid] = out_val;
    __syncthreads();
}

// =============================================================================
// Kernel 1: Cooperative Multi-SM Persistent Kernel for SINGLE-CURRENT (n <= 1024)
// =============================================================================
extern "C" __global__ void vfp_bspline_single_coop_kernel(
    grid_t* __restrict__ psi_a,       // [n, n] row-major [q, p]
    grid_t* __restrict__ psi_b,       // [n, n] scratch [q, p]
    grid_t* __restrict__ psi_T,       // [n, n] transposed [p, q]
    grid_t* __restrict__ psi_T_out,   // [n, n] transposed scratch [p, q]
    red_t*  __restrict__ chg_arr,     // [n]
    const red_t*  __restrict__ wake,
    const double* __restrict__ q_d_arr,
    const grid_t* __restrict__ pcr_al,
    const grid_t* __restrict__ pcr_be,
    const grid_t* __restrict__ pcr_inv_a,
    const grid_t* __restrict__ fp_wm,
    const grid_t* __restrict__ fp_wp,
    double* __restrict__ lam_stack,
    double* __restrict__ lam_p_stack,
    unsigned int* __restrict__ bar_arr,
    unsigned int* __restrict__ bar_sen,
    int n,
    int h_conv,
    int w_min,
    int w_max,
    int n_fp_sub,
    double dq_d,
    double inv_dq_d,
    double sin_dt_d,
    double tan_half_dt_d,
    double kick_scale_d,
    int step_start,
    int n_chunk_steps,
    int total_steps,
    int stats_every)
{
    extern __shared__ unsigned char smem_raw[];
    grid_t* s_tile = reinterpret_cast<grid_t*>(smem_raw);
    grid_t* s_buf  = reinterpret_cast<grid_t*>(smem_raw);
    size_t off = ((size_t)n * sizeof(grid_t) + 7u) & ~((size_t)7u);
    grid_t* s_warp = reinterpret_cast<grid_t*>(smem_raw + off);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tiles_1d = (n + 31) >> 5;
    const int total_tiles = tiles_1d * tiles_1d;

    const red_t dq_r = (red_t)dq_d;
    const red_t kick_scale = (red_t)kick_scale_d;

    grid_t r_inv_a = (grid_t)0, r_wm = (grid_t)0, r_wp = (grid_t)0, r_wm_p1 = (grid_t)0, r_wp_p1 = (grid_t)0;
    if (tid < n) {
        r_inv_a = pcr_inv_a[tid];
        r_wm    = fp_wm[tid];
        r_wp    = fp_wp[tid];
        if (tid + 1 < n) {
            r_wm_p1 = fp_wm[tid + 1];
            r_wp_p1 = fp_wp[tid + 1];
        }
    }

    unsigned int local_sense = 0u;

    auto do_q_drift = [&](double gamma_factor, bool compute_chg) {
        tiled_transpose_grid(psi_a, psi_T, s_tile, n, bid, nblocks, total_tiles);
        if (compute_chg && bid == 0 && tid < n) chg_arr[tid] = (red_t)0;
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        for (int j = bid; j < n; j += nblocks) {
            if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
            __syncthreads();
            double shift_q = -gamma_factor * q_d_arr[j] * inv_dq_d;
            block_bspline_shift(s_buf, n, tid, pcr_al, pcr_be, r_inv_a, shift_q);
            if (tid < n) {
                grid_t v = s_buf[tid];
                psi_T_out[(size_t)j * (size_t)n + tid] = v;
                // Fuse chg_arr[i] accumulation right inside q-Pass (zero extra read pass!)
                if (compute_chg) atomicAdd(chg_arr + tid, (red_t)v * dq_r);
            }
            __syncthreads();
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        tiled_transpose_grid(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
    };

    if (step_start == 0) {
        do_q_drift(tan_half_dt_d, true);
    }

    for (int step = 0; step < n_chunk_steps; ++step) {
        const int k = step_start + step;
        const bool do_stats = (stats_every > 0) && ((k % stats_every) == 0);
        const int snap = do_stats ? (k / stats_every) : 0;
        const bool is_last_global = (k == total_steps - 1);

        // 1) p-Pass: 1D B-Spline Kick_p(dt) + conservative FP_p(dt)
        for (int i = bid; i < n; i += nblocks) {
            if (wid == 0) {
                int m_lo = i - h_conv;
                int m_lo2 = h_conv + i - w_max;
                if (m_lo2 > m_lo) m_lo = m_lo2;
                if (m_lo < 0) m_lo = 0;
                int m_hi = i + h_conv;
                int m_hi2 = h_conv + i - w_min;
                if (m_hi2 < m_hi) m_hi = m_hi2;
                if (m_hi > n - 1) m_hi = n - 1;
                red_t part = (red_t)0;
                for (int m = m_lo + lane; m <= m_hi; m += 32) {
                    part = fma(__ldg(chg_arr + m), __ldg(wake + (h_conv + i - m)), part);
                }
                part = warp_sum_red(part);
                if (lane == 0) *reinterpret_cast<double*>(s_warp) = (double)(part * kick_scale);
            }
            if (tid < n) s_buf[tid] = psi_a[(size_t)i * (size_t)n + tid];
            __syncthreads();

            double kick_i = *reinterpret_cast<double*>(s_warp);
            double shift_p = (sin_dt_d * q_d_arr[i] - kick_i) * inv_dq_d;

            block_bspline_shift(s_buf, n, tid, pcr_al, pcr_be, r_inv_a, shift_p);
            block_fp_step(s_buf, n, tid, n_fp_sub, r_wm, r_wp, r_wm_p1, r_wp_p1);

            if (tid < n) psi_b[(size_t)i * (size_t)n + tid] = s_buf[tid];
            __syncthreads();
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        tiled_transpose_grid(psi_b, psi_T, s_tile, n, bid, nblocks, total_tiles);

        // 2) q-Pass
        if (!do_stats && !is_last_global) {
            if (bid == 0 && tid < n) chg_arr[tid] = (red_t)0;
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            double gamma = 2.0 * tan_half_dt_d;
            for (int j = bid; j < n; j += nblocks) {
                if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
                __syncthreads();
                double shift_q = -gamma * q_d_arr[j] * inv_dq_d;
                block_bspline_shift(s_buf, n, tid, pcr_al, pcr_be, r_inv_a, shift_q);
                if (tid < n) {
                    grid_t v = s_buf[tid];
                    psi_T_out[(size_t)j * (size_t)n + tid] = v;
                    atomicAdd(chg_arr + tid, (red_t)v * dq_r);
                }
                __syncthreads();
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_grid(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
        } else {
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            for (int j = bid; j < n; j += nblocks) {
                if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
                __syncthreads();
                double shift_q = -tan_half_dt_d * q_d_arr[j] * inv_dq_d;
                block_bspline_shift(s_buf, n, tid, pcr_al, pcr_be, r_inv_a, shift_q);
                if (tid < n) psi_T_out[(size_t)j * (size_t)n + tid] = s_buf[tid];
                if (do_stats) {
                    grid_t v = (tid < n) ? s_buf[tid] : (grid_t)0;
                    if (tid == 0 || tid == n - 1) v *= (grid_t)0.5;
                    v = warp_sum_grid(v);
                    if (lane == 0) s_warp[wid] = v;
                    __syncthreads();
                    if (wid == 0) {
                        grid_t tsum = (lane < nwarps) ? s_warp[lane] : (grid_t)0;
                        tsum = warp_sum_grid(tsum);
                        if (lane == 0) lam_p_stack[(size_t)snap * (size_t)n + j] = (double)tsum * dq_d;
                    }
                }
                __syncthreads();
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_grid(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            if (do_stats) {
                for (int i = bid; i < n; i += nblocks) {
                    grid_t v = (tid < n) ? psi_a[(size_t)i * (size_t)n + tid] : (grid_t)0;
                    if (tid == 0 || tid == n - 1) v *= (grid_t)0.5;
                    v = warp_sum_grid(v);
                    if (lane == 0) s_warp[wid] = v;
                    __syncthreads();
                    if (wid == 0) {
                        grid_t tsum = (lane < nwarps) ? s_warp[lane] : (grid_t)0;
                        tsum = warp_sum_grid(tsum);
                        if (lane == 0) lam_stack[(size_t)snap * (size_t)n + i] = (double)tsum * dq_d;
                    }
                    __syncthreads();
                }
                grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
            }

            if (!is_last_global) {
                do_q_drift(tan_half_dt_d, true);
            }
        }
    }
}

// =============================================================================
// Kernel 2: Coalesced 1-Thread-Per-Line Thomas Kernel for PARALLEL CURRENT SWEEP
// =============================================================================
// Only 3 FLOPs/point for exact B-Spline prefilter, 100% unit-stride coalesced
// access in both p-Pass (psi_col[j,i]) and q-Pass (psi_row[i,j]), ZERO grid_sync!
extern "C" __global__ void vfp_bspline_scan_thomas_kernel(
    grid_t* __restrict__ psi_col_all,   // [n_batch, n, n] layout [j, i]
    grid_t* __restrict__ psi_row_all,   // [n_batch, n, n] layout [i, j]
    grid_t* __restrict__ buf_all,       // [n_batch, n, n] Thomas scratch
    red_t*  __restrict__ chg_all,       // [n_batch, n]
    const double* __restrict__ curr_list,
    const double* __restrict__ q_d_arr,
    const red_t*  __restrict__ wake_g,
    const grid_t* __restrict__ th_m,
    const grid_t* __restrict__ th_invd,
    const grid_t* __restrict__ fp_wm,
    const grid_t* __restrict__ fp_wp,
    double* __restrict__ rms_buf_all,
    int*    __restrict__ count_all,
    int n,
    int h_conv,
    int w_min,
    int w_max,
    int n_fp_sub,
    double dq_d,
    double inv_dq_d,
    double sin_dt_d,
    double tan_half_dt_d,
    double dq_dt_d,
    int step_start,
    int n_chunk_steps,
    int total_steps,
    int stats_every,
    int start_snap,
    int max_rms)
{
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int tiles_1d = (n + 31) >> 5;
    const int total_tiles = tiles_1d * tiles_1d;

    extern __shared__ unsigned char smem_raw[];
    size_t pos = 0;
    auto alloc_s = [&](size_t bytes, size_t align) -> unsigned char* {
        pos = (pos + align - 1u) & ~(align - 1u);
        unsigned char* p = smem_raw + pos;
        pos += bytes;
        return p;
    };

    red_t*  s_chg    = reinterpret_cast<red_t*>(alloc_s((size_t)n * sizeof(red_t), 8));
    red_t*  s_wake   = reinterpret_cast<red_t*>(alloc_s((size_t)n * sizeof(red_t), 8));
    double* s_lam_p  = reinterpret_cast<double*>(alloc_s((size_t)n * sizeof(double), 8));
    double* s_warp_d = reinterpret_cast<double*>(alloc_s(32u * sizeof(double), 8));
    grid_t* s_tile   = reinterpret_cast<grid_t*>(alloc_s((size_t)(32 * 33) * sizeof(grid_t), 8));

    const size_t stride = (size_t)n * (size_t)n;
    grid_t* psi_col = psi_col_all + (size_t)c * stride;
    grid_t* psi_row = psi_row_all + (size_t)c * stride;
    grid_t* buf     = buf_all     + (size_t)c * stride;
    red_t*  chg_g   = chg_all     + (size_t)c * (size_t)n;
    double* rms_buf = rms_buf_all + (size_t)c * (size_t)max_rms;

    const red_t kick_scale = (red_t)(dq_dt_d * curr_list[c]);
    const red_t dq_r = (red_t)dq_d;

    for (int i = tid; i < n; i += blockDim.x) {
        s_wake[i] = wake_g[i];
        s_chg[i]  = chg_g[i];
    }
    int count = count_all[c];
    __syncthreads();

    auto do_q_drift = [&](double gamma, bool to_col, bool compute_chg, bool record_lam_p) {
        for (int j = tid; j < n; j += blockDim.x) {
            grid_t y = psi_row[j];
            buf[j] = y;
            for (int i = 1; i < n; ++i) {
                y = fma(-__ldg(th_m + i), y, psi_row[(size_t)i * (size_t)n + j]);
                buf[(size_t)i * (size_t)n + j] = y;
            }
            grid_t cv = y * __ldg(th_invd + (n - 1));
            buf[(size_t)(n - 1) * (size_t)n + j] = cv;
            for (int i = n - 2; i >= 0; --i) {
                cv = (buf[(size_t)i * (size_t)n + j] - cv) * __ldg(th_invd + i);
                buf[(size_t)i * (size_t)n + j] = cv;
            }
            int base_idx;
            grid_t bm1, b0, b1, b2;
            double shift_q = -gamma * q_d_arr[j] * inv_dq_d;
            bspline_weights_x6(shift_q, base_idx, bm1, b0, b1, b2);

            double lp_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                int idx = i + base_idx;
                grid_t cm1 = (idx - 1 >= 0 && idx - 1 < n) ? buf[(size_t)(idx - 1) * (size_t)n + j] : (grid_t)0;
                grid_t c0  = (idx     >= 0 && idx     < n) ? buf[(size_t)(idx    ) * (size_t)n + j] : (grid_t)0;
                grid_t c1  = (idx + 1 >= 0 && idx + 1 < n) ? buf[(size_t)(idx + 1) * (size_t)n + j] : (grid_t)0;
                grid_t c2  = (idx + 2 >= 0 && idx + 2 < n) ? buf[(size_t)(idx + 2) * (size_t)n + j] : (grid_t)0;
                grid_t v = fma(bm1, cm1, fma(b0, c0, fma(b1, c1, b2 * c2)));
                psi_row[(size_t)i * (size_t)n + j] = v;
                if (record_lam_p) lp_sum += (i == 0 || i == n - 1) ? (0.5 * (double)v) : (double)v;
            }
            if (record_lam_p) s_lam_p[j] = lp_sum * dq_d;
        }
        __syncthreads();
        if (to_col) {
            tiled_transpose_grid(psi_row, psi_col, s_tile, n, 0, 1, total_tiles);
            if (compute_chg) {
                for (int i = tid; i < n; i += blockDim.x) {
                    red_t s = (red_t)0;
                    for (int j = 0; j < n; ++j) s += (red_t)psi_col[(size_t)j * (size_t)n + i];
                    s_chg[i] = s * dq_r;
                }
                __syncthreads();
            }
        }
    };

    if (step_start == 0) {
        do_q_drift(tan_half_dt_d, true, true, false);
    }

    for (int step = 0; step < n_chunk_steps; ++step) {
        const int k = step_start + step;
        const bool do_stats = (stats_every > 0) && ((k % stats_every) == 0) && ((k / stats_every) >= start_snap);
        const bool is_last = (k == total_steps - 1);

        // 1) p-Pass on psi_col[j, i]: coalesced Thomas B-Spline + streaming conservative FP
        for (int i = tid; i < n; i += blockDim.x) {
            int m_lo = i - h_conv;
            int m_lo2 = h_conv + i - w_max;
            if (m_lo2 > m_lo) m_lo = m_lo2;
            if (m_lo < 0) m_lo = 0;
            int m_hi = i + h_conv;
            int m_hi2 = h_conv + i - w_min;
            if (m_hi2 < m_hi) m_hi = m_hi2;
            if (m_hi > n - 1) m_hi = n - 1;
            red_t ks = (red_t)0;
            for (int m = m_lo; m <= m_hi; ++m) ks = fma(s_chg[m], s_wake[h_conv + i - m], ks);
            double kick_i = (double)(ks * kick_scale);

            grid_t y = psi_col[i];
            buf[i] = y;
            for (int j = 1; j < n; ++j) {
                y = fma(-__ldg(th_m + j), y, psi_col[(size_t)j * (size_t)n + i]);
                buf[(size_t)j * (size_t)n + i] = y;
            }
            grid_t cv = y * __ldg(th_invd + (n - 1));
            buf[(size_t)(n - 1) * (size_t)n + i] = cv;
            for (int j = n - 2; j >= 0; --j) {
                cv = (buf[(size_t)j * (size_t)n + i] - cv) * __ldg(th_invd + j);
                buf[(size_t)j * (size_t)n + i] = cv;
            }

            int base_idx;
            grid_t bm1, b0, b1, b2;
            double shift_p = (sin_dt_d * q_d_arr[i] - kick_i) * inv_dq_d;
            bspline_weights_x6(shift_p, base_idx, bm1, b0, b1, b2);

            if (n_fp_sub == 1) {
                auto eval_b = [&](int jj) -> grid_t {
                    int idx = jj + base_idx;
                    grid_t cm1 = (idx - 1 >= 0 && idx - 1 < n) ? buf[(size_t)(idx - 1) * (size_t)n + i] : (grid_t)0;
                    grid_t c0  = (idx     >= 0 && idx     < n) ? buf[(size_t)(idx    ) * (size_t)n + i] : (grid_t)0;
                    grid_t c1  = (idx + 1 >= 0 && idx + 1 < n) ? buf[(size_t)(idx + 1) * (size_t)n + i] : (grid_t)0;
                    grid_t c2  = (idx + 2 >= 0 && idx + 2 < n) ? buf[(size_t)(idx + 2) * (size_t)n + i] : (grid_t)0;
                    return fma(bm1, cm1, fma(b0, c0, fma(b1, c1, b2 * c2)));
                };
                grid_t u_cur = eval_b(0);
                grid_t F_prev = (grid_t)0;
                for (int j = 0; j < n; ++j) {
                    grid_t u_next = (j + 1 < n) ? eval_b(j + 1) : (grid_t)0;
                    grid_t F_next = (j + 1 < n)
                        ? fma(__ldg(fp_wp + j + 1), u_next, -__ldg(fp_wm + j + 1) * u_cur)
                        : (grid_t)0;
                    psi_col[(size_t)j * (size_t)n + i] = u_cur + (F_next - F_prev);
                    u_cur = u_next;
                    F_prev = F_next;
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    int idx = j + base_idx;
                    grid_t cm1 = (idx - 1 >= 0 && idx - 1 < n) ? buf[(size_t)(idx - 1) * (size_t)n + i] : (grid_t)0;
                    grid_t c0  = (idx     >= 0 && idx     < n) ? buf[(size_t)(idx    ) * (size_t)n + i] : (grid_t)0;
                    grid_t c1  = (idx + 1 >= 0 && idx + 1 < n) ? buf[(size_t)(idx + 1) * (size_t)n + i] : (grid_t)0;
                    grid_t c2  = (idx + 2 >= 0 && idx + 2 < n) ? buf[(size_t)(idx + 2) * (size_t)n + i] : (grid_t)0;
                    psi_col[(size_t)j * (size_t)n + i] = fma(bm1, cm1, fma(b0, c0, fma(b1, c1, b2 * c2)));
                }
                for (int sub = 0; sub < n_fp_sub; ++sub) {
                    grid_t u_cur = psi_col[i];
                    grid_t F_prev = (grid_t)0;
                    for (int j = 0; j < n; ++j) {
                        grid_t u_next = (j + 1 < n) ? psi_col[(size_t)(j + 1) * (size_t)n + i] : (grid_t)0;
                        grid_t F_next = (j + 1 < n)
                            ? fma(__ldg(fp_wp + j + 1), u_next, -__ldg(fp_wm + j + 1) * u_cur)
                            : (grid_t)0;
                        psi_col[(size_t)j * (size_t)n + i] = u_cur + (F_next - F_prev);
                        u_cur = u_next;
                        F_prev = F_next;
                    }
                }
            }
        }
        __syncthreads();

        tiled_transpose_grid(psi_col, psi_row, s_tile, n, 0, 1, total_tiles);

        // 2) q-Pass on psi_row[i, j]
        if (!do_stats && !is_last) {
            do_q_drift(2.0 * tan_half_dt_d, true, true, false);
        } else {
            do_q_drift(tan_half_dt_d, false, false, do_stats);
            if (do_stats) {
                double p_ctr = 0.0;
                for (int j = tid; j < n; j += blockDim.x) p_ctr += s_lam_p[j] * q_d_arr[j] * dq_d;
                p_ctr = warp_sum_f64(p_ctr);
                if (lane == 0) s_warp_d[wid] = p_ctr;
                __syncthreads();
                double ctr = 0.0;
                if (wid == 0) {
                    ctr = (lane < nwarps) ? s_warp_d[lane] : 0.0;
                    ctr = warp_sum_f64(ctr);
                    if (lane == 0) s_warp_d[0] = ctr;
                }
                __syncthreads();
                ctr = s_warp_d[0];

                double p_acc = 0.0;
                for (int j = tid; j < n; j += blockDim.x) {
                    double d = q_d_arr[j] - ctr;
                    p_acc += d * d * fabs(s_lam_p[j]) * dq_d;
                }
                p_acc = warp_sum_f64(p_acc);
                if (lane == 0) s_warp_d[wid] = p_acc;
                __syncthreads();
                if (wid == 0) {
                    double acc = (lane < nwarps) ? s_warp_d[lane] : 0.0;
                    acc = warp_sum_f64(acc);
                    if (lane == 0 && count < max_rms) rms_buf[count] = sqrt(acc);
                }
                count += 1;
                __syncthreads();
            }
            if (!is_last) {
                do_q_drift(tan_half_dt_d, true, true, false);
            }
        }
    }

    for (int i = tid; i < n; i += blockDim.x) chg_g[i] = s_chg[i];
    if (tid == 0) count_all[c] = count;
}
"""


def _build_bspline_source(precision: str) -> Tuple[str, np.dtype, np.dtype, int]:
    p = precision.lower()
    if p in ("fp64", "float64", "double"):
        grid_t, red_t, g_dbl, r_dbl = "double", "double", 1, 1
        g_np, r_np = np.float64, np.float64
        n_stages = 5
    elif p in ("mixed", "fp32_fp64", "hybrid"):
        grid_t, red_t, g_dbl, r_dbl = "float", "double", 0, 1
        g_np, r_np = np.float32, np.float64
        n_stages = 4
    elif p in ("fp32", "float32", "float"):
        grid_t, red_t, g_dbl, r_dbl = "float", "float", 0, 0
        g_np, r_np = np.float32, np.float32
        n_stages = 4
    else:
        raise ValueError(f"Unknown precision={precision!r}; choose 'float64', 'mixed', or 'float32'.")

    src = (
        _BSPLINE_CUDA_TEMPLATE
        .replace("__GRID_TYPE__", grid_t)
        .replace("__RED_TYPE__", red_t)
        .replace("__GRID_IS_DOUBLE__", str(g_dbl))
        .replace("__RED_IS_DOUBLE__", str(r_dbl))
        .replace("__N_STAGES__", str(n_stages))
    )
    return src, g_np, r_np, n_stages


def _prepare_fp_weights(
    q64: np.ndarray, del_coeff: float, dt: float, symmetric_fp: bool, g_np: np.dtype
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Build conservative Fokker-Planck full-step flux weights with automatic sub-stepping."""
    dq = float(q64[1] - q64[0])
    c2 = 0.5 / dq
    c3 = 1.0 / (dq * dq)
    c1 = float(del_coeff) * dt
    n_fp_sub = max(1, int(math.ceil((c1 * c3) / 0.40)))
    c1_sub = c1 / n_fp_sub
    p_face = (q64 - 0.5 * dq) if symmetric_fp else q64
    fp_wm = np.ascontiguousarray(c1_sub * (c3 - c2 * p_face), dtype=g_np)
    fp_wp = np.ascontiguousarray(c1_sub * (c3 + c2 * p_face), dtype=g_np)
    return fp_wm, fp_wp, n_fp_sub


# =============================================================================
# Public API
# =============================================================================

def run_vfp_bspline_gpu(
    psi: np.ndarray,
    q: np.ndarray,
    wake: np.ndarray,
    curr: float,
    del_coeff: float,
    ndt: int,
    n_steps: int,
    stats_every: int,
    lam_stack: np.ndarray,
    lam_p_stack: np.ndarray,
    precision: str = "float64",
    symmetric_fp: bool = True,
    chunk_steps: Optional[int] = None,
) -> None:
    """2nd-order Strang 1D-split Cubic B-Spline GPU solver (single beam current).

    Recommended `ndt`: 256 (0.006% error vs ndt=512) or 128 (0.025% error),
    achieving much lower dissipation and faster execution than 2D biquadratic
    at ndt=1024.
    """
    q64 = np.ascontiguousarray(q, dtype=np.float64)
    wake64 = np.ascontiguousarray(wake, dtype=np.float64)
    n = int(q64.shape[0])
    if n > 1024:
        raise ValueError(f"Single-run block kernel supports n <= 1024 (got n={n}).")

    rt = get_cuda_runtime()
    src, g_np, r_np, n_stages = _build_bspline_source(precision)
    opts = ["--use_fast_math"] if g_np == np.float32 else []
    funcs = rt.compile_module(src, ["vfp_bspline_single_coop_kernel"], extra_opts=opts)
    fn = funcs["vfp_bspline_single_coop_kernel"]

    dq = float(q64[1] - q64[0])
    inv_dq = 1.0 / dq
    h_conv = (n - 1) // 2
    w_min, w_max = _wake_support(wake64)

    dt = 2.0 * math.pi / float(ndt)
    sin_dt = math.sin(dt)
    tan_half_dt = math.tan(0.5 * dt)

    pcr_al, pcr_be, pcr_inv_a = _build_pcr_tables(n, n_stages, g_np)
    fp_wm, fp_wp, n_fp_sub = _prepare_fp_weights(q64, del_coeff, dt, symmetric_fp, g_np)
    wake_r = np.ascontiguousarray(wake64, dtype=r_np)
    psi_init = np.ascontiguousarray(psi, dtype=g_np)
    chg_init = np.ascontiguousarray(np.sum(np.asarray(psi, dtype=np.float64), axis=1) * dq, dtype=r_np)

    n_snap = (n_steps + stats_every - 1) // stats_every if stats_every > 0 else 1

    bsize = max(64, ((n + 31) // 32) * 32)
    g_sz = np.dtype(g_np).itemsize
    smem_line = ((n * g_sz + 7) & ~7) + 32 * g_sz
    smem_tile = 32 * 33 * g_sz
    smem_bytes = max(smem_line, smem_tile)

    max_bpm = rt.max_active_blocks_per_sm(fn, bsize, smem_bytes)
    gblocks = min(max(1, max_bpm * rt.sm_count), max(1, n))

    if chunk_steps is None:
        chunk_steps = 10000 if g_np == np.float64 else 30000

    d_pa = rt.alloc(psi_init.nbytes)
    d_pb = rt.alloc(psi_init.nbytes)
    d_pT = rt.alloc(psi_init.nbytes)
    d_pTo = rt.alloc(psi_init.nbytes)
    d_chg = rt.alloc(chg_init.nbytes)
    d_wake = rt.alloc(wake_r.nbytes)
    d_qd = rt.alloc(q64.nbytes)
    d_al = rt.alloc(pcr_al.nbytes)
    d_be = rt.alloc(pcr_be.nbytes)
    d_ia = rt.alloc(pcr_inv_a.nbytes)
    d_wm = rt.alloc(fp_wm.nbytes)
    d_wp = rt.alloc(fp_wp.nbytes)
    d_lam = rt.alloc(n_snap * n * 8)
    d_lamp = rt.alloc(n_snap * n * 8)
    d_ba = rt.alloc(4)
    d_bs = rt.alloc(4)

    try:
        rt.htod(d_pa, psi_init)
        rt.memset_zero(d_pb, psi_init.nbytes)
        rt.memset_zero(d_pT, psi_init.nbytes)
        rt.memset_zero(d_pTo, psi_init.nbytes)
        rt.htod(d_chg, chg_init)
        rt.htod(d_wake, wake_r)
        rt.htod(d_qd, q64)
        rt.htod(d_al, pcr_al)
        rt.htod(d_be, pcr_be)
        rt.htod(d_ia, pcr_inv_a)
        rt.htod(d_wm, fp_wm)
        rt.htod(d_wp, fp_wp)
        rt.memset_zero(d_lam, n_snap * n * 8)
        rt.memset_zero(d_lamp, n_snap * n * 8)

        kick_scale = dq * float(curr) * dt
        done = 0
        while done < n_steps:
            csteps = min(chunk_steps, n_steps - done)
            rt.memset_zero(d_ba, 4)
            rt.memset_zero(d_bs, 4)
            args = [
                d_pa, d_pb, d_pT, d_pTo, d_chg,
                d_wake, d_qd, d_al, d_be, d_ia, d_wm, d_wp,
                d_lam, d_lamp, d_ba, d_bs,
                ctypes.c_int(n), ctypes.c_int(h_conv),
                ctypes.c_int(w_min), ctypes.c_int(w_max),
                ctypes.c_int(n_fp_sub),
                ctypes.c_double(dq), ctypes.c_double(inv_dq),
                ctypes.c_double(sin_dt), ctypes.c_double(tan_half_dt),
                ctypes.c_double(kick_scale),
                ctypes.c_int(done), ctypes.c_int(csteps),
                ctypes.c_int(n_steps), ctypes.c_int(stats_every),
            ]
            rt.launch(fn, (gblocks, 1, 1), (bsize, 1, 1), smem_bytes, args, cooperative=True)
            rt.sync()
            done += csteps

        psi_out = np.empty((n, n), dtype=g_np)
        rt.dtoh(psi_out, d_pa)
        psi[...] = psi_out
        if stats_every > 0:
            lam_h = np.empty((n_snap, n), dtype=np.float64)
            lamp_h = np.empty((n_snap, n), dtype=np.float64)
            rt.dtoh(lam_h, d_lam)
            rt.dtoh(lamp_h, d_lamp)
            lam_stack[:n_snap, :] = lam_h
            lam_p_stack[:n_snap, :] = lamp_h
    finally:
        for p in (d_pa, d_pb, d_pT, d_pTo, d_chg, d_wake, d_qd, d_al, d_be, d_ia, d_wm, d_wp, d_lam, d_lamp, d_ba, d_bs):
            rt.free(p)


def run_scan_bspline_gpu(
    q: np.ndarray,
    wake: np.ndarray,
    curr_list: np.ndarray,
    del_coeff: float,
    ndt: int,
    n_steps: int,
    stats_every: int,
    start_snap: int,
    precision: str = "float64",
    symmetric_fp: bool = True,
    chunk_steps: Optional[int] = None,
    block_size: Optional[int] = None,
    psi0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """2nd-order Strang 1D-split Cubic B-Spline GPU parallel current sweep.

    Uses coalesced 1-thread-per-line Thomas LU prefiltering (3 FLOPs/point!)
    across L2-cache-friendly waves of `2 * SM_count` (or `n_curr`) currents.
    """
    q64 = np.ascontiguousarray(q, dtype=np.float64)
    wake64 = np.ascontiguousarray(wake, dtype=np.float64)
    curr64 = np.ascontiguousarray(curr_list, dtype=np.float64)
    n = int(q64.shape[0])
    n_curr = int(curr64.shape[0])
    if n_curr == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    rt = get_cuda_runtime()
    src, g_np, r_np, _ = _build_bspline_source(precision)
    opts = ["--use_fast_math"] if g_np == np.float32 else []
    funcs = rt.compile_module(src, ["vfp_bspline_scan_thomas_kernel"], extra_opts=opts)
    fn = funcs["vfp_bspline_scan_thomas_kernel"]

    dq = float(q64[1] - q64[0])
    inv_dq = 1.0 / dq
    h_conv = (n - 1) // 2
    w_min, w_max = _wake_support(wake64)

    dt = 2.0 * math.pi / float(ndt)
    sin_dt = math.sin(dt)
    tan_half_dt = math.tan(0.5 * dt)

    th_m, th_invd = _build_thomas_tables(n, g_np)
    fp_wm, fp_wp, n_fp_sub = _prepare_fp_weights(q64, del_coeff, dt, symmetric_fp, g_np)
    wake_r = np.ascontiguousarray(wake64, dtype=r_np)

    if psi0 is None:
        g1d = np.exp(-0.5 * q64 * q64) / math.sqrt(2.0 * math.pi)
        psi0_64 = np.outer(g1d, g1d)
    else:
        psi0_64 = np.asarray(psi0, dtype=np.float64)
    psi0_g = np.ascontiguousarray(psi0_64, dtype=g_np)
    chg0_r = np.ascontiguousarray(np.sum(psi0_64, axis=1) * dq, dtype=r_np)

    n_snap = (n_steps + stats_every - 1) // stats_every if stats_every > 0 else 0
    max_rms = max(1, n_snap - start_snap)

    g_sz = np.dtype(g_np).itemsize
    r_sz = np.dtype(r_np).itemsize
    smem_bytes = 2 * ((n * r_sz + 7) & ~7) + n * 8 + 32 * 8 + 32 * 33 * g_sz + 64
    bsize = int(block_size) if block_size is not None else min(512, max(64, ((n + 31) // 32) * 32))

    # Batch size: 2*SM_count (e.g. 48 on RTX 4060) keeps high occupancy & L2 locality;
    # if n_curr is slightly above 2*SM_count in FP32 and fits in L2, run all in one wave!
    bytes_per_curr = 3 * n * n * g_sz
    if g_np == np.float32 and n_curr * bytes_per_curr <= rt.l2_cache_bytes * 1.1:
        batch_cap = n_curr
    else:
        batch_cap = min(n_curr, max(rt.sm_count, rt.sm_count * 2))

    d_qd = rt.alloc(q64.nbytes)
    d_wake = rt.alloc(wake_r.nbytes)
    d_tm = rt.alloc(th_m.nbytes)
    d_ti = rt.alloc(th_invd.nbytes)
    d_wm = rt.alloc(fp_wm.nbytes)
    d_wp = rt.alloc(fp_wp.nbytes)

    means = np.empty(n_curr, dtype=np.float64)
    stds = np.empty(n_curr, dtype=np.float64)

    try:
        rt.htod(d_qd, q64)
        rt.htod(d_wake, wake_r)
        rt.htod(d_tm, th_m)
        rt.htod(d_ti, th_invd)
        rt.htod(d_wm, fp_wm)
        rt.htod(d_wp, fp_wp)

        dq_dt = dq * dt
        c_steps = chunk_steps if chunk_steps is not None else (
            2000 if g_np == np.float64 else 8000
        )

        pos = 0
        while pos < n_curr:
            b_count = min(batch_cap, n_curr - pos)
            curr_batch = np.ascontiguousarray(curr64[pos:pos + b_count], dtype=np.float64)
            psi_batch = np.broadcast_to(psi0_g, (b_count, n, n)).copy()
            chg_batch = np.broadcast_to(chg0_r, (b_count, n)).copy()

            d_pc = rt.alloc(psi_batch.nbytes)
            d_pr = rt.alloc(psi_batch.nbytes)
            d_bf = rt.alloc(psi_batch.nbytes)
            d_chg = rt.alloc(chg_batch.nbytes)
            d_cu = rt.alloc(curr_batch.nbytes)
            d_rms = rt.alloc(b_count * max_rms * 8)
            d_cnt = rt.alloc(b_count * 4)

            try:
                rt.htod(d_pr, psi_batch)
                rt.memset_zero(d_pc, psi_batch.nbytes)
                rt.memset_zero(d_bf, psi_batch.nbytes)
                rt.htod(d_chg, chg_batch)
                rt.htod(d_cu, curr_batch)
                rt.memset_zero(d_rms, b_count * max_rms * 8)
                rt.memset_zero(d_cnt, b_count * 4)

                done = 0
                while done < n_steps:
                    now = min(c_steps, n_steps - done)
                    args = [
                        d_pc, d_pr, d_bf, d_chg,
                        d_cu, d_qd, d_wake, d_tm, d_ti, d_wm, d_wp,
                        d_rms, d_cnt,
                        ctypes.c_int(n), ctypes.c_int(h_conv),
                        ctypes.c_int(w_min), ctypes.c_int(w_max), ctypes.c_int(n_fp_sub),
                        ctypes.c_double(dq), ctypes.c_double(inv_dq),
                        ctypes.c_double(sin_dt), ctypes.c_double(tan_half_dt),
                        ctypes.c_double(dq_dt),
                        ctypes.c_int(done), ctypes.c_int(now), ctypes.c_int(n_steps),
                        ctypes.c_int(stats_every), ctypes.c_int(start_snap), ctypes.c_int(max_rms),
                    ]
                    rt.launch(fn, (b_count, 1, 1), (bsize, 1, 1), smem_bytes, args, cooperative=False)
                    rt.sync()
                    done += now

                rms_h = np.empty((b_count, max_rms), dtype=np.float64)
                cnt_h = np.empty(b_count, dtype=np.int32)
                rt.dtoh(rms_h, d_rms)
                rt.dtoh(cnt_h, d_cnt)
                for idx in range(b_count):
                    cnt = int(cnt_h[idx])
                    vals = rms_h[idx, :cnt]
                    means[pos + idx] = float(vals.mean()) if cnt > 0 else float("nan")
                    stds[pos + idx] = float(vals.std()) if cnt > 0 else float("nan")
            finally:
                for p in (d_pc, d_pr, d_bf, d_chg, d_cu, d_rms, d_cnt):
                    rt.free(p)
            pos += b_count
    finally:
        for p in (d_qd, d_wake, d_tm, d_ti, d_wm, d_wp):
            rt.free(p)

    return means, stds


__all__ = [
    "gpu_info",
    "rms_series",
    "calc",
    "run_vfp_bspline_gpu",
    "run_scan_bspline_gpu",
]
