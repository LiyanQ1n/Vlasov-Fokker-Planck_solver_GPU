"""FP32 GPU-Parallel VFP Solver (Engine A: Persistent Cooperative Multi-SM Kernel):
Full Symmetric 5-Operator 1D Strang Splitting + Global C^2 1D Cubic B-Spline
+ Chang-Cooper Exponential Fitting + TR-BDF2 L-Stable Implicit Integration
+ In-Kernel Shared-Memory Half-Size Real FFT Wakefield.

Governing equation (Warnock & Ellison 2000, SLAC-PUB-8404; general RF potential V_RF(q)):
    d(psi)/dtau + p * d(psi)/dq - (f_RF(q) - I * F(q, tau)) * d(psi)/dp
        = del_coeff * d/dp (p * psi + d(psi)/dp)
where f_RF(q) = dV_RF/dq defaults to linear RF f_RF(q) = q (or user-supplied `rf_force`),
del_coeff = 2*beta = 2 / (omega_s * tau_d), and time integration uses standard 2nd-order
symmetric 5-operator Strang splitting (half-drift dt/2, merged full-drift dt, RF+wake kick dt).

Collective wakefield force (pure frequency-domain FFT):
    F(q) = IFFT( Z_rfft(nu) * FFT(lambda(q), N_fft) )[:n]
where q = z / sigma_z0 is the dimensionless longitudinal coordinate,
nu = omega * sigma_z0 / c is the conjugate dimensionless frequency sampled at
    nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c,   k = 0..N_fft/2,
and N_fft = 2^ceil(log2(2*n - 1)) provides exact zero-padded linear convolution
without wrap-around aliasing.

Key features:
1. Engine A persistent cooperative multi-SM kernel (`run_vfp_trbdf2_fft_fp32`):
   - Shared-memory Parallel Cyclic Reduction (PCR) for B-spline and TR-BDF2 solves.
   - Pure in-kernel shared-memory half-size Real-to-Complex FFT (zero cuFFT dependency).
   - Supports built-in BBR, free-space/shielded CSR, discrete wakes (`wake_to_z_rfft`),
     and external impedance tables (`load_impedance_table_rfft`).
2. Read-only diagnostics sampled at the kick point (after full q-drift, before p-Pass,
   at tau_k = (k + 0.5) * dt) without splitting q-drift, so final `psi` is independent
   of `stats_every`.
3. Optional per-step FP64 charge renormalization (`renormalize_charge=True/False`)
   with a |Q0/Q_cur - 1| < 1e-3 safety guard against masking boundary truncation.
4. Standalone runtime with zero heavy dependencies (pure ctypes CUDA Driver + NVRTC).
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
from typing import Optional, Tuple, Union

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
        search_dirs.extend([
            p / "torch" / "lib",
            p / "nvidia" / "cuda_nvrtc" / "bin",
            p / "nvidia" / "cuda_nvrtc" / "lib",
        ])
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
                    if line:
                        ep = Path(line)
                        search_dirs.extend([
                            ep / "Lib" / "site-packages" / "torch" / "lib",
                            ep / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
                            ep / "Library" / "bin",
                        ])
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
            self._builtins_dlls = [
                ctypes.CDLL(b) for b in glob.glob(os.path.join(nvrtc_dir, "nvrtc-builtins*.dll"))
            ]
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
        c_vp, c_u64, c_sz, c_i, c_u = (
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint
        )
        cu.cuInit.argtypes, cu.cuInit.restype = [c_u], c_i
        cu.cuGetErrorString.argtypes, cu.cuGetErrorString.restype = [c_i, ctypes.POINTER(ctypes.c_char_p)], c_i
        cu.cuDeviceGet.argtypes, cu.cuDeviceGet.restype = [ctypes.POINTER(c_i), c_i], c_i
        cu.cuDeviceGetName.argtypes, cu.cuDeviceGetName.restype = [ctypes.c_char_p, c_i, c_i], c_i
        cu.cuDeviceGetAttribute.argtypes, cu.cuDeviceGetAttribute.restype = [ctypes.POINTER(c_i), c_i, c_i], c_i
        cu.cuDevicePrimaryCtxRetain.argtypes, cu.cuDevicePrimaryCtxRetain.restype = [ctypes.POINTER(c_vp), c_i], c_i
        cu.cuCtxSetCurrent.argtypes, cu.cuCtxSetCurrent.restype = [c_vp], c_i
        cu.cuCtxSynchronize.argtypes, cu.cuCtxSynchronize.restype = [], c_i
        cu.cuModuleLoadData.argtypes, cu.cuModuleLoadData.restype = [ctypes.POINTER(c_vp), c_vp], c_i
        cu.cuModuleGetFunction.argtypes, cu.cuModuleGetFunction.restype = [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p], c_i
        cu.cuMemAlloc_v2.argtypes, cu.cuMemAlloc_v2.restype = [ctypes.POINTER(c_u64), c_sz], c_i
        cu.cuMemFree_v2.argtypes, cu.cuMemFree_v2.restype = [c_u64], c_i
        cu.cuMemsetD8_v2.argtypes, cu.cuMemsetD8_v2.restype = [c_u64, ctypes.c_ubyte, c_sz], c_i
        cu.cuMemcpyHtoD_v2.argtypes, cu.cuMemcpyHtoD_v2.restype = [c_u64, c_vp, c_sz], c_i
        cu.cuMemcpyDtoH_v2.argtypes, cu.cuMemcpyDtoH_v2.restype = [c_vp, c_u64, c_sz], c_i
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [ctypes.POINTER(c_i), c_vp, c_i, c_sz]
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = c_i
        cu.cuLaunchKernel.argtypes = [
            c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp,
            ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
        ]
        cu.cuLaunchKernel.restype = c_i
        cu.cuLaunchCooperativeKernel.argtypes = [
            c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp, ctypes.POINTER(c_vp),
        ]
        cu.cuLaunchCooperativeKernel.restype = c_i

        nv = self.nvrtc
        nv.nvrtcVersion.argtypes, nv.nvrtcVersion.restype = [ctypes.POINTER(c_i), ctypes.POINTER(c_i)], c_i
        nv.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp), ctypes.c_char_p, ctypes.c_char_p,
            c_i, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        nv.nvrtcCreateProgram.restype = c_i
        nv.nvrtcCompileProgram.argtypes, nv.nvrtcCompileProgram.restype = [c_vp, c_i, ctypes.POINTER(ctypes.c_char_p)], c_i
        nv.nvrtcGetProgramLogSize.argtypes, nv.nvrtcGetProgramLogSize.restype = [c_vp, ctypes.POINTER(c_sz)], c_i
        nv.nvrtcGetProgramLog.argtypes, nv.nvrtcGetProgramLog.restype = [c_vp, ctypes.c_char_p], c_i
        nv.nvrtcGetPTXSize.argtypes, nv.nvrtcGetPTXSize.restype = [c_vp, ctypes.POINTER(c_sz)], c_i
        nv.nvrtcGetPTX.argtypes, nv.nvrtcGetPTX.restype = [c_vp, ctypes.c_char_p], c_i
        nv.nvrtcDestroyProgram.argtypes, nv.nvrtcDestroyProgram.restype = [ctypes.POINTER(c_vp)], c_i
        if hasattr(nv, "nvrtcGetCUBINSize"):
            nv.nvrtcGetCUBINSize.argtypes, nv.nvrtcGetCUBINSize.restype = [c_vp, ctypes.POINTER(c_sz)], c_i
            nv.nvrtcGetCUBIN.argtypes, nv.nvrtcGetCUBIN.restype = [c_vp, ctypes.c_char_p], c_i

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

    def compile_module(
        self, source: str, kernel_names: list[str], extra_opts: Optional[list[str]] = None
    ) -> dict[str, ctypes.c_void_p]:
        self.ensure_ctx()
        arch = f"sm_{self.cc_major}{self.cc_minor}"
        opts = [f"--gpu-architecture={arch}", "--std=c++17"]
        if extra_opts:
            opts.extend(extra_opts)

        key_str = f"trbdf2_fft_fp32_v2|{arch}|{' '.join(opts)}|{self.nvrtc_version}|{source}"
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

        cache_file = self._cache_dir / f"vfp_trbdf2_fft_fp32_{arch}_{digest}.cubin"
        binary_data: Optional[bytes] = None
        if cache_file.exists():
            try:
                binary_data = cache_file.read_bytes()
            except OSError:
                binary_data = None

        if binary_data is None:
            prog = ctypes.c_void_p()
            res = self.nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), source.encode("utf-8"), b"vfp_trbdf2_fft_fp32.cu", 0, None, None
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

                if hasattr(self.nvrtc, "nvrtcGetCUBINSize"):
                    cubin_sz = ctypes.c_size_t(0)
                    if self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)) == 0 and cubin_sz.value > 0:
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
                    func, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                    int(smem_bytes), None, c_args,
                ),
                "cuLaunchCooperativeKernel",
            )
        else:
            self._check_cu(
                self.cu.cuLaunchKernel(
                    func, grid[0], grid[1], grid[2], block[0], block[1], block[2],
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


# =============================================================================
# Frequency-Domain Impedance Utilities (Pure FFT Wake Interface)
# =============================================================================

def fft_size_for_grid(n: int, pad_factor: int = 2) -> int:
    """Return the smallest power-of-2 FFT length >= max(8, pad_factor * n - 1).

    For linear (non-periodic) wake convolution on an n-point grid, pad_factor=2
    guarantees N_fft >= 2*n - 1 (zero wrap-around aliasing):
      n = 201 -> 512,  n = 401 -> 1024,  n = 513..1024 -> 2048.
    """
    target = max(8, int(pad_factor) * int(n) - 1)
    n_fft = 1 << (target - 1).bit_length()
    return n_fft


def wake_to_z_rfft(
    wake: np.ndarray,
    dq: float,
    n: Optional[int] = None,
    n_fft: Optional[int] = None,
) -> np.ndarray:
    """Convert a centered discrete wake array `wake` into the exact zero-padded
    frequency-domain impedance spectrum `Z_rfft` of length `n_fft // 2 + 1`.

    Dimensionless frequency convention (conjugate to q = z / sigma_z0):
      - Discrete dimensionless frequency grid:
            nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c,  k = 0..N_fft/2
        so the physical angular frequency is omega_k = (c / sigma_z0) * nu_k.
      - `wake` is sampled on symmetric offsets `d * dq` centered at `h_conv = (len(wake) - 1) // 2`
        (e.g., `wake = func_bbr(q)` of length `n`, or full-span length `2*n - 1`).
      - Discrete transform implemented here (Riemann approximation to int w(q) exp(-i*nu*q) dq):
            Z_rfft[k] = dq * sum_{d=-h_conv}^{nw-1-h_conv} wake[h_conv + d] * exp(-i * nu_k * d * dq)
      - Output `Z_rfft` includes the grid quadrature weight `dq`, so that for any
        charge density `chg` of length `n`:
            F(q) = np.fft.irfft(np.fft.rfft(chg, n=n_fft) * Z_rfft, n=n_fft)[:n]
        equals `dq * sum_m chg[m] * wake[h_conv + i - m]` to machine precision.
    """
    w = np.asarray(wake, dtype=np.float64)
    nw = int(w.shape[0])
    n_grid = nw if n is None else int(n)
    nf = fft_size_for_grid(n_grid) if n_fft is None else int(n_fft)
    if nf < 2 * n_grid - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"n_fft must be a power of 2 >= 2*n - 1 (got n={n_grid}, n_fft={nf}).")

    h_conv = (nw - 1) // 2
    h_circ = np.zeros(nf, dtype=np.float64)
    # Positive & zero offsets d = 0 .. nw - 1 - h_conv
    pos_len = min(nw - h_conv, n_grid)
    h_circ[:pos_len] = w[h_conv : h_conv + pos_len]
    # Negative offsets d = -h_conv .. -1 -> wrapped to [nf - neg_len .. nf - 1]
    neg_len = min(h_conv, n_grid - 1)
    if neg_len > 0:
        h_circ[nf - neg_len :] = w[h_conv - neg_len : h_conv]

    return np.fft.rfft(h_circ) * float(dq)


def impedance_bbr_rfft(
    n: int,
    dq: float,
    omega_r: float = 1.0,
    Q: float = 1.0,
    W: float = 1.0,
    n_fft: Optional[int] = None,
) -> np.ndarray:
    """Analytic continuous Fourier transform of the broadband resonator wake:
        w(q) = W * H(-q) * exp(alpha*q) * (cos(om_bar*q) + (alpha/om_bar)*sin(om_bar*q))
    where:
      - q = z / sigma_z0 is the dimensionless longitudinal coordinate;
      - `omega_r` denotes the dimensionless resonator frequency Omega = omega_r_phys * sigma_z0 / c;
      - alpha = Omega / (2*Q), om_bar = Omega * sqrt(1 - 1/(4*Q^2)).

    In the NumPy `rfft` sign convention on dimensionless frequency
    `nu = omega * sigma_z0 / c`, sampled at `nu_k = 2*pi*k / (N_fft * dq)`:
        Z(nu) = int_{-inf}^{+inf} w(q) * exp(-i * nu * q) dq
              = W * (-i * nu) / (Omega^2 - nu^2 - i * (Omega / Q) * nu)
              = (W * Q / Omega) / (1 + i * Q * (Omega / nu - nu / Omega))
    with Z(0) = 0 and real Nyquist component (Imag(Z[N_fft/2]) = 0).
    """
    nf = fft_size_for_grid(n) if n_fft is None else int(n_fft)
    if nf < 2 * n - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"n_fft must be a power of 2 >= 2*n - 1 (got n={n}, n_fft={nf}).")
    # Dimensionless angular frequency grid: nu_k = 2*pi*k / (N_fft * dq) = omega_k * sigma_z0 / c
    nu = 2.0 * math.pi * np.fft.rfftfreq(nf, d=float(dq))
    z = np.zeros_like(nu, dtype=np.complex128)
    nz = nu != 0.0
    nunz = nu[nz]
    z[nz] = (float(W) * (-1j * nunz)) / (
        (float(omega_r) ** 2) - (nunz ** 2) - 1j * (float(omega_r) / float(Q)) * nunz
    )
    z[0] = z[0].real + 0.0j
    z[-1] = z[-1].real + 0.0j
    return z


_ZETA_4_3 = 3.6009377502835568  # Riemann zeta(4/3) for exact periodic-image cusp correction


def impedance_csr_freespace_rfft(
    n: int,
    dq: float,
    n_fft: Optional[int] = None,
    dealiased: bool = True,
) -> np.ndarray:
    """Dimensionless free-space steady-state CSR impedance spectrum (Cai 2011,
    PRSTAB 14, 061002, Eq. 8.2; Murphy-Krinsky-Gluckstern 1997):

        Z_csr(nu) = (4*pi * Gamma(2/3) / 3^(1/3)) * (sqrt(3)/2 + i/2) * nu^(1/3)

    on the conjugate dimensionless frequency grid
        nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c,  k = 0..N_fft/2.

    With this normalization, the solver's `curr` argument directly equals the
    dimensionless CSR strength parameter:
        xi = S_csr = I_n * rho^(1/3) / sigma_z0^(4/3).

    Because the free-space CSR wake decays slowly as q^(-4/3), `dealiased=True`
    (default) eliminates periodic-image wrap-around aliasing at startup via a
    fine-grid inverse FFT (with exact Euler-Maclaurin DC cusp correction
    `(4*pi / 3^(4/3)) * zeta(4/3) * L_fine^(-1/3)`) truncated to the exact
    linear-convolution support `|d| <= n - 1`, achieving < 1e-6 accuracy against
    the exact continuous integrated-wake integral without numerical differentiation.
    """
    nf = fft_size_for_grid(n) if n_fft is None else int(n_fft)
    if nf < 2 * n - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"n_fft must be a power of 2 >= 2*n - 1 (got n={n}, n_fft={nf}).")

    c_z = 4.0 * math.pi * math.gamma(2.0 / 3.0) / (3.0 ** (1.0 / 3.0))
    c_w = 4.0 * math.pi / (3.0 ** (4.0 / 3.0))
    phase = 0.5 * math.sqrt(3.0) + 0.5j

    if not dealiased:
        nu = 2.0 * math.pi * np.fft.rfftfreq(nf, d=float(dq))
        z = c_z * phase * (nu ** (1.0 / 3.0))
        z[0] = 0.0 + 0.0j
        z[-1] = z[-1].real + 0.0j
        return z

    nf_fine = max(32768, 32 * nf)
    l_fine = float(nf_fine) * float(dq)
    nu_fine = 2.0 * math.pi * np.fft.rfftfreq(nf_fine, d=float(dq))
    z_fine = c_z * phase * (nu_fine ** (1.0 / 3.0))
    z_fine[0] = c_w * _ZETA_4_3 * (l_fine ** (-1.0 / 3.0)) + 0.0j
    z_fine[-1] = z_fine[-1].real + 0.0j

    h_fine = np.fft.irfft(z_fine, n=nf_fine)
    h_circ = np.zeros(nf, dtype=np.float64)
    h_circ[:n] = h_fine[:n]
    h_circ[nf - (n - 1) :] = h_fine[nf_fine - (n - 1) :]
    z = np.fft.rfft(h_circ)
    z[0] = z[0].real + 0.0j
    z[-1] = z[-1].real + 0.0j
    return z


def impedance_csr_shielded_rfft(
    n: int,
    dq: float,
    pi_shield: float,
    n_fft: Optional[int] = None,
    method: str = "auto",
) -> np.ndarray:
    """Dimensionless parallel-plate shielded CSR impedance spectrum (Murphy,
    Krinsky & Gluckstern 1997, Part. Accel. 57, 9; Bane, Cai & Stupakov 2010,
    PRSTAB 13, 104402):

      - Shielding parameter: Pi = sigma_z0 * rho^(1/2) / h^(3/2), where 2*h is
        the full separation between the two perfectly conducting parallel plates.
      - Solver `curr` parameter directly equals the dimensionless CSR strength:
            S_csr = xi = I_n * rho^(1/3) / sigma_z0^(4/3).
      - Dimensionless frequency grid:
            nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c, k = 0..N_fft/2.

    For `pi_shield == 0`, delegates to `impedance_csr_freespace_rfft`.
    For `pi_shield > 0`:
      - `method='airy'` (default in `'auto'` when `scipy` is installed): exact
        pure frequency-domain MKG (1997) Airy-function series
            Z_pp(nu; Pi) = 8*pi^3 * 2^(1/3) * Pi^(2/3) * nu^(-1/3)
                * sum_{p=1,3,5,...} [ (Ai'(u_p)^2 + u_p Ai(u_p)^2)
                                      - i * (Ai'(u_p) Bi'(u_p) + u_p Ai(u_p) Bi(u_p)) ]
        with u_p = (pi * p)^2 / 2^(8/3) * (Pi / nu)^(4/3) and exact large-u
        asymptotic tail -i / (8*pi*u^(5/2)) * (1 + 175 / (96*u^3)).
      - `method='image'` (pure-NumPy fallback if `scipy` is absent): Bane (2010)
        Eqs. (6)-(9) decomposition `Z_free_dealiased + RFFT(w_1(q))`.
    """
    pi_s = float(pi_shield)
    if pi_s < 0.0:
        raise ValueError(f"pi_shield must be >= 0 (got {pi_s}).")
    if pi_s == 0.0:
        return impedance_csr_freespace_rfft(n, dq, n_fft=n_fft, dealiased=True)

    nf = fft_size_for_grid(n) if n_fft is None else int(n_fft)
    if nf < 2 * n - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"n_fft must be a power of 2 >= 2*n - 1 (got n={n}, n_fft={nf}).")

    use_airy = False
    if method == "airy":
        from scipy.special import airy  # type: ignore
        use_airy = True
    elif method == "auto":
        try:
            from scipy.special import airy  # type: ignore
            use_airy = True
        except ImportError:
            use_airy = False
    elif method != "image":
        raise ValueError(f"method must be 'auto', 'airy', or 'image' (got {method!r}).")

    if use_airy:
        nu_arr = 2.0 * math.pi * np.fft.rfftfreq(nf, d=float(dq))
        out = np.zeros_like(nu_arr, dtype=np.complex128)
        nz = nu_arr > 0.0
        nu = nu_arr[nz]
        pref = 8.0 * (math.pi ** 3) * (2.0 ** (1.0 / 3.0)) * (pi_s ** (2.0 / 3.0)) * (nu ** (-1.0 / 3.0))
        fac_u = (math.pi ** 2) / (2.0 ** (8.0 / 3.0)) * ((pi_s / nu) ** (4.0 / 3.0))

        # Ensure sufficient odd modes p = 2*m+1 to reach u >= 25 even at Nyquist nu_max
        p_need = int(math.ceil(math.sqrt(25.0 / max(float(fac_u.min()), 1e-12)))) + 60
        m_max = min(max(300, (p_need + 1) // 2), 4000)

        s = np.zeros_like(nu, dtype=np.complex128)
        for m in range(m_max):
            p = 2 * m + 1
            u = (p * p) * fac_u
            ms = u < 25.0
            if np.any(ms):
                um = u[ms]
                ai, aip, bi, bip = airy(um)
                s[ms] += (aip * aip + um * ai * ai) - 1j * (aip * bip + um * ai * bi)
            ml = ~ms
            if np.any(ml):
                ul = u[ml]
                term_im = (-1.0 / (8.0 * math.pi * (ul ** 2.5))) * (1.0 + (175.0 / 96.0) / (ul ** 3))
                s[ml] += 1j * term_im
                if (not np.any(ms)) and float(np.max(np.abs(term_im))) < 1e-16:
                    break

        out[nz] = pref * s
        out[0] = 0.0 + 0.0j
        out[-1] = out[-1].real + 0.0j
        return out

    # Pure-NumPy fallback: Bane (2010) Eqs. (6)-(9), Z_free + RFFT(w_1(q))
    def _w1_bane(q_off: np.ndarray, k_max: int = 30) -> np.ndarray:
        zeta = pi_s * q_off
        g_sum = np.zeros_like(zeta, dtype=np.float64)
        for k in range(1, k_max + 1):
            a = 3.0 * zeta / (k ** 1.5)
            x_pos = np.maximum(3.0 ** 0.25, (np.maximum(a, 0.0) + 3.0) ** (1.0 / 3.0))
            x_neg = 3.0 / (np.maximum(3.0 - np.minimum(a, 0.0), 1e-6) ** 0.75) + 0.1
            x = np.where(a >= 0.0, x_pos, x_neg)
            for _ in range(18):
                f = (x ** 4) - a * x - 3.0
                df = 4.0 * (x ** 3) - a
                x = np.maximum(x - f / df, 1e-12)
            y = x ** 4
            g_sum += ((-1.0) ** (k + 1)) / (k * k) * (y * (3.0 - y)) / ((1.0 + y) ** 3)
        return -(pi_s ** (4.0 / 3.0)) * (8.0 * math.pi) * g_sum

    z_free = impedance_csr_freespace_rfft(n, dq, n_fft=nf, dealiased=True)
    d_pos = np.arange(0, n, dtype=np.float64) * float(dq)
    d_neg = np.arange(-(n - 1), 0, dtype=np.float64) * float(dq)
    h1 = np.zeros(nf, dtype=np.float64)
    h1[:n] = _w1_bane(d_pos)
    h1[nf - (n - 1) :] = _w1_bane(d_neg)
    z = z_free + np.fft.rfft(h1) * float(dq)
    z[0] = z[0].real + 0.0j
    z[-1] = z[-1].real + 0.0j
    return z


_SPEED_OF_LIGHT = 299792458.0  # m/s
_FREQ_UNIT_SCALE = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
    "thz": 1.0e12,
}


def load_impedance_table_rfft(
    source: Union[str, Path, np.ndarray],
    n: int,
    dq: float,
    sigma_z0: Optional[float] = None,
    n_fft: Optional[int] = None,
    freq_unit: str = "GHz",
    z_scale: float = 1.0,
    conjugate: bool = False,
    mode: str = "exact",
    f_max_cutoff: Optional[float] = None,
    delimiter: Optional[str] = None,
) -> np.ndarray:
    """Load an external 3-column longitudinal impedance table `[freq, ReZ, ImZ]`
    and project it onto the solver's dimensionless `rfft` frequency grid:

        nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c,   k = 0..N_fft/2

    Parameters
    ----------
    source : str | Path | np.ndarray
        Path to a 3-column text/CSV table (header/comment/blank lines skipped
        automatically), or an in-memory `(M, 3)` array `[freq, ReZ, ImZ]`.
    n : int
        Number of phase-space grid points along q (e.g., `2 * nn + 1`).
    dq : float
        Dimensionless longitudinal grid spacing `q[1] - q[0]`.
    sigma_z0 : float | None
        Zero-current RMS bunch length in meters (`sigma_z0 = c * sigma_t0`).
        Required for physical `freq_unit` (`'Hz'`, `'kHz'`, `'MHz'`, `'GHz'`, `'THz'`);
        ignored when `freq_unit='nu'` (already dimensionless `nu = omega * sigma_z0 / c`).
    n_fft : int | None
        Power-of-2 FFT length `>= 2*n - 1`; defaults to `fft_size_for_grid(n)`.
    freq_unit : str
        Unit of the frequency column: `'Hz'`, `'kHz'`, `'MHz'`, `'GHz'` (default),
        `'THz'`, or `'nu'` (dimensionless).
    z_scale : float
        Multiplicative scaling factor applied to `Z = ReZ + 1j * ImZ`.
        Example (HEPS): set `z_scale = C_Z_per_mA = 1 / (alpha_c * E0_eV * sigma_delta0**2) * 1e-3`
        so that the solver's `curr` argument directly equals single-bunch current in mA;
        or keep `z_scale = 1.0` (Ohm) and pass `curr = C_Z_per_mA * Ib_mA`.
    conjugate : bool
        If `False` (default), keeps the `exp(-i * nu * q)` / Chao `exp(-i * omega * t)`
        sign convention (`ReZ > 0`, inductive `ImZ < 0` below resonance).
        Set `True` for engineering `exp(+j * omega * t)` tables (e.g. CST) where
        low-frequency inductive `ImZ > 0`.
    mode : {'exact', 'avg', 'interp'}
        - `'exact'` (default, recommended): zero-GPU-cost dealiased projection.
          Evaluates the exact continuous inverse Fourier transform of the native
          fine impedance table onto the exact single-bunch linear-convolution
          support `d in [-(n - 1), n - 1]`, packs it into a length-`N_fft` circular
          buffer, and transforms back via `rfft(h_circ) * dq`. Eliminates narrowband
          peak aliasing and `sinc` damping while keeping `N_fft` unchanged on GPU.
        - `'avg'`: bin-averaged trapezoidal integral over `[nu_k - dnu/2, nu_k + dnu/2]`
          to preserve integrated impedance area.
        - `'interp'`: direct linear interpolation onto `nu_k` (zero outside table span).
    f_max_cutoff : float | None
        Optional upper frequency cutoff (in `freq_unit`); entries above it are zeroed.
    delimiter : str | None
        Optional column delimiter passed to text parser (`None` splits on any whitespace
        or auto-handles commas).
    """
    nf = fft_size_for_grid(n) if n_fft is None else int(n_fft)
    if nf < 2 * int(n) - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"n_fft must be a power of 2 >= 2*n - 1 (got n={n}, n_fft={nf}).")

    unit_key = str(freq_unit).strip().lower()
    if unit_key == "nu":
        freq_to_nu = 1.0
    elif unit_key in _FREQ_UNIT_SCALE:
        if sigma_z0 is None or float(sigma_z0) <= 0.0:
            raise ValueError(f"sigma_z0 (> 0, in meters) is required for freq_unit={freq_unit!r}.")
        freq_to_nu = 2.0 * math.pi * _FREQ_UNIT_SCALE[unit_key] * float(sigma_z0) / _SPEED_OF_LIGHT
    else:
        raise ValueError(
            f"Unsupported freq_unit={freq_unit!r}; choose from 'Hz', 'kHz', 'MHz', 'GHz', 'THz', or 'nu'."
        )

    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"Expected 2D array with >= 3 columns [freq, ReZ, ImZ], got shape {arr.shape}.")
        arr = arr[:, :3]
    else:
        rows = []
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Impedance file not found: {path}")
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or s[0] in ("#", "!", "%", ";"):
                    continue
                parts = s.split(delimiter) if delimiter is not None else s.replace(",", " ").split()
                if len(parts) < 3:
                    continue
                try:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    # Skip header line such as "frequency[GHz]  ReZL[Ohm]  ImZL[Ohm]"
                    continue
        if not rows:
            raise ValueError(f"No valid 3-column numeric impedance rows found in {path}.")
        arr = np.asarray(rows, dtype=np.float64)

    if not np.all(np.isfinite(arr)):
        raise ValueError("Impedance table contains NaN or Inf values.")

    freq = arr[:, 0]
    z_raw = arr[:, 1] + 1j * arr[:, 2]
    if conjugate:
        z_raw = np.conj(z_raw)
    if f_max_cutoff is not None:
        mask = freq <= float(f_max_cutoff)
        freq = freq[mask]
        z_raw = z_raw[mask]
    if freq.size < 2:
        raise ValueError("Impedance table must contain at least 2 frequency points after cutoff.")

    # Sort ascending and drop negative frequencies if symmetric table was provided
    keep_nonneg = freq >= 0.0
    freq = freq[keep_nonneg]
    z_raw = z_raw[keep_nonneg]
    order = np.argsort(freq, kind="mergesort")
    freq = freq[order]
    z_raw = z_raw[order]

    # Merge duplicate frequency entries by averaging
    uniq_f, inv_idx = np.unique(freq, return_inverse=True)
    if uniq_f.size < freq.size:
        counts = np.bincount(inv_idx).astype(np.float64)
        z_re_u = np.bincount(inv_idx, weights=z_raw.real) / counts
        z_im_u = np.bincount(inv_idx, weights=z_raw.imag) / counts
        freq = uniq_f
        z_raw = z_re_u + 1j * z_im_u

    nu_ext = freq * freq_to_nu
    nu_grid = 2.0 * math.pi * np.fft.rfftfreq(nf, d=float(dq))

    mode_key = str(mode).strip().lower()
    if mode_key == "exact":
        # Zero-GPU-cost dealiased projection: exact continuous inverse Fourier transform
        # of the native fine impedance table onto d in [-(n-1), n-1], packed into length-nf.
        # Works identically for both uniform and non-uniform sorted frequency grids.
        n_grid = int(n)
        m_ext = int(nu_ext.size)
        dnu_ext = np.diff(nu_ext)
        w_trap = np.empty(m_ext, dtype=np.float64)
        w_trap[0] = 0.5 * dnu_ext[0]
        w_trap[-1] = 0.5 * dnu_ext[-1]
        if m_ext > 2:
            w_trap[1:-1] = 0.5 * (dnu_ext[:-1] + dnu_ext[1:])

        z_w = z_raw * (w_trap / math.pi)
        d_pos = np.arange(1, n_grid, dtype=np.float64) * float(dq)
        c_part = np.zeros(n_grid - 1, dtype=np.float64)
        s_part = np.zeros(n_grid - 1, dtype=np.float64)
        chunk = 2048
        for s_idx in range(0, m_ext, chunk):
            e_idx = min(s_idx + chunk, m_ext)
            ang = np.outer(nu_ext[s_idx:e_idx], d_pos)
            zb = z_w[s_idx:e_idx]
            c_part += zb.real @ np.cos(ang)
            s_part += zb.imag @ np.sin(ang)

        h_circ = np.zeros(nf, dtype=np.float64)
        h_circ[0] = float(np.sum(z_w.real))
        h_circ[1:n_grid] = c_part - s_part
        h_circ[nf - (n_grid - 1) :] = (c_part + s_part)[::-1]
        z_out = np.fft.rfft(h_circ) * float(dq)
    elif mode_key == "interp":
        z_re = np.interp(nu_grid, nu_ext, z_raw.real, left=0.0, right=0.0)
        z_im = np.interp(nu_grid, nu_ext, z_raw.imag, left=0.0, right=0.0)
        z_out = z_re + 1j * z_im
    elif mode_key == "avg":
        # Cumulative trapezoidal integral for exact O(N_ext + N_fft) bin averaging
        dnu_ext = np.diff(nu_ext)
        cum_re = np.zeros(nu_ext.size, dtype=np.float64)
        cum_im = np.zeros(nu_ext.size, dtype=np.float64)
        cum_re[1:] = np.cumsum(0.5 * (z_raw.real[:-1] + z_raw.real[1:]) * dnu_ext)
        cum_im[1:] = np.cumsum(0.5 * (z_raw.imag[:-1] + z_raw.imag[1:]) * dnu_ext)
        dnu_g = float(nu_grid[1] - nu_grid[0])
        nu_lo = np.maximum(0.0, nu_grid - 0.5 * dnu_g)
        nu_hi = nu_grid + 0.5 * dnu_g
        # Evaluate antiderivative with constant extension beyond table span (i.e. Z=0 outside)
        lo_c = np.clip(nu_lo, nu_ext[0], nu_ext[-1])
        hi_c = np.clip(nu_hi, nu_ext[0], nu_ext[-1])
        int_re = np.interp(hi_c, nu_ext, cum_re) - np.interp(lo_c, nu_ext, cum_re)
        int_im = np.interp(hi_c, nu_ext, cum_im) - np.interp(lo_c, nu_ext, cum_im)
        width = nu_hi - nu_lo
        z_out = (int_re + 1j * int_im) / width
        # DC bin strictly keeps value at nu=0 if present
        if nu_ext[0] == 0.0:
            z_out[0] = z_raw[0]
    else:
        raise ValueError(f"Unsupported mode={mode!r}; choose 'exact', 'avg', or 'interp'.")

    z_out = z_out * float(z_scale)
    z_out[0] = z_out[0].real + 0.0j
    z_out[-1] = z_out[-1].real + 0.0j
    return z_out


def _prepare_fft_gpu_tables(z_rfft: np.ndarray, n: int) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Validate `z_rfft` and build FP32 GPU tables:
      - `z_gpu`: float32 (M + 1, 2) pre-scaled by `1 / M` (M = N_fft // 2)
      - `tw_N` : float32 (M, 2) holding (cos(-2*pi*k/N_fft), sin(-2*pi*k/N_fft))
    """
    z = np.asarray(z_rfft, dtype=np.complex128).ravel()
    if z.size < 5:
        raise ValueError(f"z_rfft is too short (got len={z.size}).")
    m = int(z.size - 1)
    n_fft = 2 * m
    if (m & (m - 1)) != 0 or n_fft < 2 * n - 1:
        raise ValueError(
            f"len(z_rfft) must be N_fft//2 + 1 with power-of-2 N_fft >= 2*n - 1 "
            f"(got len(z_rfft)={z.size}, n={n})."
        )
    log2_m = int(m.bit_length() - 1)

    z_scaled = z / float(m)
    z_gpu = np.empty((m + 1, 2), dtype=np.float32)
    z_gpu[:, 0] = z_scaled.real.astype(np.float32)
    z_gpu[:, 1] = z_scaled.imag.astype(np.float32)
    # Enforce exact real DC and Nyquist bins
    z_gpu[0, 1] = 0.0
    z_gpu[m, 1] = 0.0

    ang = (-2.0 * math.pi / float(n_fft)) * np.arange(m, dtype=np.float64)
    tw_n = np.empty((m, 2), dtype=np.float32)
    tw_n[:, 0] = np.cos(ang).astype(np.float32)
    tw_n[:, 1] = np.sin(ang).astype(np.float32)

    return n_fft, log2_m, np.ascontiguousarray(z_gpu), np.ascontiguousarray(tw_n)


# =============================================================================
# Precomputed FP64 -> FP32 Tables (Engine A):
#   1) B-Spline tridiag(1, 4, 1) PCR (4 stages)
#   2) Static 1D q-Pass B-Spline shift tables (half-step & merged full-step)
#   3) Chang-Cooper + TR-BDF2 half-step matrix A_fp (adaptive PCR)
# =============================================================================

_TRBDF2_ALPHA = 1.0 - math.sqrt(2.0) / 2.0


def _build_general_pcr_tables_fp32(
    l_in: np.ndarray,
    a_in: np.ndarray,
    u_in: np.ndarray,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute exact variable-coefficient PCR tables in FP64 and cast to FP32."""
    n = int(a_in.shape[0])
    max_stages = max(1, (n - 1).bit_length())
    a = np.array(a_in, dtype=np.float64, copy=True)
    l = np.array(l_in, dtype=np.float64, copy=True)
    u = np.array(u_in, dtype=np.float64, copy=True)
    l[0] = 0.0
    u[-1] = 0.0

    al_list: list[np.ndarray] = []
    be_list: list[np.ndarray] = []

    for p in range(max_stages):
        ratio = float(np.max((np.abs(l) + np.abs(u)) / np.abs(a)))
        if ratio < tol:
            break
        st = 1 << p
        al_p = np.zeros(n, dtype=np.float64)
        be_p = np.zeros(n, dtype=np.float64)
        a_new = a.copy()
        l_new = np.zeros(n, dtype=np.float64)
        u_new = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i - st >= 0:
                al_p[i] = l[i] / a[i - st]
                a_new[i] -= al_p[i] * u[i - st]
                l_new[i] = -al_p[i] * l[i - st]
            if i + st < n:
                be_p[i] = u[i] / a[i + st]
                a_new[i] -= be_p[i] * l[i + st]
                u_new[i] = -be_p[i] * u[i + st]
        al_list.append(al_p)
        be_list.append(be_p)
        a, l, u = a_new, l_new, u_new

    n_stages = len(al_list)
    if n_stages == 0:
        al = np.zeros((1, n), dtype=np.float32)
        be = np.zeros((1, n), dtype=np.float32)
    else:
        al = np.ascontiguousarray(np.vstack(al_list), dtype=np.float32)
        be = np.ascontiguousarray(np.vstack(be_list), dtype=np.float32)
    inv_a = np.ascontiguousarray(1.0 / a, dtype=np.float32)
    return al, be, inv_a, n_stages


def _build_q_shift_table_fp32(q64: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute 1D q-Pass B-Spline integer offsets and exact-sum-6.0 FP32 weights."""
    n = int(q64.shape[0])
    dq = float(q64[1] - q64[0])
    inv_dq = 1.0 / dq
    base = np.empty(n, dtype=np.int32)
    w4 = np.empty((n, 4), dtype=np.float32)
    for j in range(n):
        shift_idx = -gamma * float(q64[j]) * inv_dq
        fl = math.floor(shift_idx)
        base[j] = int(fl)
        s = shift_idx - fl
        om = 1.0 - s
        wm1 = np.float32(om * om * om)
        w2 = np.float32(s * s * s)
        w1 = np.float32(((-3.0 * s + 3.0) * s + 3.0) * s + 1.0)
        w0 = np.float32(np.float32(6.0) - (wm1 + w1 + w2))
        w4[j, 0] = wm1
        w4[j, 1] = w0
        w4[j, 2] = w1
        w4[j, 3] = w2
    return base, w4


def _build_chang_cooper_trbdf2_tables_fp32(
    q64: np.ndarray, del_coeff: float, half_dt: float
) -> dict:
    """Build Chang-Cooper (1970) exponential-fitting flux matrix M and TR-BDF2
    implicit matrix A_fp = I - alpha * (dt/2) * M, plus adaptive PCR tables.
    """
    n = int(q64.shape[0])
    dp = float(q64[1] - q64[0])
    beta = float(del_coeff)

    w_plus = np.zeros(n + 1, dtype=np.float64)
    w_minus = np.zeros(n + 1, dtype=np.float64)
    for j in range(1, n):
        p_face = float(q64[j]) - 0.5 * dp
        w = p_face * dp
        if abs(w) >= 1e-5:
            delta = (1.0 / w) - (1.0 / math.expm1(w))
        else:
            delta = 0.5 - w / 12.0 + (w * w * w) / 720.0
        w_plus[j] = beta * (1.0 / dp + p_face * (1.0 - delta))
        w_minus[j] = beta * (1.0 / dp - p_face * delta)

    scale = (_TRBDF2_ALPHA * half_dt) / dp
    l_fp = -scale * w_minus[:n]
    b_fp = 1.0 + scale * (w_plus[:n] + w_minus[1 : n + 1])
    u_fp = -scale * w_plus[1 : n + 1]
    l_fp[0] = 0.0
    u_fp[-1] = 0.0

    fp_pcr_al, fp_pcr_be, fp_pcr_inva, n_fp_pcr = _build_general_pcr_tables_fp32(
        l_fp, b_fp, u_fp, tol=1e-9
    )

    return {
        "l_fp": np.ascontiguousarray(l_fp, dtype=np.float32),
        "u_fp": np.ascontiguousarray(u_fp, dtype=np.float32),
        "pcr_al": fp_pcr_al,
        "pcr_be": fp_pcr_be,
        "pcr_inva": fp_pcr_inva,
        "n_fp_pcr": int(n_fp_pcr),
    }


# =============================================================================
# Pure FP32 CUDA C++ Kernel (Engine A: Persistent Cooperative Multi-SM Kernel)
# =============================================================================

_TRBDF2_FFT_FP32_CUDA_TEMPLATE = r"""
static constexpr int BS_PCR_STAGES = 4;
static constexpr int FP_PCR_STAGES = __FP_PCR_STAGES__;
static constexpr int FFT_M         = __FFT_M__;
static constexpr int FFT_LOG2M     = __FFT_LOG2M__;

static constexpr float TRBDF2_A1 = 1.2071067811865475f;   // (1 + sqrt(2)) / 2
static constexpr float TRBDF2_A0 = -0.20710678118654752f; // (1 - sqrt(2)) / 2

// =============================================================================
// Warp Reductions, Grid Synchronization, B-Spline Weights & Tiled Transpose
// =============================================================================

__device__ __forceinline__ float warp_sum_f32(float v) {
    unsigned int m = 0xffffffffu;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    unsigned int m = 0xffffffffu;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return v;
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
            asm volatile("st.global.relaxed.gpu.u32 [%0], 0;" :: "l"(arr) : "memory");
            asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(sen), "r"(ls) : "memory");
        } else {
            unsigned int s;
            do {
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(s) : "l"(sen) : "memory");
            } while (s != ls);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bspline_weights_x6_f32(
    float shift_idx, int& base_idx,
    float& bm1, float& b0, float& b1, float& b2)
{
    float fl = floorf(shift_idx);
    base_idx = (int)fl;
    float s = shift_idx - fl;
    float om = 1.0f - s;
    bm1 = om * om * om;
    b2  = s * s * s;
    b1  = fmaf(fmaf(fmaf(-3.0f, s, 3.0f), s, 3.0f), s, 1.0f);
    b0  = 6.0f - (bm1 + b1 + b2);
}

__device__ __forceinline__ void tiled_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    float* s_tile,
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
            if (r < n && c < n) s_tile[dy * 33 + lx] = src[(size_t)r * (size_t)n + c];
        }
        __syncthreads();

        for (int dy = ly_base; dy < 32; dy += nwarps) {
            int r = c0 + dy;
            int c = r0 + lx;
            if (r < n && c < n) dst[(size_t)r * (size_t)n + c] = s_tile[lx * 33 + dy];
        }
        __syncthreads();
    }
}

// =============================================================================
// In-Kernel Shared-Memory Half-Size Real FFT Wake Convolution
// =============================================================================
// Computes F[0..n-1] = IRFFT( RFFT(chg[0..n-1], 2*M) * Z_rfft, 2*M )[:n]
// in-place using length-M complex DIT forward + DIF inverse (no bit-reversal pass).
// `z_gpu[0..M]` is pre-scaled by `1.0f / M` on the host.
__device__ __forceinline__ void block_fft_wake_f32(
    const float* __restrict__ chg_in,
    float* __restrict__ wake_out,
    float* s_re,
    float* s_im,
    const float2* __restrict__ z_gpu,
    const float2* __restrict__ tw_n,
    int n)
{
    const int tid = threadIdx.x;

    // 1) Pack real signal chg_in[0..n-1] (zero-padded to 2*M) into bit-reversed complex s_re/s_im
    for (int m = tid; m < FFT_M; m += blockDim.x) {
        unsigned int br = __brev((unsigned int)m) >> (32 - FFT_LOG2M);
        int i0 = m << 1;
        int i1 = i0 + 1;
        s_re[br] = (i0 < n) ? chg_in[i0] : 0.0f;
        s_im[br] = (i1 < n) ? chg_in[i1] : 0.0f;
    }
    __syncthreads();

    // 2) Forward length-M DIT FFT -> natural order Z[0..M-1]
    #pragma unroll
    for (int s = 0; s < FFT_LOG2M; ++s) {
        const int half = 1 << s;
        const int tw_shift = FFT_LOG2M - s;
        for (int t = tid; t < (FFT_M >> 1); t += blockDim.x) {
            int grp = t >> s;
            int j   = t & (half - 1);
            int i0  = (grp << (s + 1)) + j;
            int i1  = i0 + half;
            float2 w = __ldg(tw_n + (j << tw_shift));

            float ar = s_re[i0], ai = s_im[i0];
            float br = s_re[i1], bi = s_im[i1];

            // t = w * b = (w.x*br - w.y*bi, w.x*bi + w.y*br)
            float tr = fmaf(w.x, br, -w.y * bi);
            float ti = fmaf(w.x, bi,  w.y * br);

            s_re[i0] = ar + tr;
            s_im[i0] = ai + ti;
            s_re[i1] = ar - tr;
            s_im[i1] = ai - ti;
        }
        __syncthreads();
    }

    // 3) Real-to-Complex Unpack -> Multiply by Z_gpu[k] -> Complex-to-Real Repack (in-place)
    if (tid == 0) {
        // DC (k = 0) and Nyquist (k = M) bins
        float z0r = s_re[0], z0i = s_im[0];
        float x0  = z0r + z0i;
        float xm  = z0r - z0i;
        float y0  = x0 * __ldg(&z_gpu[0].x);
        float ym  = xm * __ldg(&z_gpu[FFT_M].x);
        s_re[0]   = 0.5f * (y0 + ym);
        s_im[0]   = 0.5f * (y0 - ym);

        // Self-conjugate bin k = M/2
        const int mh = FFT_M >> 1;
        float zhr = s_re[mh], zhi = s_im[mh];
        float2 hh = __ldg(z_gpu + mh);
        float yhr = fmaf(hh.x, zhr,  hh.y * zhi);
        float yhi = fmaf(hh.y, zhr, -hh.x * zhi);
        s_re[mh]  =  yhr;
        s_im[mh]  = -yhi;
    }

    for (int k = tid + 1; k < (FFT_M >> 1); k += blockDim.x) {
        int km = FFT_M - k;
        float z1r = s_re[k],  z1i = s_im[k];
        float z2r = s_re[km], z2i = s_im[km];

        // Even/odd spectral split: E = 0.5*(Z1 + conj(Z2)), O = -0.5i*(Z1 - conj(Z2))
        float er  = 0.5f * (z1r + z2r);
        float ei  = 0.5f * (z1i - z2i);
        float or_ = 0.5f * (z1i + z2i);
        float oi  = 0.5f * (z2r - z1r);

        // B = W_N^k * O
        float2 wk = __ldg(tw_n + k);
        float br = fmaf(wk.x, or_, -wk.y * oi);
        float bi = fmaf(wk.x, oi,   wk.y * or_);

        // X[k] = E + B,  X[M-k] = conj(E - B)
        float x1r = er + br, x1i = ei + bi;
        float x2r = er - br, x2i = bi - ei;

        // Y[k] = X[k] * H[k],  Y[M-k] = X[M-k] * H[M-k]
        float2 h1 = __ldg(z_gpu + k);
        float2 h2 = __ldg(z_gpu + km);
        float y1r = fmaf(h1.x, x1r, -h1.y * x1i);
        float y1i = fmaf(h1.x, x1i,  h1.y * x1r);
        float y2r = fmaf(h2.x, x2r, -h2.y * x2i);
        float y2i = fmaf(h2.x, x2i,  h2.y * x2r);

        // Repack for inverse half-size FFT: P = Y1 + conj(Y2), D = Y1 - conj(Y2)
        float pr = y1r + y2r, pi = y1i - y2i;
        float dr = y1r - y2r, di = y1i + y2i;

        // Q = conj(W_N^k) * D
        float qr = fmaf(wk.x, dr,  wk.y * di);
        float qi = fmaf(wk.x, di, -wk.y * dr);

        // U[k] = 0.5 * (P + i*Q),  U[M-k] = 0.5 * conj(P - i*Q)
        s_re[k]  = 0.5f * (pr - qi);
        s_im[k]  = 0.5f * (pi + qr);
        s_re[km] = 0.5f * (pr + qi);
        s_im[km] = 0.5f * (qr - pi);
    }
    __syncthreads();

    // 4) Inverse length-M DIF FFT (1/M scaling already folded into z_gpu)
    #pragma unroll
    for (int s = FFT_LOG2M - 1; s >= 0; --s) {
        const int half = 1 << s;
        const int tw_shift = FFT_LOG2M - s;
        for (int t = tid; t < (FFT_M >> 1); t += blockDim.x) {
            int grp = t >> s;
            int j   = t & (half - 1);
            int i0  = (grp << (s + 1)) + j;
            int i1  = i0 + half;
            float2 w = __ldg(tw_n + (j << tw_shift));

            float ar = s_re[i0], ai = s_im[i0];
            float br = s_re[i1], bi = s_im[i1];

            s_re[i0] = ar + br;
            s_im[i0] = ai + bi;

            float dr = ar - br, di = ai - bi;
            s_re[i1] = fmaf(w.x, dr,  w.y * di);
            s_im[i1] = fmaf(w.x, di, -w.y * dr);
        }
        __syncthreads();
    }

    // 5) Unpack bit-reversed complex u[0..M-1] -> real wake_out[0..n-1]
    for (int m = tid; m < ((n + 1) >> 1); m += blockDim.x) {
        unsigned int br = __brev((unsigned int)m) >> (32 - FFT_LOG2M);
        int i0 = m << 1;
        int i1 = i0 + 1;
        wake_out[i0] = s_re[br];
        if (i1 < n) wake_out[i1] = s_im[br];
    }
    __syncthreads();
}

// =============================================================================
// FP64 Scalar Charge-Renormalization Factor (active when |Q0/Q_cur - 1| < 1e-3)
// =============================================================================

__device__ __forceinline__ float compute_q_corr_f32(
    const float* chg_arr,
    int n,
    double dq_d,
    double Q0_d,
    double* s_warp_d,
    int tid,
    int lane,
    int wid,
    int nwarps)
{
    double s = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        s += (double)chg_arr[i];
    }
    s = warp_sum_f64(s);
    if (lane == 0) s_warp_d[wid] = s;
    __syncthreads();
    if (wid == 0) {
        double t = (lane < nwarps) ? s_warp_d[lane] : 0.0;
        t = warp_sum_f64(t);
        if (lane == 0) {
            double q_cur = t * dq_d;
            double r = (q_cur > 1e-12) ? (Q0_d / q_cur) : 1.0;
            // Safety guard: disable rescaling if boundary clipping exceeds 0.1%
            s_warp_d[0] = (fabs(r - 1.0) < 1e-3) ? r : 1.0;
        }
    }
    __syncthreads();
    float q_corr = (float)s_warp_d[0];
    __syncthreads();
    return q_corr;
}

// =============================================================================
// Shared-Memory Block Solvers for Engine A (1D TR-BDF2 PCR & Cubic B-Spline)
// =============================================================================

__device__ __forceinline__ void block_fp_trbdf2_pcr(
    float* s_u,
    int n,
    int tid,
    float r_l,
    float r_l_p1,
    float r_u,
    float r_u_m1,
    float r_fp_inva,
    const float* __restrict__ fp_al,
    const float* __restrict__ fp_be)
{
    float u_orig = (tid < n) ? s_u[tid] : 0.0f;

    float rhs1 = 0.0f;
    if (tid < n) {
        float um = (tid > 0) ? s_u[tid - 1] : 0.0f;
        float up = (tid + 1 < n) ? s_u[tid + 1] : 0.0f;
        float F_j   = (tid > 0)     ? fmaf(-r_u_m1, u_orig, r_l * um) : 0.0f;
        float F_jp1 = (tid + 1 < n) ? fmaf(-r_u,    up,     r_l_p1 * u_orig) : 0.0f;
        rhs1 = u_orig + (F_jp1 - F_j);
    }
    __syncthreads();
    if (tid < n) s_u[tid] = rhs1;
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < FP_PCR_STAGES; ++p) {
        int st = 1 << p;
        float rn = 0.0f;
        if (tid < n) {
            rn = s_u[tid];
            if (tid - st >= 0) rn = fmaf(-__ldg(fp_al + p * n + tid), s_u[tid - st], rn);
            if (tid + st < n)  rn = fmaf(-__ldg(fp_be + p * n + tid), s_u[tid + st], rn);
        }
        __syncthreads();
        if (tid < n) s_u[tid] = rn;
        __syncthreads();
    }

    if (tid < n) {
        float u_star = s_u[tid] * r_fp_inva;
        s_u[tid] = fmaf(TRBDF2_A1, u_star, TRBDF2_A0 * u_orig);
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < FP_PCR_STAGES; ++p) {
        int st = 1 << p;
        float rn = 0.0f;
        if (tid < n) {
            rn = s_u[tid];
            if (tid - st >= 0) rn = fmaf(-__ldg(fp_al + p * n + tid), s_u[tid - st], rn);
            if (tid + st < n)  rn = fmaf(-__ldg(fp_be + p * n + tid), s_u[tid + st], rn);
        }
        __syncthreads();
        if (tid < n) s_u[tid] = rn;
        __syncthreads();
    }

    if (tid < n) s_u[tid] *= r_fp_inva;
    __syncthreads();
}

__device__ __forceinline__ void block_bspline_shift_w4(
    float* s_buf,
    int n,
    int tid,
    const float* __restrict__ bs_al,
    const float* __restrict__ bs_be,
    float r_bs_inva,
    int base_idx,
    float bm1, float b0, float b1, float b2)
{
    #pragma unroll
    for (int p = 0; p < BS_PCR_STAGES; ++p) {
        int st = 1 << p;
        float rn = 0.0f;
        if (tid < n) {
            rn = s_buf[tid];
            if (tid - st >= 0) rn = fmaf(-__ldg(bs_al + p * n + tid), s_buf[tid - st], rn);
            if (tid + st < n)  rn = fmaf(-__ldg(bs_be + p * n + tid), s_buf[tid + st], rn);
        }
        __syncthreads();
        if (tid < n) s_buf[tid] = rn;
        __syncthreads();
    }

    if (tid < n) s_buf[tid] *= r_bs_inva;
    __syncthreads();

    float out_v = 0.0f;
    if (tid < n) {
        int idx = tid + base_idx;
        float cm1 = (idx - 1 >= 0 && idx - 1 < n) ? s_buf[idx - 1] : 0.0f;
        float c0  = (idx     >= 0 && idx     < n) ? s_buf[idx    ] : 0.0f;
        float c1  = (idx + 1 >= 0 && idx + 1 < n) ? s_buf[idx + 1] : 0.0f;
        float c2  = (idx + 2 >= 0 && idx + 2 < n) ? s_buf[idx + 2] : 0.0f;
        out_v = fmaf(bm1, cm1, fmaf(b0, c0, fmaf(b1, c1, b2 * c2)));
    }
    __syncthreads();
    if (tid < n) s_buf[tid] = out_v;
    __syncthreads();
}

// =============================================================================
// Engine A: Persistent Cooperative Multi-SM Kernel (Single-Current, FFT Wake)
// =============================================================================
extern "C" __global__ void vfp_trbdf2_fft_single_coop_fp32_kernel(
    float* __restrict__ psi_a,          // [n, n] row-major [q, p]
    float* __restrict__ psi_b,          // [n, n] scratch [q, p]
    float* __restrict__ psi_T,          // [n, n] transposed [p, q]
    float* __restrict__ psi_T_out,      // [n, n] transposed scratch [p, q]
    float* __restrict__ chg_arr,        // [n] longitudinal charge projection
    double* __restrict__ chg_part,      // [gblocks, n] deterministic per-block FP64 partial sums
    float* __restrict__ wake_f_g,       // [n] FFT wake force buffer
    const float2* __restrict__ z_gpu,   // [FFT_M + 1] impedance pre-scaled by 1/M
    const float2* __restrict__ tw_n,    // [FFT_M] FFT twiddle factors
    const float*  __restrict__ rf_f_arr,// [n] RF restoring force f_RF(q)
    const float*  __restrict__ bs_al,
    const float*  __restrict__ bs_be,
    const float*  __restrict__ bs_inva,
    const float*  __restrict__ fp_l,
    const float*  __restrict__ fp_u,
    const float*  __restrict__ fp_al,
    const float*  __restrict__ fp_be,
    const float*  __restrict__ fp_inva,
    const int*    __restrict__ q_base_half,
    const float4* __restrict__ q_w4_half,
    const int*    __restrict__ q_base_full,
    const float4* __restrict__ q_w4_full,
    double* __restrict__ lam_stack,
    double* __restrict__ lam_p_stack,
    unsigned int* __restrict__ bar_arr,
    unsigned int* __restrict__ bar_sen,
    int n,
    float dq_f,
    float inv_dq_f,
    float dt_f,
    float curr_dt_f,
    double Q0_d,
    int step_start,
    int n_chunk_steps,
    int total_steps,
    int stats_every,
    int renorm_charge)
{
    // Shared memory layout (non-overlapping persistent + unioned scratch):
    //   [0 .. 256)          : s_warp_d[32]  (256 B, aliased with s_warp[32])
    //   [256 .. )           : union of:
    //     - FFT phase       : s_fft_re[FFT_M] + s_fft_im[FFT_M]
    //     - Transpose phase : s_tile[32 * 33]
    //     - p/q-Pass phase  : s_buf[n]
    extern __shared__ unsigned char smem_raw[];
    double* s_warp_d = reinterpret_cast<double*>(smem_raw);
    float*  s_warp   = reinterpret_cast<float*>(smem_raw);
    size_t  off_scr  = 32u * sizeof(double); // 256 B -> 16-byte aligned

    float* s_fft_re = reinterpret_cast<float*>(smem_raw + off_scr);
    float* s_fft_im = s_fft_re + FFT_M;
    float* s_tile   = reinterpret_cast<float*>(smem_raw + off_scr);
    float* s_buf    = reinterpret_cast<float*>(smem_raw + off_scr);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tiles_1d = (n + 31) >> 5;
    const int total_tiles = tiles_1d * tiles_1d;

    float r_bs_inva = 0.0f, r_fp_l = 0.0f, r_fp_l_p1 = 0.0f, r_fp_u = 0.0f, r_fp_u_m1 = 0.0f, r_fp_inva = 0.0f;
    if (tid < n) {
        r_bs_inva = bs_inva[tid];
        r_fp_l    = fp_l[tid];
        r_fp_l_p1 = (tid + 1 < n) ? fp_l[tid + 1] : 0.0f;
        r_fp_u    = fp_u[tid];
        r_fp_u_m1 = (tid > 0) ? fp_u[tid - 1] : 0.0f;
        r_fp_inva = fp_inva[tid];
    }

    unsigned int local_sense = 0u;

    auto do_q_drift = [&](const int* base_tbl, const float4* w4_tbl, bool compute_chg) {
        tiled_transpose_f32(psi_a, psi_T, s_tile, n, bid, nblocks, total_tiles);
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        double chg_acc = 0.0;
        for (int j = bid; j < n; j += nblocks) {
            if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
            __syncthreads();
            int bidx = __ldg(base_tbl + j);
            float4 w4 = __ldg(w4_tbl + j);
            block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, w4.x, w4.y, w4.z, w4.w);
            if (tid < n) {
                float v = s_buf[tid];
                psi_T_out[(size_t)j * (size_t)n + tid] = v;
                if (compute_chg) chg_acc += (double)v;
            }
            __syncthreads();
        }
        if (compute_chg && tid < n) {
            chg_part[(size_t)bid * (size_t)n + tid] = chg_acc;
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        tiled_transpose_f32(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
        // Deterministic fixed-order FP64 reduction + 1D FFT wake force on the last block
        if (compute_chg && bid == nblocks - 1) {
            if (tid < n) {
                double s = 0.0;
                for (int b = 0; b < nblocks; ++b) {
                    s += chg_part[(size_t)b * (size_t)n + tid];
                }
                chg_arr[tid] = (float)(s * (double)dq_f);
            }
            __syncthreads();
            block_fft_wake_f32(chg_arr, wake_f_g, s_fft_re, s_fft_im, z_gpu, tw_n, n);
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
    };

    // Opening half-step q-drift D(dt/2) at step 0
    if (step_start == 0) {
        do_q_drift(q_base_half, q_w4_half, true);
    }

    for (int step = 0; step < n_chunk_steps; ++step) {
        const int k = step_start + step;
        const bool do_stats = (stats_every > 0) && ((k % stats_every) == 0);
        const int snap = do_stats ? (k / stats_every) : 0;
        const bool is_last_global = (k == total_steps - 1);

        // 0) Optional FP64 charge renormalization factor (disabled -> 1.0f)
        float q_corr = renorm_charge
            ? compute_q_corr_f32(chg_arr, n, (double)dq_f, Q0_d, s_warp_d, tid, lane, wid, nwarps)
            : 1.0f;
        float eff_curr_dt = curr_dt_f * q_corr;

        // 0b) Read-only snapshot sampling at the kick point (after full drift, before p-Pass).
        //     Never splits q-drift -> final psi is independent of stats_every.
        //     Both psi_a[i, j] and psi_T_out[j, i] hold the post-drift state (coalesced loads).
        if (do_stats) {
            for (int i = bid; i < n; i += nblocks) {
                float v = (tid < n) ? (psi_a[(size_t)i * (size_t)n + tid] * q_corr) : 0.0f;
                if (tid == 0 || tid == n - 1) v *= 0.5f;
                v = warp_sum_f32(v);
                if (lane == 0) s_warp[wid] = v;
                __syncthreads();
                if (wid == 0) {
                    float ts = (lane < nwarps) ? s_warp[lane] : 0.0f;
                    ts = warp_sum_f32(ts);
                    if (lane == 0) lam_stack[(size_t)snap * (size_t)n + i] = (double)ts * (double)dq_f;
                }
                __syncthreads();
            }
            for (int j = bid; j < n; j += nblocks) {
                float v = (tid < n) ? (psi_T_out[(size_t)j * (size_t)n + tid] * q_corr) : 0.0f;
                if (tid == 0 || tid == n - 1) v *= 0.5f;
                v = warp_sum_f32(v);
                if (lane == 0) s_warp[wid] = v;
                __syncthreads();
                if (wid == 0) {
                    float ts = (lane < nwarps) ? s_warp[lane] : 0.0f;
                    ts = warp_sum_f32(ts);
                    if (lane == 0) lam_p_stack[(size_t)snap * (size_t)n + j] = (double)ts * (double)dq_f;
                }
                __syncthreads();
            }
        }

        // 1) Symmetric 3-Stage p-Pass: FP(dt/2) -> K_p(dt) -> FP(dt/2)
        for (int i = bid; i < n; i += nblocks) {
            if (tid < n) s_buf[tid] = psi_a[(size_t)i * (size_t)n + tid] * q_corr;
            __syncthreads();

            float kick_i = __ldg(wake_f_g + i) * eff_curr_dt;
            float shift_p = (dt_f * __ldg(rf_f_arr + i) - kick_i) * inv_dq_f;
            int bidx;
            float bm1, b0, b1, b2;
            bspline_weights_x6_f32(shift_p, bidx, bm1, b0, b1, b2);

            block_fp_trbdf2_pcr(s_buf, n, tid, r_fp_l, r_fp_l_p1, r_fp_u, r_fp_u_m1, r_fp_inva, fp_al, fp_be);
            block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, bm1, b0, b1, b2);
            block_fp_trbdf2_pcr(s_buf, n, tid, r_fp_l, r_fp_l_p1, r_fp_u, r_fp_u_m1, r_fp_inva, fp_al, fp_be);

            if (tid < n) psi_b[(size_t)i * (size_t)n + tid] = s_buf[tid];
            __syncthreads();
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        tiled_transpose_f32(psi_b, psi_T, s_tile, n, bid, nblocks, total_tiles);

        // 2) q-Pass: merged full drift D(dt) on non-final steps; closing half drift D(dt/2) on final step
        if (!is_last_global) {
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            double chg_acc = 0.0;
            for (int j = bid; j < n; j += nblocks) {
                if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
                __syncthreads();
                int bidx = __ldg(q_base_full + j);
                float4 w4 = __ldg(q_w4_full + j);
                block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, w4.x, w4.y, w4.z, w4.w);
                if (tid < n) {
                    float v = s_buf[tid];
                    psi_T_out[(size_t)j * (size_t)n + tid] = v;
                    chg_acc += (double)v;
                }
                __syncthreads();
            }
            if (tid < n) {
                chg_part[(size_t)bid * (size_t)n + tid] = chg_acc;
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_f32(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            if (bid == nblocks - 1) {
                if (tid < n) {
                    double s = 0.0;
                    for (int b = 0; b < nblocks; ++b) {
                        s += chg_part[(size_t)b * (size_t)n + tid];
                    }
                    chg_arr[tid] = (float)(s * (double)dq_f);
                }
                __syncthreads();
                block_fft_wake_f32(chg_arr, wake_f_g, s_fft_re, s_fft_im, z_gpu, tw_n, n);
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
        } else {
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            for (int j = bid; j < n; j += nblocks) {
                if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
                __syncthreads();
                int bidx = __ldg(q_base_half + j);
                float4 w4 = __ldg(q_w4_half + j);
                block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, w4.x, w4.y, w4.z, w4.w);
                if (tid < n) psi_T_out[(size_t)j * (size_t)n + tid] = s_buf[tid];
                __syncthreads();
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_f32(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
        }
    }
}
"""


# =============================================================================
# Public API (Engine A: Single-Current Cooperative Multi-SM GPU Solver)
# =============================================================================

def run_vfp_trbdf2_fft_fp32(
    psi: np.ndarray,
    q: np.ndarray,
    z_rfft: np.ndarray,
    curr: float,
    del_coeff: float,
    ndt: int,
    n_steps: int,
    stats_every: int,
    lam_stack: np.ndarray,
    lam_p_stack: np.ndarray,
    chunk_steps: Optional[int] = None,
    rf_force: Optional[np.ndarray] = None,
    renormalize_charge: bool = True,
) -> None:
    """Single-current FP32 GPU VFP solver (Engine A) with on-chip FFT wakefield,
    standard 2nd-order symmetric 5-operator 1D Strang splitting (drift dt/2, kick dt),
    global C^2 1D Cubic B-Spline, and Chang-Cooper + TR-BDF2.

    Parameters
    ----------
    psi : ndarray (n, n)
        Initial phase-space distribution (updated in-place with final distribution).
    q : ndarray (n,)
        Uniform normalized longitudinal/momentum grid (q = z / sigma_z0).
    z_rfft : ndarray (N_fft // 2 + 1,), complex
        Impedance spectrum on the dimensionless frequency grid
        `nu_k = 2*pi*k / (N_fft * dq) = omega_k * sigma_z0 / c` (e.g. from
        `wake_to_z_rfft`, `impedance_bbr_rfft`, `impedance_csr_freespace_rfft`,
        `impedance_csr_shielded_rfft`, or `load_impedance_table_rfft`), with
        power-of-2 N_fft >= 2*n - 1.
    curr : float
        Dimensionless beam current parameter (or physical current in mA if `z_rfft`
        is pre-scaled by `C_Z_per_mA`).
    del_coeff : float
        Dimensionless damping coefficient `2 * beta = 2 / (omega_s * tau_d)`.
    ndt : int
        Number of time steps per synchrotron period (`dt = 2*pi / ndt`).
    n_steps : int
        Total number of time steps to advance.
    stats_every : int
        Snapshot recording stride in steps (`<= 0` disables snapshot recording).
    lam_stack : ndarray (n_snap, n)
        Output buffer for longitudinal profiles lambda(q) sampled at the kick point.
    lam_p_stack : ndarray (n_snap, n)
        Output buffer for momentum profiles lambda_p(p) sampled at the kick point.
    chunk_steps : int, optional
        Maximum steps per cooperative kernel launch (defaults to 20000).
    rf_force : ndarray (n,), optional
        RF restoring force f_RF(q) = dV_RF/dq on grid `q` (enters dp/dtau = -f_RF(q) + I*F).
        Defaults to None -> linear RF f_RF(q) = q.
    renormalize_charge : bool, optional
        If True (default), applies per-step FP64 scalar charge renormalization
        `q_corr = Q0 / Q_cur` before each p-Pass whenever `|Q0/Q_cur - 1| < 1e-3`.
        If False, disables charge renormalization strictly (`q_corr = 1.0`).

    Notes
    -----
    Snapshots (`lam_stack`, `lam_p_stack`) are sampled read-only at the kick point
    (immediately after full q-drift and before the p-Pass, at tau_k = (k + 0.5) * dt)
    without splitting the q-drift step, so final `psi` is independent of `stats_every`.
    """
    q64 = np.ascontiguousarray(q, dtype=np.float64)
    n = int(q64.shape[0])
    if n > 1024:
        raise ValueError(f"Single-run cooperative block kernel supports n <= 1024 (got n={n}).")
    if rf_force is None:
        rf_f = np.ascontiguousarray(q64, dtype=np.float32)
    else:
        rf_f = np.ascontiguousarray(rf_force, dtype=np.float32)
        if rf_f.shape != (n,):
            raise ValueError(f"rf_force must have shape ({n},), got {rf_f.shape}.")

    dq = float(q64[1] - q64[0])
    inv_dq = 1.0 / dq
    n_fft, log2_m, z_gpu, tw_n = _prepare_fft_gpu_tables(z_rfft, n)
    m_fft = n_fft // 2

    dt = 2.0 * math.pi / float(ndt)
    half_dt = 0.5 * dt

    ones = np.ones(n, dtype=np.float64)
    fours = np.full(n, 4.0, dtype=np.float64)
    bs_al, bs_be, bs_inva, n_bs_pcr = _build_general_pcr_tables_fp32(ones, fours, ones, tol=1e-8)
    assert n_bs_pcr <= 4
    if n_bs_pcr < 4:
        bs_al = np.pad(bs_al, ((0, 4 - n_bs_pcr), (0, 0)))
        bs_be = np.pad(bs_be, ((0, 4 - n_bs_pcr), (0, 0)))

    fp_tbl = _build_chang_cooper_trbdf2_tables_fp32(q64, del_coeff, half_dt)
    q_base_h, q_w4_h = _build_q_shift_table_fp32(q64, half_dt)
    q_base_f, q_w4_f = _build_q_shift_table_fp32(q64, dt)

    rt = get_cuda_runtime()
    src = (
        _TRBDF2_FFT_FP32_CUDA_TEMPLATE
        .replace("__FP_PCR_STAGES__", str(fp_tbl["n_fp_pcr"]))
        .replace("__FFT_M__", str(m_fft))
        .replace("__FFT_LOG2M__", str(log2_m))
    )
    funcs = rt.compile_module(src, ["vfp_trbdf2_fft_single_coop_fp32_kernel"])
    fn = funcs["vfp_trbdf2_fft_single_coop_fp32_kernel"]

    psi_init = np.ascontiguousarray(psi, dtype=np.float32)
    Q0_d = float(np.sum(np.asarray(psi, dtype=np.float64)) * dq * dq)
    chg_init = np.ascontiguousarray(np.sum(np.asarray(psi, dtype=np.float64), axis=1) * dq, dtype=np.float32)

    n_snap = (n_steps + stats_every - 1) // stats_every if stats_every > 0 else 1
    bsize = max(64, ((n + 31) // 32) * 32)

    off_scr = 32 * 8
    smem_fft = off_scr + 2 * m_fft * 4
    smem_tile = off_scr + 32 * 33 * 4
    smem_line = off_scr + n * 4
    smem_bytes = max(smem_fft, smem_tile, smem_line)
    if smem_bytes > rt.max_smem:
        raise ValueError(f"Required SMEM ({smem_bytes} B) exceeds GPU limit ({rt.max_smem} B).")

    max_bpm = rt.max_active_blocks_per_sm(fn, bsize, smem_bytes)
    gblocks = min(max(1, max_bpm * rt.sm_count), max(1, n))
    c_steps = int(chunk_steps) if chunk_steps is not None else 20000
    renorm_flag = 1 if bool(renormalize_charge) else 0

    ptrs = {}
    try:
        for name, arr in [
            ("pa", psi_init), ("chg", chg_init), ("z_gpu", z_gpu), ("tw_n", tw_n), ("rf", rf_f),
            ("bs_al", bs_al), ("bs_be", bs_be), ("bs_inva", bs_inva),
            ("fp_l", fp_tbl["l_fp"]), ("fp_u", fp_tbl["u_fp"]),
            ("fp_al", fp_tbl["pcr_al"]), ("fp_be", fp_tbl["pcr_be"]), ("fp_inva", fp_tbl["pcr_inva"]),
            ("qbh", q_base_h), ("qwh", q_w4_h), ("qbf", q_base_f), ("qwf", q_w4_f),
        ]:
            ptrs[name] = rt.alloc(arr.nbytes)
            rt.htod(ptrs[name], arr)
        for name, nbytes in [
            ("pb", psi_init.nbytes), ("pT", psi_init.nbytes), ("pTo", psi_init.nbytes),
            ("chg_part", gblocks * n * 8), ("wfg", n * 4),
            ("lam", n_snap * n * 8), ("lamp", n_snap * n * 8), ("ba", 4), ("bs", 4),
        ]:
            ptrs[name] = rt.alloc(nbytes)
            rt.memset_zero(ptrs[name], nbytes)

        curr_dt = float(float(curr) * dt)
        done = 0
        while done < n_steps:
            now = min(c_steps, n_steps - done)
            rt.memset_zero(ptrs["ba"], 4)
            rt.memset_zero(ptrs["bs"], 4)
            args = [
                ptrs["pa"], ptrs["pb"], ptrs["pT"], ptrs["pTo"], ptrs["chg"], ptrs["chg_part"], ptrs["wfg"],
                ptrs["z_gpu"], ptrs["tw_n"], ptrs["rf"],
                ptrs["bs_al"], ptrs["bs_be"], ptrs["bs_inva"],
                ptrs["fp_l"], ptrs["fp_u"],
                ptrs["fp_al"], ptrs["fp_be"], ptrs["fp_inva"],
                ptrs["qbh"], ptrs["qwh"], ptrs["qbf"], ptrs["qwf"],
                ptrs["lam"], ptrs["lamp"], ptrs["ba"], ptrs["bs"],
                ctypes.c_int(n),
                ctypes.c_float(dq), ctypes.c_float(inv_dq),
                ctypes.c_float(dt), ctypes.c_float(curr_dt),
                ctypes.c_double(Q0_d),
                ctypes.c_int(done), ctypes.c_int(now),
                ctypes.c_int(n_steps), ctypes.c_int(stats_every),
                ctypes.c_int(renorm_flag),
            ]
            rt.launch(fn, (gblocks, 1, 1), (bsize, 1, 1), smem_bytes, args, cooperative=True)
            rt.sync()
            done += now

        psi_out = np.empty((n, n), dtype=np.float32)
        rt.dtoh(psi_out, ptrs["pa"])
        psi[...] = psi_out
        if stats_every > 0:
            lam_h = np.empty((n_snap, n), dtype=np.float64)
            lamp_h = np.empty((n_snap, n), dtype=np.float64)
            rt.dtoh(lam_h, ptrs["lam"])
            rt.dtoh(lamp_h, ptrs["lamp"])
            lam_stack[:n_snap, :] = lam_h
            lam_p_stack[:n_snap, :] = lamp_h
    finally:
        for p in ptrs.values():
            rt.free(p)


def solve_haissinski(
    q: np.ndarray,
    dq: float,
    z_rfft: np.ndarray,
    curr: float,
    rf_force: Optional[np.ndarray] = None,
    lam_init: Optional[np.ndarray] = None,
    max_iter: int = 300,
    tol: float = 1e-13,
    m_hist: int = 10,
    beta: float = 0.6,
    rcond: float = 1e-12,
    continuation: bool = True,
    return_info: bool = False,
):
    """Solve the static Haissinski equilibrium equation using Type-II Anderson
    Acceleration (column-normalized SVD least squares) with positivity safeguard
    and automatic current-continuation fallback for strongly distorted regimes:

        lambda(q) = C * exp( -V_RF(q) + curr * integral_{q_min}^{q} F[lambda](q') dq' )

    where F[lambda] = IRFFT( RFFT(lambda, N_fft) * z_rfft )[:n].

    Parameters
    ----------
    q : ndarray (n,)
        Uniform normalized longitudinal coordinate grid.
    dq : float
        Grid spacing `q[1] - q[0]`.
    z_rfft : ndarray (N_fft // 2 + 1,), complex
        Dimensionless impedance spectrum on `nu_k = 2*pi*k / (N_fft * dq)`.
    curr : float
        Beam current parameter matching `z_rfft` scaling.
    rf_force : ndarray (n,), optional
        RF restoring force f_RF(q) = dV_RF/dq (None -> linear RF f_RF(q) = q).
    lam_init : ndarray (n,), optional
        Optional initial density guess (defaults to zero-current Boltzmann profile).
    max_iter : int
        Maximum Anderson iterations per solve stage (default 300).
    tol : float
        Stopping tolerance on `max|G(lambda) - lambda|` (default 1e-13).
    m_hist : int
        Anderson acceleration history window depth (default 10; 0 = damped Picard).
    beta : float
        Fixed-point mixing parameter in `(0, 1]` (default 0.6).
    rcond : float
        Relative singular-value cutoff for column-normalized SVD least squares.
    continuation : bool
        If True (default), automatically ramps current from 0 to `curr` when a
        direct solve does not converge (e.g. extreme inductive potential-well distortion).
    return_info : bool
        If False (default), returns `(lam, F)`. If True, returns `(lam, F, info_dict)`.
    """
    q64 = np.asarray(q, dtype=np.float64)
    dq64 = float(dq)
    n = int(q64.size)
    z64 = np.asarray(z_rfft, dtype=np.complex128).ravel()
    nf = (int(z64.size) - 1) * 2
    if nf < 2 * n - 1 or (nf & (nf - 1)) != 0:
        raise ValueError(f"Invalid z_rfft length {z64.size} for grid size n={n}.")

    if rf_force is None:
        v_rf = 0.5 * q64 * q64
    else:
        rf64 = np.asarray(rf_force, dtype=np.float64)
        if rf64.shape != (n,):
            raise ValueError(f"rf_force must have shape ({n},), got {rf64.shape}.")
        v_rf = np.zeros(n, dtype=np.float64)
        v_rf[1:] = np.cumsum(0.5 * (rf64[:-1] + rf64[1:]) * dq64)
        v_rf -= v_rf[n // 2]

    def _default_lam0() -> np.ndarray:
        expo0 = -v_rf
        expo0 -= float(np.max(expo0))
        l0 = np.exp(expo0)
        l0 /= float(np.sum(l0)) * dq64
        return l0

    def _run_aa(
        c_val: float, l_start: np.ndarray, stage_max_iter: int, stage_beta: float
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        def g_map(lam_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            F_loc = np.fft.irfft(np.fft.rfft(lam_in, n=nf) * z64, n=nf)[:n]
            vw = np.zeros(n, dtype=np.float64)
            vw[1:] = np.cumsum(0.5 * (F_loc[:-1] + F_loc[1:]) * dq64)
            expo = -v_rf + c_val * vw
            expo -= float(np.max(expo))
            lam_g = np.exp(expo)
            lam_g /= float(np.sum(lam_g)) * dq64
            return lam_g, F_loc

        lam = np.maximum(np.asarray(l_start, dtype=np.float64), 0.0)
        lam /= float(np.sum(lam)) * dq64
        g, F = g_map(lam)
        if c_val == 0.0:
            return lam, F, 1, 0.0

        r = g - lam
        r_inf = float(np.max(np.abs(r)))
        if r_inf < tol:
            return g, F, 1, r_inf
        r_norm = float(np.linalg.norm(r))

        dX: list[np.ndarray] = []
        dR: list[np.ndarray] = []
        for it in range(1, stage_max_iter + 1):
            mk = len(dR)
            if mk == 0:
                lam_next = (1.0 - stage_beta) * lam + stage_beta * g
            else:
                R_mat = np.column_stack(dR)
                X_mat = np.column_stack(dX)
                # Column-normalize R_mat before SVD least squares for optimal conditioning
                col_n = np.linalg.norm(R_mat, axis=0)
                valid = col_n > 1e-15 * max(r_norm, 1.0)
                if not np.any(valid):
                    lam_next = (1.0 - stage_beta) * lam + stage_beta * g
                else:
                    R_v = R_mat[:, valid] / col_n[valid]
                    X_v = X_mat[:, valid] / col_n[valid]
                    gamma, *_ = np.linalg.lstsq(R_v, r, rcond=rcond)
                    lam_next = lam + stage_beta * r - (X_v + stage_beta * R_v) @ gamma

            # Project back onto the probability simplex (non-negative, unit integral)
            lam_next = np.maximum(lam_next, 0.0)
            s_next = float(np.sum(lam_next)) * dq64
            if not np.isfinite(s_next) or s_next <= 0.0:
                dX.clear()
                dR.clear()
                damp = min(0.15, 0.5 * stage_beta)
                lam_next = (1.0 - damp) * lam + damp * g
                lam_next /= float(np.sum(lam_next)) * dq64
            else:
                lam_next /= s_next

            g_next, F_next = g_map(lam_next)
            r_next = g_next - lam_next
            r_next_norm = float(np.linalg.norm(r_next))

            # Residual-spike safeguard: clear history and take a damped Picard step
            if mk > 0 and r_next_norm > 5.0 * max(r_norm, 1e-15):
                dX.clear()
                dR.clear()
                damp = min(0.15, 0.5 * stage_beta)
                lam_next = (1.0 - damp) * lam + damp * g
                lam_next /= float(np.sum(lam_next)) * dq64
                g_next, F_next = g_map(lam_next)
                r_next = g_next - lam_next
                r_next_norm = float(np.linalg.norm(r_next))

            r_inf = float(np.max(np.abs(r_next)))
            if m_hist > 0:
                dX.append(lam_next - lam)
                dR.append(r_next - r)
                if len(dR) > m_hist:
                    dX.pop(0)
                    dR.pop(0)

            lam, g, F, r, r_norm = lam_next, g_next, F_next, r_next, r_next_norm
            if r_inf < tol:
                return g, F, it, r_inf

        return lam, F, stage_max_iter, r_inf

    c_target = float(curr)
    l0 = _default_lam0() if lam_init is None else np.asarray(lam_init, dtype=np.float64)
    lam, F, total_iters, err = _run_aa(c_target, l0, int(max_iter), float(beta))
    used_cont = False

    # Adaptive current-continuation fallback for extreme wake distortion
    if continuation and err >= tol and c_target != 0.0:
        used_cont = True
        lam_c = _default_lam0()
        F_c = np.zeros(n, dtype=np.float64)
        c_cur = 0.0
        step_c = 0.25 * c_target
        min_step = abs(c_target) * 1e-3
        cont_beta = min(float(beta), 0.2)
        while abs(c_target - c_cur) > 1e-14 * max(abs(c_target), 1.0):
            c_try = c_target if abs(c_target - c_cur) <= abs(step_c) * 1.0001 else (c_cur + step_c)
            lam_t, F_t, it_t, err_t = _run_aa(c_try, lam_c, int(max_iter), cont_beta)
            total_iters += it_t
            if err_t < tol:
                lam_c, F_c, c_cur, err = lam_t, F_t, c_try, err_t
                if it_t < 60:
                    step_c = min(abs(step_c) * 1.5, abs(c_target)) * math.copysign(1.0, c_target)
            else:
                step_c *= 0.5
                cont_beta = max(cont_beta * 0.5, 0.02)
                if abs(step_c) < min_step:
                    lam_c, F_c, err = lam_t, F_t, err_t
                    break
        lam, F = lam_c, F_c

    if return_info:
        return lam, F, {
            "iters": int(total_iters),
            "residual": float(err),
            "converged": bool(err < tol),
            "used_continuation": used_cont,
        }
    return lam, F


__all__ = [
    "gpu_info",
    "fft_size_for_grid",
    "wake_to_z_rfft",
    "impedance_bbr_rfft",
    "impedance_csr_freespace_rfft",
    "impedance_csr_shielded_rfft",
    "load_impedance_table_rfft",
    "solve_haissinski",
    "rms_series",
    "calc",
    "run_vfp_trbdf2_fft_fp32",
]
