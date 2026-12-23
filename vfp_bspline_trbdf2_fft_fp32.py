"""Ultra-fast FP32 GPU-parallel VFP Solver (Pure Frequency-Domain FFT Wake + Vectorized Engine B):
Full Symmetric 5-Operator 1D Strang Splitting + Global C^2 1D Cubic B-Spline
+ Chang-Cooper Exponential Fitting + TR-BDF2 L-Stable Implicit Integration
+ In-Kernel Shared-Memory Half-Size Real FFT Wakefield + Adaptive float2/float4 SIMD Sweep.

Governing equation (Warnock & Ellison 2000, SLAC-PUB-8404; general RF potential V_RF(q)):
    d(psi)/dtau + p * d(psi)/dq - (f_RF(q) - I * F(q, tau)) * d(psi)/dp
        = del_coeff * d/dp (p * psi + d(psi)/dp)
where f_RF(q) = dV_RF/dq defaults to linear RF f_RF(q) = q (or user-supplied `rf_force`),
del_coeff = 2*beta = 2 / (omega_s * tau_d), and time integration uses standard 2nd-order
symmetric 5-operator Strang splitting (half-drift dt/2, merged full-drift dt, RF+wake kick dt).

Collective wakefield force (pure frequency-domain FFT in both Engine A & Engine B):
    F(q) = IFFT( Z_rfft(nu) * FFT(lambda(q), N_fft) )[:n]
where q = z / sigma_z0 is the dimensionless longitudinal coordinate,
nu = omega * sigma_z0 / c is the conjugate dimensionless frequency sampled at
    nu_k = 2 * pi * k / (N_fft * dq) = omega_k * sigma_z0 / c,   k = 0..N_fft/2,
and N_fft = 2^ceil(log2(2*n - 1)) provides exact zero-padded linear convolution
without wrap-around aliasing.

Key upgrades over `vfp_bspline_trbdf2_fp32.py`:
1. Pure in-kernel shared-memory half-size Real-to-Complex FFT (zero cuFFT dependency):
   - Packs length-N_fft real signal into length-M = N_fft/2 complex buffer -> 2x smaller
     SMEM (only 2 KB/curr for N_fft=512, 4 KB/curr for N_fft=1024) and half the stages.
   - Bit-reversal-free DIT forward + DIF inverse via single-instruction `__brev()` folding.
   - Works natively with any complex impedance spectrum Z_rfft (BBR, shielded CSR,
     resistive wall, IW2D/CST tables) or the exact zero-padded Fourier transform of an
     existing discrete wake array via `wake_to_z_rfft()`.
2. Vectorized Engine B (`run_scan_trbdf2_fft_fp32`):
   - Templated AoSoA SIMD sweep over V in {1, 2, 4} currents per block (`float` / `float2`
     / `float4`), turning all 10 Thomas LU sweeps, q-Pass, 32x33 transpose, and on-chip FFT
     into aligned coalesced 64-bit/128-bit vector instructions (`LDG.64/128`, `STG.64/128`).
   - Adaptive `vec_width='auto'` fills all GPU SMs (e.g. float2 on 60 currents / 24 SMs,
     float4 on 96+ currents).
   - 4-register sliding window in B-Spline evaluation cuts `buf` memory traffic by 4x.
3. 100% standalone, zero heavy dependencies (pure `ctypes` CUDA Driver + NVRTC).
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
        opts = [f"--gpu-architecture={arch}", "--std=c++17", "--use_fast_math"]
        if extra_opts:
            opts.extend(extra_opts)

        key_str = f"trbdf2_fft_fp32_v1|{arch}|{' '.join(opts)}|{self.nvrtc_version}|{source}"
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
# Precomputed FP64 -> FP32 Tables:
#   1) B-Spline tridiag(1, 4, 1) PCR (4 stages) & Thomas LU
#   2) Static 1D q-Pass B-Spline shift tables (half-step & merged full-step)
#   3) Chang-Cooper + TR-BDF2 half-step matrix A_fp (Thomas LU & adaptive PCR)
# =============================================================================

_TRBDF2_ALPHA = 1.0 - math.sqrt(2.0) / 2.0


def _build_general_pcr_tables_fp32(
    l_in: np.ndarray,
    a_in: np.ndarray,
    u_in: np.ndarray,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute exact variable-coefficient PCR tables in FP64 -> FP32."""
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


def _build_bspline_thomas_fp32(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact Thomas LU factors for c_{k-1} + 4 c_k + c_{k+1} = f_k."""
    d = np.empty(n, dtype=np.float64)
    m = np.zeros(n, dtype=np.float64)
    d[0] = 4.0
    for k in range(1, n):
        m[k] = 1.0 / d[k - 1]
        d[k] = 4.0 - m[k]
    return np.ascontiguousarray(m, dtype=np.float32), np.ascontiguousarray(1.0 / d, dtype=np.float32)


def _build_q_shift_table_fp32(q64: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute 1D q-Pass B-Spline integer offsets & exact-sum-6.0 FP32 weights."""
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
    implicit matrix A_fp = I - alpha * (dt/2) * M, plus both Thomas LU & adaptive PCR tables.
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

    d_fp = np.empty(n, dtype=np.float64)
    m_fp = np.zeros(n, dtype=np.float64)
    d_fp[0] = b_fp[0]
    for k in range(1, n):
        m_fp[k] = l_fp[k] / d_fp[k - 1]
        d_fp[k] = b_fp[k] - m_fp[k] * u_fp[k - 1]

    fp_pcr_al, fp_pcr_be, fp_pcr_inva, n_fp_pcr = _build_general_pcr_tables_fp32(
        l_fp, b_fp, u_fp, tol=1e-9
    )

    return {
        "l_fp": np.ascontiguousarray(l_fp, dtype=np.float32),
        "u_fp": np.ascontiguousarray(u_fp, dtype=np.float32),
        "m_fp": np.ascontiguousarray(m_fp, dtype=np.float32),
        "invd_fp": np.ascontiguousarray(1.0 / d_fp, dtype=np.float32),
        "pcr_al": fp_pcr_al,
        "pcr_be": fp_pcr_be,
        "pcr_inva": fp_pcr_inva,
        "n_fp_pcr": int(n_fp_pcr),
    }


# =============================================================================
# Pure FP32 CUDA C++ Kernels:
#   - Half-Size Real FFT Wakefield (zero cuFFT, zero bit-reversal passes!)
#   - Engine A: Persistent Cooperative Multi-SM Kernel (Shared-Memory PCR + FFT)
#   - Engine B: Vectorized AoSoA float/float2/float4 Sweep (Thomas LU + FFT)
# =============================================================================

_TRBDF2_FFT_FP32_CUDA_TEMPLATE = r"""
static constexpr int BS_PCR_STAGES = 4;
static constexpr int FP_PCR_STAGES = __FP_PCR_STAGES__;
static constexpr int FFT_M         = __FFT_M__;
static constexpr int FFT_LOG2M     = __FFT_LOG2M__;

static constexpr float TRBDF2_A1 = 1.2071067811865475f;   // (1 + sqrt(2)) / 2
static constexpr float TRBDF2_A0 = -0.20710678118654752f; // (1 - sqrt(2)) / 2

// =============================================================================
// SIMD Vector Math Abstraction: VecTraits<1> (float), <2> (float2), <4> (float4)
// =============================================================================

template<int V> struct VecTraits;

template<> struct VecTraits<1> {
    using T = float;
    __device__ __forceinline__ static T zero() { return 0.0f; }
    __device__ __forceinline__ static T splat(float s) { return s; }
    __device__ __forceinline__ static T add(T a, T b) { return a + b; }
    __device__ __forceinline__ static T sub(T a, T b) { return a - b; }
    __device__ __forceinline__ static T mul(T a, T b) { return a * b; }
    __device__ __forceinline__ static T mul_s(T a, float s) { return a * s; }
    __device__ __forceinline__ static T fma_s(float s, T a, T b) { return fmaf(s, a, b); }
    __device__ __forceinline__ static T fma_v(T a, T b, T c) { return fmaf(a, b, c); }
    __device__ __forceinline__ static float get(T v, int) { return v; }
    __device__ __forceinline__ static void set(T& v, int, float x) { v = x; }
};

template<> struct VecTraits<2> {
    using T = float2;
    __device__ __forceinline__ static T zero() { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static T splat(float s) { return make_float2(s, s); }
    __device__ __forceinline__ static T add(T a, T b) { return make_float2(a.x + b.x, a.y + b.y); }
    __device__ __forceinline__ static T sub(T a, T b) { return make_float2(a.x - b.x, a.y - b.y); }
    __device__ __forceinline__ static T mul(T a, T b) { return make_float2(a.x * b.x, a.y * b.y); }
    __device__ __forceinline__ static T mul_s(T a, float s) { return make_float2(a.x * s, a.y * s); }
    __device__ __forceinline__ static T fma_s(float s, T a, T b) {
        return make_float2(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y));
    }
    __device__ __forceinline__ static T fma_v(T a, T b, T c) {
        return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
    }
    __device__ __forceinline__ static float get(T v, int l) { return (l == 0) ? v.x : v.y; }
    __device__ __forceinline__ static void set(T& v, int l, float x) {
        if (l == 0) v.x = x; else v.y = x;
    }
};

template<> struct VecTraits<4> {
    using T = float4;
    __device__ __forceinline__ static T zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    __device__ __forceinline__ static T splat(float s) { return make_float4(s, s, s, s); }
    __device__ __forceinline__ static T add(T a, T b) {
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    __device__ __forceinline__ static T sub(T a, T b) {
        return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    }
    __device__ __forceinline__ static T mul(T a, T b) {
        return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }
    __device__ __forceinline__ static T mul_s(T a, float s) {
        return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
    }
    __device__ __forceinline__ static T fma_s(float s, T a, T b) {
        return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
    }
    __device__ __forceinline__ static T fma_v(T a, T b, T c) {
        return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
    }
    __device__ __forceinline__ static float get(T v, int l) {
        if (l == 0) return v.x;
        if (l == 1) return v.y;
        if (l == 2) return v.z;
        return v.w;
    }
    __device__ __forceinline__ static void set(T& v, int l, float x) {
        if (l == 0) v.x = x;
        else if (l == 1) v.y = x;
        else if (l == 2) v.z = x;
        else v.w = x;
    }
};

// =============================================================================
// Basic Warp Reductions, Grid Sync, B-Spline Weights & Tiled Transpose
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

template<typename VecT>
__device__ __forceinline__ void tiled_transpose_vec(
    const VecT* __restrict__ src,
    VecT* __restrict__ dst,
    VecT* s_tile,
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
// In-Kernel Shared-Memory Half-Size Real FFT Wake Convolution (Templated over V!)
// =============================================================================
// Computes F[0..n-1] = IRFFT( RFFT(chg[0..n-1], 2*M) * Z_rfft, 2*M )[:n]
// in-place using length-M complex DIT forward + DIF inverse (zero bit-reversal passes!).
// `z_gpu[0..M]` is pre-scaled by `1.0f / M` on host.
template<int V>
__device__ __forceinline__ void block_fft_wake_vec(
    const typename VecTraits<V>::T* __restrict__ chg_in,
    typename VecTraits<V>::T* __restrict__ wake_out,
    typename VecTraits<V>::T* s_re,
    typename VecTraits<V>::T* s_im,
    const float2* __restrict__ z_gpu,
    const float2* __restrict__ tw_n,
    int n)
{
    using VT = VecTraits<V>;
    using VecT = typename VT::T;
    const int tid = threadIdx.x;

    // 1) Pack real signal chg_in[0..n-1] (zero-padded to 2*M) into bit-reversed complex s_re/s_im
    for (int m = tid; m < FFT_M; m += blockDim.x) {
        unsigned int br = __brev((unsigned int)m) >> (32 - FFT_LOG2M);
        int i0 = m << 1;
        int i1 = i0 + 1;
        s_re[br] = (i0 < n) ? chg_in[i0] : VT::zero();
        s_im[br] = (i1 < n) ? chg_in[i1] : VT::zero();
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

            VecT ar = s_re[i0];
            VecT ai = s_im[i0];
            VecT br = s_re[i1];
            VecT bi = s_im[i1];

            // t = w * b = (w.x*br - w.y*bi, w.x*bi + w.y*br)
            VecT tr = VT::fma_s(w.x, br, VT::mul_s(bi, -w.y));
            VecT ti = VT::fma_s(w.x, bi, VT::mul_s(br,  w.y));

            s_re[i0] = VT::add(ar, tr);
            s_im[i0] = VT::add(ai, ti);
            s_re[i1] = VT::sub(ar, tr);
            s_im[i1] = VT::sub(ai, ti);
        }
        __syncthreads();
    }

    // 3) Real-to-Complex Unpack -> Multiply by Z_gpu[k] -> Complex-to-Real Repack (100% in-place!)
    if (tid == 0) {
        // k = 0 and Nyquist k = M
        VecT z0r = s_re[0];
        VecT z0i = s_im[0];
        VecT x0  = VT::add(z0r, z0i);
        VecT xm  = VT::sub(z0r, z0i);
        float h0 = __ldg(&z_gpu[0].x);
        float hm = __ldg(&z_gpu[FFT_M].x);
        VecT y0  = VT::mul_s(x0, h0);
        VecT ym  = VT::mul_s(xm, hm);
        s_re[0]  = VT::mul_s(VT::add(y0, ym), 0.5f);
        s_im[0]  = VT::mul_s(VT::sub(y0, ym), 0.5f);

        // k = M/2 (self-conjugate bin)
        const int mh = FFT_M >> 1;
        VecT zhr = s_re[mh];
        VecT zhi = s_im[mh]; // X[M/2] = conj(Z[M/2]) = (zhr, -zhi)
        float2 hh = __ldg(z_gpu + mh);
        // Y[M/2] = (zhr - i*zhi) * (hh.x + i*hh.y)
        VecT yhr = VT::fma_s(hh.x, zhr, VT::mul_s(zhi,  hh.y));
        VecT yhi = VT::fma_s(hh.y, zhr, VT::mul_s(zhi, -hh.x));
        // U[M/2] = conj(Y[M/2])
        s_re[mh] = yhr;
        s_im[mh] = VT::mul_s(yhi, -1.0f);
    }

    for (int k = tid + 1; k < (FFT_M >> 1); k += blockDim.x) {
        int km = FFT_M - k;
        VecT z1r = s_re[k];
        VecT z1i = s_im[k];
        VecT z2r = s_re[km];
        VecT z2i = s_im[km];

        // E = 0.5*(Z1 + conj(Z2)),  O = -0.5i*(Z1 - conj(Z2))
        VecT er = VT::mul_s(VT::add(z1r, z2r), 0.5f);
        VecT ei = VT::mul_s(VT::sub(z1i, z2i), 0.5f);
        VecT or_ = VT::mul_s(VT::add(z1i, z2i), 0.5f);
        VecT oi  = VT::mul_s(VT::sub(z2r, z1r), 0.5f);

        // B = W_N^k * O
        float2 wk = __ldg(tw_n + k);
        VecT br = VT::fma_s(wk.x, or_, VT::mul_s(oi, -wk.y));
        VecT bi = VT::fma_s(wk.x, oi,  VT::mul_s(or_, wk.y));

        // X[k] = E + B,   X[M-k] = conj(E - B)
        VecT x1r = VT::add(er, br);
        VecT x1i = VT::add(ei, bi);
        VecT x2r = VT::sub(er, br);
        VecT x2i = VT::sub(bi, ei);

        // Y[k] = X[k] * H[k],   Y[M-k] = X[M-k] * H[M-k]
        float2 h1 = __ldg(z_gpu + k);
        float2 h2 = __ldg(z_gpu + km);
        VecT y1r = VT::fma_s(h1.x, x1r, VT::mul_s(x1i, -h1.y));
        VecT y1i = VT::fma_s(h1.x, x1i, VT::mul_s(x1r,  h1.y));
        VecT y2r = VT::fma_s(h2.x, x2r, VT::mul_s(x2i, -h2.y));
        VecT y2i = VT::fma_s(h2.x, x2i, VT::mul_s(x2r,  h2.y));

        // P = Y1 + conj(Y2),  D = Y1 - conj(Y2)
        VecT pr = VT::add(y1r, y2r);
        VecT pi = VT::sub(y1i, y2i);
        VecT dr = VT::sub(y1r, y2r);
        VecT di = VT::add(y1i, y2i);

        // Q = conj(W_N^k) * D = (wk.x - i*wk.y) * (dr + i*di)
        VecT qr = VT::fma_s(wk.x, dr, VT::mul_s(di,  wk.y));
        VecT qi = VT::fma_s(wk.x, di, VT::mul_s(dr, -wk.y));

        // U[k]   = 0.5 * (P + i*Q)       = 0.5 * (pr - qi,  pi + qr)
        // U[M-k] = 0.5 * conj(P - i*Q)   = 0.5 * (pr + qi, -pi + qr)
        s_re[k]  = VT::mul_s(VT::sub(pr, qi), 0.5f);
        s_im[k]  = VT::mul_s(VT::add(pi, qr), 0.5f);
        s_re[km] = VT::mul_s(VT::add(pr, qi), 0.5f);
        s_im[km] = VT::mul_s(VT::sub(qr, pi), 0.5f);
    }
    __syncthreads();

    // 4) Inverse length-M DIF FFT (unnormalized; 1/M already folded into z_gpu!)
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

            VecT ar = s_re[i0];
            VecT ai = s_im[i0];
            VecT br = s_re[i1];
            VecT bi = s_im[i1];

            s_re[i0] = VT::add(ar, br);
            s_im[i0] = VT::add(ai, bi);

            // d = a - b; out1 = conj(w) * d = (w.x*dr + w.y*di, w.x*di - w.y*dr)
            VecT dr = VT::sub(ar, br);
            VecT di = VT::sub(ai, bi);
            s_re[i1] = VT::fma_s(w.x, dr, VT::mul_s(di,  w.y));
            s_im[i1] = VT::fma_s(w.x, di, VT::mul_s(dr, -w.y));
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
// Exact FP64 Scalar Charge-Conservation Factor (per lane for VecT)
// =============================================================================

template<int V>
__device__ __forceinline__ typename VecTraits<V>::T compute_q_corr_vec(
    const typename VecTraits<V>::T* chg_arr,
    int n,
    double dq_d,
    double Q0_d,
    double* s_warp_d,
    int tid,
    int lane,
    int wid,
    int nwarps)
{
    using VT = VecTraits<V>;
    typename VT::T res = VT::splat(1.0f);
    #pragma unroll
    for (int l = 0; l < V; ++l) {
        double s = 0.0;
        for (int i = tid; i < n; i += blockDim.x) {
            s += (double)VT::get(chg_arr[i], l);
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
                s_warp_d[0] = (fabs(r - 1.0) < 1e-3) ? r : 1.0;
            }
        }
        __syncthreads();
        VT::set(res, l, (float)s_warp_d[0]);
        __syncthreads();
    }
    return res;
}

// =============================================================================
// Shared-Memory Block Helpers for Engine A (100% In-Place 3-Stage p-Pass)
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
// Engine A: Persistent Cooperative Multi-SM Kernel (SINGLE-CURRENT, FFT Wake)
// =============================================================================
extern "C" __global__ void vfp_trbdf2_fft_single_coop_fp32_kernel(
    float* __restrict__ psi_a,          // [n, n] row-major [q, p]
    float* __restrict__ psi_b,          // [n, n] scratch [q, p]
    float* __restrict__ psi_T,          // [n, n] transposed [p, q]
    float* __restrict__ psi_T_out,      // [n, n] transposed scratch [p, q]
    float* __restrict__ chg_arr,        // [n]
    float* __restrict__ wake_f_g,       // [n] FFT wake force buffer (computed in-flight!)
    const float2* __restrict__ z_gpu,   // [FFT_M + 1] pre-scaled by 1/M
    const float2* __restrict__ tw_n,    // [FFT_M]
    const float*  __restrict__ rf_f_arr, // [n] RF restoring force f_RF(q) (default q)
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
    int stats_every)
{
    // Shared memory layout (strictly non-overlapping persistent + unioned scratch):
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
        tiled_transpose_vec<float>(psi_a, psi_T, s_tile, n, bid, nblocks, total_tiles);
        if (compute_chg && bid == 0 && tid < n) chg_arr[tid] = 0.0f;
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        for (int j = bid; j < n; j += nblocks) {
            if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
            __syncthreads();
            int bidx = __ldg(base_tbl + j);
            float4 w4 = __ldg(w4_tbl + j);
            block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, w4.x, w4.y, w4.z, w4.w);
            if (tid < n) {
                float v = s_buf[tid];
                psi_T_out[(size_t)j * (size_t)n + tid] = v;
                if (compute_chg) atomicAdd(chg_arr + tid, v * dq_f);
            }
            __syncthreads();
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

        tiled_transpose_vec<float>(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
        // Overlap 1D FFT wake calculation on the last block (idle during transpose when nblocks > total_tiles)!
        if (compute_chg && bid == nblocks - 1) {
            block_fft_wake_vec<1>(chg_arr, wake_f_g, s_fft_re, s_fft_im, z_gpu, tw_n, n);
        }
        grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
    };

    if (step_start == 0) {
        do_q_drift(q_base_half, q_w4_half, true);
    }

    for (int step = 0; step < n_chunk_steps; ++step) {
        const int k = step_start + step;
        const bool do_stats = (stats_every > 0) && ((k % stats_every) == 0);
        const int snap = do_stats ? (k / stats_every) : 0;
        const bool is_last_global = (k == total_steps - 1);

        // 0) Exact FP64 charge conservation factor (wake_f_g is already computed & L1-warm!)
        float q_corr = compute_q_corr_vec<1>(chg_arr, n, (double)dq_f, Q0_d, s_warp_d, tid, lane, wid, nwarps);
        float eff_curr_dt = curr_dt_f * q_corr;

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

        tiled_transpose_vec<float>(psi_b, psi_T, s_tile, n, bid, nblocks, total_tiles);

        // 2) q-Pass (merged full drift on non-snapshot steps)
        if (!do_stats && !is_last_global) {
            if (bid == 0 && tid < n) chg_arr[tid] = 0.0f;
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            for (int j = bid; j < n; j += nblocks) {
                if (tid < n) s_buf[tid] = psi_T[(size_t)j * (size_t)n + tid];
                __syncthreads();
                int bidx = __ldg(q_base_full + j);
                float4 w4 = __ldg(q_w4_full + j);
                block_bspline_shift_w4(s_buf, n, tid, bs_al, bs_be, r_bs_inva, bidx, w4.x, w4.y, w4.z, w4.w);
                if (tid < n) {
                    float v = s_buf[tid];
                    psi_T_out[(size_t)j * (size_t)n + tid] = v;
                    atomicAdd(chg_arr + tid, v * dq_f);
                }
                __syncthreads();
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_vec<float>(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            if (bid == nblocks - 1) {
                block_fft_wake_vec<1>(chg_arr, wake_f_g, s_fft_re, s_fft_im, z_gpu, tw_n, n);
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
                if (do_stats) {
                    float v = (tid < n) ? s_buf[tid] : 0.0f;
                    if (tid == 0 || tid == n - 1) v *= 0.5f;
                    v = warp_sum_f32(v);
                    if (lane == 0) s_warp[wid] = v;
                    __syncthreads();
                    if (wid == 0) {
                        float ts = (lane < nwarps) ? s_warp[lane] : 0.0f;
                        ts = warp_sum_f32(ts);
                        if (lane == 0) lam_p_stack[(size_t)snap * (size_t)n + j] = (double)ts * (double)dq_f;
                    }
                }
                __syncthreads();
            }
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            tiled_transpose_vec<float>(psi_T_out, psi_a, s_tile, n, bid, nblocks, total_tiles);
            grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);

            if (do_stats) {
                for (int i = bid; i < n; i += nblocks) {
                    float v = (tid < n) ? psi_a[(size_t)i * (size_t)n + tid] : 0.0f;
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
                grid_sync(bar_arr, bar_sen, (unsigned int)nblocks, local_sense);
            }
            if (!is_last_global) {
                do_q_drift(q_base_half, q_w4_half, true);
            }
        }
    }
}

// =============================================================================
// Engine B: Vectorized AoSoA SIMD Sweep Kernel (V in {1, 2, 4} Currents / Block)
//   - All 10 Thomas LU sweeps, q-Pass, 32x33 transpose, and on-chip FFT are
//     vectorized in float / float2 / float4 (aligned LDG.64/128 & STG.64/128).
//   - 4-register sliding window in B-Spline eval cuts `buf` reads by 4x!
// =============================================================================
template<int V>
__device__ __forceinline__ void vfp_trbdf2_fft_scan_impl(
    typename VecTraits<V>::T* __restrict__ psi_col_all,  // [n_groups, n, n] layout [p, q]
    typename VecTraits<V>::T* __restrict__ psi_row_all,  // [n_groups, n, n] layout [q, p]
    typename VecTraits<V>::T* __restrict__ buf_all,      // [n_groups, n, n] scratch
    typename VecTraits<V>::T* __restrict__ chg_all,      // [n_groups, n]
    const typename VecTraits<V>::T* __restrict__ curr_vec_arr, // [n_groups]
    const float*  __restrict__ q_f_arr,
    const float*  __restrict__ rf_f_arr,
    const float2* __restrict__ z_gpu,
    const float2* __restrict__ tw_n,
    const float*  __restrict__ th_m,
    const float*  __restrict__ th_invd,
    const float*  __restrict__ fp_l,
    const float*  __restrict__ fp_u,
    const float*  __restrict__ fp_m,
    const float*  __restrict__ fp_invd,
    const int*    __restrict__ q_base_half,
    const float4* __restrict__ q_w4_half,
    const int*    __restrict__ q_base_full,
    const float4* __restrict__ q_w4_full,
    double* __restrict__ rms_all,        // [b_count, max_rms]
    int*    __restrict__ count_all,      // [b_count]
    int b_count,
    int n,
    float dq_f,
    float inv_dq_f,
    float dt_f,
    double Q0_d,
    int step_start,
    int n_chunk_steps,
    int total_steps,
    int stats_every,
    int start_snap,
    int max_rms)
{
    using VT = VecTraits<V>;
    using VecT = typename VT::T;

    const int g = blockIdx.x;
    const int c_base = g * V;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const size_t n2 = (size_t)n * (size_t)n;
    const int tiles_1d = (n + 31) >> 5;
    const int total_tiles = tiles_1d * tiles_1d;

    VecT* psi_col = psi_col_all + (size_t)g * n2;
    VecT* psi_row = psi_row_all + (size_t)g * n2;
    VecT* buf     = buf_all     + (size_t)g * n2;
    VecT* chg_g   = chg_all     + (size_t)g * (size_t)n;

    // Shared memory layout:
    //   persistent: s_chg[n], s_wake_f[n], s_warp_d[32]
    //   scratch (unioned, non-overlapping):
    //     - s_fft_re[FFT_M] + s_fft_im[FFT_M]
    //     - s_tile[32 * 33]
    //     - s_lam_p[n] (VecT)
    extern __shared__ unsigned char smem_raw[];
    VecT* s_chg = reinterpret_cast<VecT*>(smem_raw);
    size_t off1 = ((size_t)n * sizeof(VecT) + 15u) & ~((size_t)15u);
    VecT* s_wake_f = reinterpret_cast<VecT*>(smem_raw + off1);
    size_t off2 = off1 + (((size_t)n * sizeof(VecT) + 15u) & ~((size_t)15u));
    double* s_warp_d = reinterpret_cast<double*>(smem_raw + off2);
    size_t off3 = off2 + 32u * sizeof(double); // 256 bytes -> 16-byte aligned

    VecT* s_fft_re = reinterpret_cast<VecT*>(smem_raw + off3);
    VecT* s_fft_im = s_fft_re + FFT_M;
    VecT* s_tile   = reinterpret_cast<VecT*>(smem_raw + off3);
    VecT* s_lam_p  = reinterpret_cast<VecT*>(smem_raw + off3);

    for (int idx = tid; idx < n; idx += blockDim.x) {
        s_chg[idx] = chg_g[idx];
    }
    __syncthreads();

    const VecT curr_dt_v = VT::mul_s(curr_vec_arr[g], dt_f);
    int count = (c_base < b_count) ? count_all[c_base] : 0;

    auto load_buf_row = [&](int idx, int col) -> VecT {
        return (idx >= 0 && idx < n) ? buf[(size_t)idx * (size_t)n + col] : VT::zero();
    };

    auto do_q_drift = [&](const int* base_tbl, const float4* w4_tbl, bool to_col, bool compute_chg, bool record_lam_p) {
        for (int j = tid; j < n; j += blockDim.x) {
            VecT y = psi_row[j];
            buf[j] = y;
            for (int i = 1; i < n; ++i) {
                y = VT::fma_s(-__ldg(th_m + i), y, psi_row[(size_t)i * (size_t)n + j]);
                buf[(size_t)i * (size_t)n + j] = y;
            }
            VecT cv = VT::mul_s(y, __ldg(th_invd + (n - 1)));
            buf[(size_t)(n - 1) * (size_t)n + j] = cv;
            for (int i = n - 2; i >= 0; --i) {
                cv = VT::mul_s(VT::sub(buf[(size_t)i * (size_t)n + j], cv), __ldg(th_invd + i));
                buf[(size_t)i * (size_t)n + j] = cv;
            }

            // 4-register sliding window B-Spline evaluation (1 vector load per i instead of 4!)
            int bidx = __ldg(base_tbl + j);
            float4 w4 = __ldg(w4_tbl + j);
            VecT c_m1 = load_buf_row(bidx - 1, j);
            VecT c_0  = load_buf_row(bidx,     j);
            VecT c_1  = load_buf_row(bidx + 1, j);
            VecT lp_sum = VT::zero();
            for (int i = 0; i < n; ++i) {
                VecT c_2 = load_buf_row(i + bidx + 2, j);
                VecT v = VT::fma_s(w4.x, c_m1, VT::fma_s(w4.y, c_0, VT::fma_s(w4.z, c_1, VT::mul_s(c_2, w4.w))));
                psi_row[(size_t)i * (size_t)n + j] = v;
                if (record_lam_p) {
                    lp_sum = VT::add(lp_sum, (i == 0 || i == n - 1) ? VT::mul_s(v, 0.5f) : v);
                }
                c_m1 = c_0;
                c_0  = c_1;
                c_1  = c_2;
            }
            if (record_lam_p) s_lam_p[j] = VT::mul_s(lp_sum, dq_f);
        }
        __syncthreads();
        if (to_col) {
            tiled_transpose_vec<VecT>(psi_row, psi_col, s_tile, n, 0, 1, total_tiles);
            if (compute_chg) {
                for (int i = tid; i < n; i += blockDim.x) {
                    VecT s = VT::zero();
                    for (int j = 0; j < n; ++j) s = VT::add(s, psi_col[(size_t)j * (size_t)n + i]);
                    s_chg[i] = VT::mul_s(s, dq_f);
                }
                __syncthreads();
            }
        }
    };

    if (step_start == 0) {
        do_q_drift(q_base_half, q_w4_half, true, true, false);
    }

    for (int step = 0; step < n_chunk_steps; ++step) {
        const int k = step_start + step;
        const bool do_stats = (stats_every > 0) && ((k % stats_every) == 0) && ((k / stats_every) >= start_snap);
        const bool is_last = (k == total_steps - 1);

        // 0) Exact FP64 charge conservation factor + On-chip Vectorized Half-Size Real FFT wake!
        VecT q_corr = compute_q_corr_vec<V>(s_chg, n, (double)dq_f, Q0_d, s_warp_d, tid, lane, wid, nwarps);
        block_fft_wake_vec<V>(s_chg, s_wake_f, s_fft_re, s_fft_im, z_gpu, tw_n, n);
        VecT eff_curr_dt_v = VT::mul(curr_dt_v, q_corr);

        // 1) Symmetric 3-Stage p-Pass on psi_col[j, i] (fully vectorized across V currents!)
        for (int i = tid; i < n; i += blockDim.x) {
            // --- 1a) Pre-kick FP(dt/2) TR-BDF2 ---
            VecT u_cur = VT::mul(psi_col[i], q_corr);
            VecT F_prev = VT::zero();
            VecT y = VT::zero();
            for (int j = 0; j < n; ++j) {
                psi_col[(size_t)j * (size_t)n + i] = u_cur;
                VecT u_next = (j + 1 < n) ? VT::mul(psi_col[(size_t)(j + 1) * (size_t)n + i], q_corr) : VT::zero();
                VecT F_next = (j + 1 < n)
                    ? VT::fma_s(-__ldg(fp_u + j), u_next, VT::mul_s(u_cur, __ldg(fp_l + j + 1)))
                    : VT::zero();
                VecT r = VT::add(u_cur, VT::sub(F_next, F_prev));
                y = (j == 0) ? r : VT::fma_s(-__ldg(fp_m + j), y, r);
                buf[(size_t)j * (size_t)n + i] = y;
                F_prev = F_next;
                u_cur  = u_next;
            }
            VecT us = VT::mul_s(y, __ldg(fp_invd + (n - 1)));
            buf[(size_t)(n - 1) * (size_t)n + i] = us;
            for (int j = n - 2; j >= 0; --j) {
                us = VT::mul_s(VT::fma_s(-__ldg(fp_u + j), us, buf[(size_t)j * (size_t)n + i]), __ldg(fp_invd + j));
                buf[(size_t)j * (size_t)n + i] = us;
            }
            y = VT::fma_s(TRBDF2_A1, buf[i], VT::mul_s(psi_col[i], TRBDF2_A0));
            buf[i] = y;
            for (int j = 1; j < n; ++j) {
                VecT r2 = VT::fma_s(TRBDF2_A1, buf[(size_t)j * (size_t)n + i],
                                    VT::mul_s(psi_col[(size_t)j * (size_t)n + i], TRBDF2_A0));
                y = VT::fma_s(-__ldg(fp_m + j), y, r2);
                buf[(size_t)j * (size_t)n + i] = y;
            }
            VecT uh = VT::mul_s(y, __ldg(fp_invd + (n - 1)));
            psi_col[(size_t)(n - 1) * (size_t)n + i] = uh;
            for (int j = n - 2; j >= 0; --j) {
                uh = VT::mul_s(VT::fma_s(-__ldg(fp_u + j), uh, buf[(size_t)j * (size_t)n + i]), __ldg(fp_invd + j));
                psi_col[(size_t)j * (size_t)n + i] = uh;
            }

            // --- 1b) Full-step B-Spline Thomas LU (psi_col -> c in buf) ---
            y = psi_col[i];
            buf[i] = y;
            for (int j = 1; j < n; ++j) {
                y = VT::fma_s(-__ldg(th_m + j), y, psi_col[(size_t)j * (size_t)n + i]);
                buf[(size_t)j * (size_t)n + i] = y;
            }
            VecT cv = VT::mul_s(y, __ldg(th_invd + (n - 1)));
            buf[(size_t)(n - 1) * (size_t)n + i] = cv;
            for (int j = n - 2; j >= 0; --j) {
                cv = VT::mul_s(VT::sub(buf[(size_t)j * (size_t)n + i], cv), __ldg(th_invd + j));
                buf[(size_t)j * (size_t)n + i] = cv;
            }

            // Compute per-lane B-Spline shifts from on-chip FFT wake force s_wake_f[i]
            VecT kick_v = VT::mul(s_wake_f[i], eff_curr_dt_v);
            float q_rf = dt_f * __ldg(rf_f_arr + i);
            int bidx[V];
            VecT bm1_v, b0_v, b1_v, b2_v;
            bool same_bidx = true;
            #pragma unroll
            for (int l = 0; l < V; ++l) {
                float shift_p = (q_rf - VT::get(kick_v, l)) * inv_dq_f;
                float bm1_l, b0_l, b1_l, b2_l;
                bspline_weights_x6_f32(shift_p, bidx[l], bm1_l, b0_l, b1_l, b2_l);
                VT::set(bm1_v, l, bm1_l);
                VT::set(b0_v,  l, b0_l);
                VT::set(b1_v,  l, b1_l);
                VT::set(b2_v,  l, b2_l);
                if (l > 0 && bidx[l] != bidx[0]) same_bidx = false;
            }

            // --- 1c) FUSED B-Spline 4-pt Eval (Sliding Window!) + Post-kick FP(dt/2) Stage 1 ---
            if (same_bidx) {
                // Fast aligned vector path: 1 vector load per j!
                int b0i = bidx[0];
                VecT c_m1 = load_buf_row(b0i - 1, i);
                VecT c_0  = load_buf_row(b0i,     i);
                VecT c_1  = load_buf_row(b0i + 1, i);
                VecT c_2  = load_buf_row(b0i + 2, i);
                u_cur = VT::fma_v(bm1_v, c_m1, VT::fma_v(b0_v, c_0, VT::fma_v(b1_v, c_1, VT::mul(b2_v, c_2))));
                c_m1 = c_0; c_0 = c_1; c_1 = c_2;

                F_prev = VT::zero();
                y = VT::zero();
                for (int j = 0; j < n; ++j) {
                    VecT u_next = VT::zero();
                    if (j + 1 < n) {
                        c_2 = load_buf_row(j + 1 + b0i + 2, i);
                        u_next = VT::fma_v(bm1_v, c_m1, VT::fma_v(b0_v, c_0, VT::fma_v(b1_v, c_1, VT::mul(b2_v, c_2))));
                        c_m1 = c_0; c_0 = c_1; c_1 = c_2;
                    }
                    psi_col[(size_t)j * (size_t)n + i] = u_cur;
                    VecT F_next = (j + 1 < n)
                        ? VT::fma_s(-__ldg(fp_u + j), u_next, VT::mul_s(u_cur, __ldg(fp_l + j + 1)))
                        : VT::zero();
                    VecT r = VT::add(u_cur, VT::sub(F_next, F_prev));
                    y = (j == 0) ? r : VT::fma_s(-__ldg(fp_m + j), y, r);
                    psi_row[(size_t)j * (size_t)n + i] = y;
                    F_prev = F_next;
                    u_cur  = u_next;
                }
            } else {
                // General per-lane offset path (still 1 scalar load per lane per j via sliding window!)
                const float* buf_s = reinterpret_cast<const float*>(buf);
                auto load_lane = [&](int idx, int l) -> float {
                    return (idx >= 0 && idx < n) ? buf_s[((size_t)idx * (size_t)n + i) * V + l] : 0.0f;
                };
                VecT c_m1, c_0, c_1, c_2;
                #pragma unroll
                for (int l = 0; l < V; ++l) {
                    VT::set(c_m1, l, load_lane(bidx[l] - 1, l));
                    VT::set(c_0,  l, load_lane(bidx[l],     l));
                    VT::set(c_1,  l, load_lane(bidx[l] + 1, l));
                    VT::set(c_2,  l, load_lane(bidx[l] + 2, l));
                }
                u_cur = VT::fma_v(bm1_v, c_m1, VT::fma_v(b0_v, c_0, VT::fma_v(b1_v, c_1, VT::mul(b2_v, c_2))));
                c_m1 = c_0; c_0 = c_1; c_1 = c_2;

                F_prev = VT::zero();
                y = VT::zero();
                for (int j = 0; j < n; ++j) {
                    VecT u_next = VT::zero();
                    if (j + 1 < n) {
                        #pragma unroll
                        for (int l = 0; l < V; ++l) {
                            VT::set(c_2, l, load_lane(j + 1 + bidx[l] + 2, l));
                        }
                        u_next = VT::fma_v(bm1_v, c_m1, VT::fma_v(b0_v, c_0, VT::fma_v(b1_v, c_1, VT::mul(b2_v, c_2))));
                        c_m1 = c_0; c_0 = c_1; c_1 = c_2;
                    }
                    psi_col[(size_t)j * (size_t)n + i] = u_cur;
                    VecT F_next = (j + 1 < n)
                        ? VT::fma_s(-__ldg(fp_u + j), u_next, VT::mul_s(u_cur, __ldg(fp_l + j + 1)))
                        : VT::zero();
                    VecT r = VT::add(u_cur, VT::sub(F_next, F_prev));
                    y = (j == 0) ? r : VT::fma_s(-__ldg(fp_m + j), y, r);
                    psi_row[(size_t)j * (size_t)n + i] = y;
                    F_prev = F_next;
                    u_cur  = u_next;
                }
            }

            // Post-kick Stage 1 backward sweep -> u^* in psi_row
            us = VT::mul_s(y, __ldg(fp_invd + (n - 1)));
            psi_row[(size_t)(n - 1) * (size_t)n + i] = us;
            for (int j = n - 2; j >= 0; --j) {
                us = VT::mul_s(VT::fma_s(-__ldg(fp_u + j), us, psi_row[(size_t)j * (size_t)n + i]), __ldg(fp_invd + j));
                psi_row[(size_t)j * (size_t)n + i] = us;
            }
            // Post-kick Stage 2 (BDF2) fused forward sweep -> buf
            y = VT::fma_s(TRBDF2_A1, psi_row[i], VT::mul_s(psi_col[i], TRBDF2_A0));
            buf[i] = y;
            for (int j = 1; j < n; ++j) {
                VecT r2 = VT::fma_s(TRBDF2_A1, psi_row[(size_t)j * (size_t)n + i],
                                    VT::mul_s(psi_col[(size_t)j * (size_t)n + i], TRBDF2_A0));
                y = VT::fma_s(-__ldg(fp_m + j), y, r2);
                buf[(size_t)j * (size_t)n + i] = y;
            }
            // Post-kick Stage 2 backward sweep -> final p-Pass in psi_col
            uh = VT::mul_s(y, __ldg(fp_invd + (n - 1)));
            psi_col[(size_t)(n - 1) * (size_t)n + i] = uh;
            for (int j = n - 2; j >= 0; --j) {
                uh = VT::mul_s(VT::fma_s(-__ldg(fp_u + j), uh, buf[(size_t)j * (size_t)n + i]), __ldg(fp_invd + j));
                psi_col[(size_t)j * (size_t)n + i] = uh;
            }
        }
        __syncthreads();

        tiled_transpose_vec<VecT>(psi_col, psi_row, s_tile, n, 0, 1, total_tiles);

        // 2) q-Pass on psi_row[i, j]
        if (!do_stats && !is_last) {
            do_q_drift(q_base_full, q_w4_full, true, true, false);
        } else {
            do_q_drift(q_base_half, q_w4_half, false, false, do_stats);
            if (do_stats) {
                #pragma unroll
                for (int l = 0; l < V; ++l) {
                    int c_idx = c_base + l;
                    if (c_idx < b_count) {
                        double p_ctr = 0.0;
                        for (int j = tid; j < n; j += blockDim.x) {
                            p_ctr += (double)VT::get(s_lam_p[j], l) * (double)__ldg(q_f_arr + j) * (double)dq_f;
                        }
                        p_ctr = warp_sum_f64(p_ctr);
                        if (lane == 0) s_warp_d[wid] = p_ctr;
                        __syncthreads();
                        if (wid == 0) {
                            double ctr = (lane < nwarps) ? s_warp_d[lane] : 0.0;
                            ctr = warp_sum_f64(ctr);
                            if (lane == 0) s_warp_d[0] = ctr;
                        }
                        __syncthreads();
                        double ctr = s_warp_d[0];
                        __syncthreads();

                        double p_acc = 0.0;
                        for (int j = tid; j < n; j += blockDim.x) {
                            double d = (double)__ldg(q_f_arr + j) - ctr;
                            p_acc += d * d * fabs((double)VT::get(s_lam_p[j], l)) * (double)dq_f;
                        }
                        p_acc = warp_sum_f64(p_acc);
                        if (lane == 0) s_warp_d[wid] = p_acc;
                        __syncthreads();
                        if (wid == 0) {
                            double acc = (lane < nwarps) ? s_warp_d[lane] : 0.0;
                            acc = warp_sum_f64(acc);
                            if (lane == 0 && count < max_rms) {
                                rms_all[(size_t)c_idx * (size_t)max_rms + count] = sqrt(acc);
                            }
                        }
                        __syncthreads();
                    }
                }
                count += 1;
            }
            if (!is_last) {
                do_q_drift(q_base_half, q_w4_half, true, true, false);
            }
        }
    }

    for (int i = tid; i < n; i += blockDim.x) chg_g[i] = s_chg[i];
    if (tid == 0) {
        #pragma unroll
        for (int l = 0; l < V; ++l) {
            if (c_base + l < b_count) count_all[c_base + l] = count;
        }
    }
}

extern "C" __global__ void vfp_trbdf2_fft_scan_v1_kernel(
    float* __restrict__ psi_col_all, float* __restrict__ psi_row_all,
    float* __restrict__ buf_all, float* __restrict__ chg_all,
    const float* __restrict__ curr_vec_arr, const float* __restrict__ q_f_arr,
    const float* __restrict__ rf_f_arr,
    const float2* __restrict__ z_gpu, const float2* __restrict__ tw_n,
    const float* __restrict__ th_m, const float* __restrict__ th_invd,
    const float* __restrict__ fp_l, const float* __restrict__ fp_u,
    const float* __restrict__ fp_m, const float* __restrict__ fp_invd,
    const int* __restrict__ q_base_half, const float4* __restrict__ q_w4_half,
    const int* __restrict__ q_base_full, const float4* __restrict__ q_w4_full,
    double* __restrict__ rms_all, int* __restrict__ count_all,
    int b_count, int n, float dq_f, float inv_dq_f, float dt_f,
    double Q0_d, int step_start, int n_chunk_steps, int total_steps,
    int stats_every, int start_snap, int max_rms)
{
    vfp_trbdf2_fft_scan_impl<1>(
        psi_col_all, psi_row_all, buf_all, chg_all, curr_vec_arr, q_f_arr, rf_f_arr, z_gpu, tw_n,
        th_m, th_invd, fp_l, fp_u, fp_m, fp_invd, q_base_half, q_w4_half, q_base_full, q_w4_full,
        rms_all, count_all, b_count, n, dq_f, inv_dq_f, dt_f,
        Q0_d, step_start, n_chunk_steps, total_steps, stats_every, start_snap, max_rms);
}

extern "C" __global__ void vfp_trbdf2_fft_scan_v2_kernel(
    float2* __restrict__ psi_col_all, float2* __restrict__ psi_row_all,
    float2* __restrict__ buf_all, float2* __restrict__ chg_all,
    const float2* __restrict__ curr_vec_arr, const float* __restrict__ q_f_arr,
    const float* __restrict__ rf_f_arr,
    const float2* __restrict__ z_gpu, const float2* __restrict__ tw_n,
    const float* __restrict__ th_m, const float* __restrict__ th_invd,
    const float* __restrict__ fp_l, const float* __restrict__ fp_u,
    const float* __restrict__ fp_m, const float* __restrict__ fp_invd,
    const int* __restrict__ q_base_half, const float4* __restrict__ q_w4_half,
    const int* __restrict__ q_base_full, const float4* __restrict__ q_w4_full,
    double* __restrict__ rms_all, int* __restrict__ count_all,
    int b_count, int n, float dq_f, float inv_dq_f, float dt_f,
    double Q0_d, int step_start, int n_chunk_steps, int total_steps,
    int stats_every, int start_snap, int max_rms)
{
    vfp_trbdf2_fft_scan_impl<2>(
        psi_col_all, psi_row_all, buf_all, chg_all, curr_vec_arr, q_f_arr, rf_f_arr, z_gpu, tw_n,
        th_m, th_invd, fp_l, fp_u, fp_m, fp_invd, q_base_half, q_w4_half, q_base_full, q_w4_full,
        rms_all, count_all, b_count, n, dq_f, inv_dq_f, dt_f,
        Q0_d, step_start, n_chunk_steps, total_steps, stats_every, start_snap, max_rms);
}

extern "C" __global__ void vfp_trbdf2_fft_scan_v4_kernel(
    float4* __restrict__ psi_col_all, float4* __restrict__ psi_row_all,
    float4* __restrict__ buf_all, float4* __restrict__ chg_all,
    const float4* __restrict__ curr_vec_arr, const float* __restrict__ q_f_arr,
    const float* __restrict__ rf_f_arr,
    const float2* __restrict__ z_gpu, const float2* __restrict__ tw_n,
    const float* __restrict__ th_m, const float* __restrict__ th_invd,
    const float* __restrict__ fp_l, const float* __restrict__ fp_u,
    const float* __restrict__ fp_m, const float* __restrict__ fp_invd,
    const int* __restrict__ q_base_half, const float4* __restrict__ q_w4_half,
    const int* __restrict__ q_base_full, const float4* __restrict__ q_w4_full,
    double* __restrict__ rms_all, int* __restrict__ count_all,
    int b_count, int n, float dq_f, float inv_dq_f, float dt_f,
    double Q0_d, int step_start, int n_chunk_steps, int total_steps,
    int stats_every, int start_snap, int max_rms)
{
    vfp_trbdf2_fft_scan_impl<4>(
        psi_col_all, psi_row_all, buf_all, chg_all, curr_vec_arr, q_f_arr, rf_f_arr, z_gpu, tw_n,
        th_m, th_invd, fp_l, fp_u, fp_m, fp_invd, q_base_half, q_w4_half, q_base_full, q_w4_full,
        rms_all, count_all, b_count, n, dq_f, inv_dq_f, dt_f,
        Q0_d, step_start, n_chunk_steps, total_steps, stats_every, start_snap, max_rms);
}
"""


# =============================================================================
# Public API (Pure Frequency-Domain FFT Wake + Vectorized Engine B)
# =============================================================================

def _scan_smem_bytes(n: int, m_fft: int, vec_w: int) -> int:
    elem_sz = 4 * vec_w
    off1 = (n * elem_sz + 15) & ~15
    off2 = off1 + ((n * elem_sz + 15) & ~15)
    off3 = off2 + 32 * 8
    scratch = max(
        2 * m_fft * elem_sz,   # s_fft_re + s_fft_im
        32 * 33 * elem_sz,     # s_tile
        n * elem_sz,           # s_lam_p
    )
    return off3 + scratch + 64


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
) -> None:
    """Single-current FP32 GPU VFP solver with pure frequency-domain on-chip FFT wake,
    standard 2nd-order symmetric 5-operator 1D Strang splitting (drift dt/2, kick dt),
    global C^2 1D Cubic B-Spline, and Chang-Cooper + TR-BDF2.

    Parameters
    ----------
    psi : ndarray (n, n)
        Initial phase-space distribution (updated in-place with final distribution).
    q : ndarray (n,)
        Uniform normalized longitudinal/momentum grid (q = z / sigma_z0).
    z_rfft : ndarray (N_fft // 2 + 1,), complex
        Impedance spectrum sampled on the dimensionless frequency grid
        `nu_k = 2*pi*k / (N_fft * dq) = omega_k * sigma_z0 / c` (e.g. from
        `wake_to_z_rfft`, `impedance_bbr_rfft`, `impedance_csr_freespace_rfft`,
        or `impedance_csr_shielded_rfft`), with power-of-2 N_fft >= 2*n - 1.
    rf_force : ndarray (n,), optional
        RF restoring force f_RF(q) = dV_RF/dq on grid `q` (enters dp/dtau = -f_RF(q) + I*F).
        Defaults to None -> linear RF f_RF(q) = q.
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
            ("wfg", n * 4),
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
                ptrs["pa"], ptrs["pb"], ptrs["pT"], ptrs["pTo"], ptrs["chg"], ptrs["wfg"],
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


def run_scan_trbdf2_fft_fp32(
    q: np.ndarray,
    z_rfft: np.ndarray,
    curr_list: np.ndarray,
    del_coeff: float,
    ndt: int,
    n_steps: int,
    stats_every: int,
    start_snap: int,
    vec_width: Union[str, int] = "auto",
    chunk_steps: Optional[int] = None,
    block_size: Optional[int] = None,
    psi0: Optional[np.ndarray] = None,
    rf_force: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-current parallel FP32 GPU sweep with pure frequency-domain on-chip FFT wake,
    standard 2nd-order Strang splitting (drift dt/2, kick dt), and adaptive AoSoA SIMD
    vectorization (`vec_width='auto'` | 1 | 2 | 4).

    `z_rfft` is sampled on the dimensionless frequency grid
    `nu_k = 2*pi*k / (N_fft * dq) = omega_k * sigma_z0 / c` (`k = 0..N_fft/2`).
    `rf_force` optionally specifies nonlinear RF restoring force f_RF(q) = dV_RF/dq
    (length n); defaults to None -> linear RF f_RF(q) = q.
    """
    q64 = np.ascontiguousarray(q, dtype=np.float64)
    curr_f = np.ascontiguousarray(curr_list, dtype=np.float32)
    n = int(q64.shape[0])
    n_curr = int(curr_f.shape[0])
    if n_curr == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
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

    th_m, th_invd = _build_bspline_thomas_fp32(n)
    fp_tbl = _build_chang_cooper_trbdf2_tables_fp32(q64, del_coeff, half_dt)
    q_base_h, q_w4_h = _build_q_shift_table_fp32(q64, half_dt)
    q_base_f, q_w4_f = _build_q_shift_table_fp32(q64, dt)

    rt = get_cuda_runtime()

    # L2-aware balanced wave sizing + adaptive SIMD vector width V in {1, 2, 4}
    bytes_per_curr = 3 * n * n * 4
    l2_max_curr = max(rt.sm_count, int((rt.l2_cache_bytes * 1.05) // bytes_per_curr))
    n_waves = max(1, (n_curr + l2_max_curr - 1) // l2_max_curr)
    wave_curr = (n_curr + n_waves - 1) // n_waves

    if vec_width == "auto":
        min_v4_blocks = max(1, (2 * rt.sm_count) // 3)
        if wave_curr >= 4 * min_v4_blocks and _scan_smem_bytes(n, m_fft, 4) <= rt.max_smem:
            v_w = 4
        elif wave_curr >= 2 * rt.sm_count and _scan_smem_bytes(n, m_fft, 2) <= rt.max_smem:
            v_w = 2
        else:
            v_w = 1
    else:
        v_w = int(vec_width)
        if v_w not in (1, 2, 4):
            raise ValueError(f"vec_width must be 'auto', 1, 2, or 4 (got {vec_width!r}).")

    smem_bytes = _scan_smem_bytes(n, m_fft, v_w)
    if smem_bytes > rt.max_smem:
        raise ValueError(
            f"vec_width={v_w} requires {smem_bytes} B SMEM > GPU limit {rt.max_smem} B; "
            f"try a smaller vec_width."
        )

    kname = f"vfp_trbdf2_fft_scan_v{v_w}_kernel"
    src = (
        _TRBDF2_FFT_FP32_CUDA_TEMPLATE
        .replace("__FP_PCR_STAGES__", "1")
        .replace("__FFT_M__", str(m_fft))
        .replace("__FFT_LOG2M__", str(log2_m))
    )
    funcs = rt.compile_module(src, [kname])
    fn = funcs[kname]

    q_f = np.ascontiguousarray(q64, dtype=np.float32)
    if psi0 is None:
        g1d = np.exp(-0.5 * q64 * q64) / math.sqrt(2.0 * math.pi)
        psi0_64 = np.outer(g1d, g1d)
    else:
        psi0_64 = np.asarray(psi0, dtype=np.float64)
    psi0_f = np.ascontiguousarray(psi0_64, dtype=np.float32)
    Q0_d = float(np.sum(psi0_64) * dq * dq)
    chg0_f = np.ascontiguousarray(np.sum(psi0_64, axis=1) * dq, dtype=np.float32)

    n_snap = (n_steps + stats_every - 1) // stats_every if stats_every > 0 else 0
    max_rms = max(1, n_snap - start_snap)
    bsize = int(block_size) if block_size is not None else min(512, max(64, ((n + 31) // 32) * 32))

    # Align balanced wave capacity to a multiple of v_w while keeping working set L2-resident
    batch_cap = min(n_curr, max(v_w, ((wave_curr + v_w - 1) // v_w) * v_w))

    c_steps = int(chunk_steps) if chunk_steps is not None else 6000
    means = np.empty(n_curr, dtype=np.float64)
    stds = np.empty(n_curr, dtype=np.float64)

    shared_ptrs = {}
    try:
        for name, arr in [
            ("qf", q_f), ("rf", rf_f), ("z_gpu", z_gpu), ("tw_n", tw_n),
            ("tm", th_m), ("ti", th_invd),
            ("fp_l", fp_tbl["l_fp"]), ("fp_u", fp_tbl["u_fp"]),
            ("fp_m", fp_tbl["m_fp"]), ("fp_invd", fp_tbl["invd_fp"]),
            ("qbh", q_base_h), ("qwh", q_w4_h), ("qbf", q_base_f), ("qwf", q_w4_f),
        ]:
            shared_ptrs[name] = rt.alloc(arr.nbytes)
            rt.htod(shared_ptrs[name], arr)

        pos = 0
        while pos < n_curr:
            b_count = min(batch_cap, n_curr - pos)
            n_groups = (b_count + v_w - 1) // v_w

            curr_pad = np.zeros(n_groups * v_w, dtype=np.float32)
            curr_pad[:b_count] = curr_f[pos : pos + b_count]
            curr_vec = np.ascontiguousarray(curr_pad.reshape(n_groups, v_w), dtype=np.float32)

            # AoSoA layout: [n_groups, n, n, v_w] -> directly maps to VecT[n_groups, n, n]
            psi_batch = np.ascontiguousarray(
                np.broadcast_to(psi0_f[None, :, :, None], (n_groups, n, n, v_w)).copy(),
                dtype=np.float32,
            )
            chg_batch = np.ascontiguousarray(
                np.broadcast_to(chg0_f[None, :, None], (n_groups, n, v_w)).copy(),
                dtype=np.float32,
            )

            d_pc = rt.alloc(psi_batch.nbytes)
            d_pr = rt.alloc(psi_batch.nbytes)
            d_bf = rt.alloc(psi_batch.nbytes)
            d_chg = rt.alloc(chg_batch.nbytes)
            d_cu = rt.alloc(curr_vec.nbytes)
            d_rms = rt.alloc(b_count * max_rms * 8)
            d_cnt = rt.alloc(b_count * 4)
            try:
                rt.htod(d_pr, psi_batch)
                rt.memset_zero(d_pc, psi_batch.nbytes)
                rt.memset_zero(d_bf, psi_batch.nbytes)
                rt.htod(d_chg, chg_batch)
                rt.htod(d_cu, curr_vec)
                rt.memset_zero(d_rms, b_count * max_rms * 8)
                rt.memset_zero(d_cnt, b_count * 4)

                done = 0
                while done < n_steps:
                    now = min(c_steps, n_steps - done)
                    args = [
                        d_pc, d_pr, d_bf, d_chg, d_cu,
                        shared_ptrs["qf"], shared_ptrs["rf"], shared_ptrs["z_gpu"], shared_ptrs["tw_n"],
                        shared_ptrs["tm"], shared_ptrs["ti"],
                        shared_ptrs["fp_l"], shared_ptrs["fp_u"],
                        shared_ptrs["fp_m"], shared_ptrs["fp_invd"],
                        shared_ptrs["qbh"], shared_ptrs["qwh"],
                        shared_ptrs["qbf"], shared_ptrs["qwf"],
                        d_rms, d_cnt,
                        ctypes.c_int(b_count), ctypes.c_int(n),
                        ctypes.c_float(dq), ctypes.c_float(inv_dq),
                        ctypes.c_float(dt),
                        ctypes.c_double(Q0_d),
                        ctypes.c_int(done), ctypes.c_int(now), ctypes.c_int(n_steps),
                        ctypes.c_int(stats_every), ctypes.c_int(start_snap), ctypes.c_int(max_rms),
                    ]
                    rt.launch(fn, (n_groups, 1, 1), (bsize, 1, 1), smem_bytes, args, cooperative=False)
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
        for p in shared_ptrs.values():
            rt.free(p)

    return means, stds


__all__ = [
    "gpu_info",
    "fft_size_for_grid",
    "wake_to_z_rfft",
    "impedance_bbr_rfft",
    "impedance_csr_freespace_rfft",
    "impedance_csr_shielded_rfft",
    "rms_series",
    "calc",
    "run_vfp_trbdf2_fft_fp32",
    "run_scan_trbdf2_fft_fp32",
]
