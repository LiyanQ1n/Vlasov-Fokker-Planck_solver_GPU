# Concise User Manual — Longitudinal VFP GPU Solver (Engine A, `v2`)

**Files**
- Core library: `vfp_bspline_trbdf2_fft_fp32.py` (SHA-256: `1FBFF012638AEAC4EC3F39F8E0D9C62EAA7BFE449F73672AA2C82131A2C85388`)
- Driver notebook: `VFP_Shielded_CSR_FFT_GPU.ipynb` (plot labels use $f(q, p)$ and $\sigma_q$)
- Auto-generated cache: `__cuda_cache__/` (stores compiled `trbdf2_fft_fp32_v2` CUBINs)

---

## 1. Governing Equation & Numerical Method

Solves the normalized 1D+1D longitudinal Vlasov–Fokker–Planck equation in phase space $(q, p)$:

$$\frac{\partial f}{\partial \tau} + p\frac{\partial f}{\partial q} - \big(f_{\mathrm{RF}}(q) - I\,F(q,\tau)\big)\frac{\partial f}{\partial p} = \texttt{del\_coeff}\,\frac{\partial}{\partial p}\!\left(pf + \frac{\partial f}{\partial p}\right)$$

- **Time & damping**: $\tau = \omega_s t$, $\Delta\tau = 2\pi / \texttt{ndt}$, $\texttt{del\_coeff} = 2\beta = 2/(\omega_s\tau_d)$.
- **RF force**: defaults to linear $f_{\mathrm{RF}}(q) = q$; pass `rf_force` (shape `(n,)`) for nonlinear RF.
- **Wakefield (zero-padded linear convolution)**:
  $$F(q) = \mathrm{IRFFT}\!\big(Z_{\mathrm{rfft}}(\nu)\cdot \mathrm{RFFT}(\lambda(q),\,N_{\mathrm{fft}})\big)[:n], \qquad \nu_k = \frac{2\pi k}{N_{\mathrm{fft}}\Delta q} = \frac{\omega_k\sigma_{z0}}{c}$$
  with power-of-2 $N_{\mathrm{fft}} \ge 2n - 1$.
- **Engine A kernel**: persistent cooperative multi-SM FP32 CUDA kernel using 2nd-order symmetric 5-operator Strang splitting (half-drift $\Delta\tau/2$, merged full-drift $\Delta\tau$, kick $\Delta\tau$), global $C^2$ cubic B-spline interpolation, Chang–Cooper exponential fitting + TR-BDF2 implicit integration (PCR solves in shared memory), and in-kernel shared-memory half-size real FFT (no `cuFFT` dependency).
- **Bit-exact reproducibility (`v2`)**: all `atomicAdd` operations are replaced by per-block FP64 register accumulation + fixed-order `chg_part` reduction, and `--use_fast_math` is disabled. Same GPU yields `max|runA - runB| = 0.0` (including across `stats_every = 0` vs `> 0`).
- **Kick-point diagnostics**: `lam_stack` and `lam_p_stack` are sampled read-only after full $q$-drift and before the $p$-Pass at $\tau_k = (k\cdot\texttt{stats\_every} + 0.5)\Delta\tau$.
- **Charge renormalization**: controlled by `renormalize_charge=True/False`. Applies FP64 scalar factor `q_corr = Q0 / Q_cur` per step only when `|Q0 / Q_cur - 1| < 1e-3` (auto-disables if boundary clipping exceeds `0.1%`).

---

## 2. Requirements

- NVIDIA GPU supporting cooperative launch (`sm_*`), CUDA driver (`nvcuda.dll` / `libcuda.so.1`).
- NVRTC shared library (automatically discovered from PyTorch CUDA, `nvidia-cuda-nvrtc-cu12`, CUDA Toolkit, or `VFP_NVRTC_DIR`).
- Python with `numpy` (pure `ctypes` runtime; no `CuPy` or `cuFFT` required). `matplotlib` is only needed for notebook plotting.

---

## 3. Public API (`__all__`)

| Function | Signature & Summary |
| :--- | :--- |
| `gpu_info` | `gpu_info()` — Return dict with GPU name, SM count, CC, L2 size, and NVRTC version. |
| `fft_size_for_grid` | `fft_size_for_grid(n, pad_factor=2)` — Smallest power-of-2 $N_{\mathrm{fft}} \ge \max(8,\,\texttt{pad\_factor}\cdot n - 1)$. |
| `wake_to_z_rfft` | `wake_to_z_rfft(wake, dq, n=None, n_fft=None)` — Convert centered discrete wake array into zero-padded `z_rfft`. |
| `impedance_bbr_rfft` | `impedance_bbr_rfft(n, dq, omega_r=1.0, Q=1.0, W=1.0, n_fft=None)` — Analytic continuous FT of broadband resonator wake. |
| `impedance_csr_freespace_rfft` | `impedance_csr_freespace_rfft(n, dq, n_fft=None, dealiased=True)` — Free-space steady-state CSR impedance (Bane/Cai 2011). |
| `impedance_csr_shielded_rfft` | `impedance_csr_shielded_rfft(n, dq, pi_shield, n_fft=None, method="auto")` — Parallel-plate shielded CSR impedance (Murphy/Bane–Cai–Stupakov). |
| `load_impedance_table_rfft` | `load_impedance_table_rfft(source, n, dq, sigma_z0=None, n_fft=None, freq_unit="GHz", z_scale=1.0, conjugate=False, mode="exact", f_max_cutoff=None, delimiter=None)` — Load 3-column `[freq, ReZ, ImZ]` table; `mode="exact"` performs zero-GPU-cost dealiased projection (alternatives: `"avg"`, `"interp"`). |
| `solve_haissinski` | `solve_haissinski(q, dq, z_rfft, curr, rf_force=None, lam_init=None, max_iter=300, tol=1e-13, m_hist=10, beta=0.6, rcond=1e-12, continuation=True, return_info=False)` — Static Haïssinski solver using Type-II Anderson Acceleration (column-normalized SVD) with automatic current continuation. Returns `(lam, F)` or `(lam, F, info)`. |
| `run_vfp_trbdf2_fft_fp32` | `run_vfp_trbdf2_fft_fp32(psi, q, z_rfft, curr, del_coeff, ndt, n_steps, stats_every, lam_stack, lam_p_stack, chunk_steps=None, rf_force=None, renormalize_charge=True)` — Run Engine A GPU solver; updates `psi` in place (`n <= 1024`). Pass `stats_every=0` and `None, None` to skip snapshots. |
| `rms_series` | `rms_series(proj_stack, q, dq)` — Vectorized `(centroid, rms)` time series from `lam_stack` or `lam_p_stack`. |
| `calc` | `calc(lam_p_stack, q, dq, start_snap=4000)` — Mean and std of `sigma_p` over snapshots `>= start_snap`. |

---

## 4. Minimal Quick Start

```python
import math
import numpy as np
from vfp_bspline_trbdf2_fft_fp32 import (
    gpu_info,
    fft_size_for_grid,
    impedance_csr_shielded_rfft,
    load_impedance_table_rfft,
    solve_haissinski,
    run_vfp_trbdf2_fft_fp32,
    rms_series,
)

print(gpu_info())

# 1. Grid & time stepping
nn, qmax = 200, 8.0                 # 401 x 401 grid, dq = 0.04
n = 2 * nn + 1
dq = qmax / nn
q = np.linspace(-qmax, qmax, n)
n_fft = fft_size_for_grid(n)        # 1024

del_coeff = 5e-3                    # 2 * beta = 2 / (omega_s * tau_d)
ndt = 400                           # steps per synchrotron period
np_cycles = 389
n_steps = np_cycles * ndt
stats_every = 100                   # 4 snapshots/period
n_snap = (n_steps + stats_every - 1) // stats_every
periods = (np.arange(n_snap) * stats_every + 0.5) / float(ndt)

# 2. Impedance (shielded CSR example)
curr = 2.0                          # S_csr
z_rfft = impedance_csr_shielded_rfft(n, dq, pi_shield=2.0, n_fft=n_fft)

# External table alternative (pre-scale by C_Z_per_mA so `curr` is Ib in mA):
# C_Z_per_mA = 1e-3 / (alpha_c * (E0_eV) * sigma_delta0**2)
# z_rfft = load_impedance_table_rfft(
#     "ZL_imp.txt", n=n, dq=dq, sigma_z0=sigma_z0, n_fft=n_fft,
#     freq_unit="GHz", z_scale=C_Z_per_mA, conjugate=False, mode="exact",
# )

# 3. Haissinski equilibrium initialization (+ optional 1e-3 smooth seed)
lam_h, _ = solve_haissinski(q, dq, z_rfft, curr, rf_force=None)
gauss_p = np.exp(-0.5 * q**2) / math.sqrt(2.0 * math.pi)
gauss_p /= np.sum(gauss_p) * dq
psi = np.outer(lam_h, gauss_p)
psi /= np.sum(psi) * dq * dq

# 4. Run Engine A (bit-exact deterministic on the same GPU)
lam_stack = np.empty((n_snap, n), dtype=np.float64)
lam_p_stack = np.empty((n_snap, n), dtype=np.float64)
run_vfp_trbdf2_fft_fp32(
    psi, q, z_rfft, curr, del_coeff, ndt, n_steps, stats_every,
    lam_stack, lam_p_stack, rf_force=None, renormalize_charge=True,
)

# 5. Diagnostics & charge conservation
_, sq = rms_series(lam_stack, q, dq)
_, sp = rms_series(lam_p_stack, q, dq)
Q_fin = float(np.sum(psi.astype(np.float64)) * dq * dq)
max_qlam_err = float(np.max(np.abs(np.sum(lam_stack, axis=1) * dq - 1.0)))
max_qlamp_err = float(np.max(np.abs(np.sum(lam_p_stack, axis=1) * dq - 1.0)))
print(f"Q_fin={Q_fin:.7f}, max|Q_lam-1|={max_qlam_err:.2e}, max|Q_lamp-1|={max_qlamp_err:.2e}")
```

---

## 5. Practical Guidelines

- **Always check both `max|Q_lam - 1|` and `max|Q_lamp - 1|`** (plus boundary density `lam(±qmax)`). With `renormalize_charge=True` and no clipping, errors are typically `~7–8e-8` in `v2`.
- **Domain sizing**: for moderate/near-threshold runs (e.g., HEPS `14-ID` or shielded CSR with $\Pi=2, S \le 2$), `qmax = 8.0, nn = 200` is clip-free. For extreme bursts (e.g., $\Pi=2, S = 3$), enlarge to `qmax = 10.0, nn = 250` (keeps `dq = 0.04` and `N_fft = 1024`) or `qmax = 12.0, nn = 300`.
- **External impedance sign/units**: `C_Z = 1 / (alpha_c * (E0/e) * sigma_delta0^2)`. Use `conjugate=True` if your table follows the opposite $e^{-i\omega t}$ vs $e^{+i\omega t}$ sign convention. Keep `mode="exact"` (default) to eliminate bin-sampling error at zero GPU cost.
- **Limits & performance**: cooperative kernel supports `n <= 1024` (typical `401×401`, `N_fft = 1024` runs at `~77–86 µs/step` on RTX 4060 Laptop, i.e., `~12 s` for `389p @ ndt=400`).
- **Determinism scope**: `v2` is bit-exact across repeated runs on the **same GPU**. Different GPUs with different SM counts may change `gblocks` and thus `chg_part` grouping order.
- **After updating the `.py` file**: restart the Jupyter kernel (or call `importlib.reload`) so the updated module and `v2` CUBIN are loaded.
