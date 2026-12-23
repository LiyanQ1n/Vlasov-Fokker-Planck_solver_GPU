# VFP GPU Solver Quick Manual (Pure FFT Wake + Vectorized FP32)

Standalone single-file module: `vfp_bspline_trbdf2_fft_fp32.py`

---

## 1. Governing Equation & Method

Solves the dimensionless longitudinal Vlasov–Fokker–Planck (VFP) equation ($q = z/\sigma_{z0}$, $p = -\delta/\sigma_{\delta 0}$, $\theta = \omega_s t$):

$$\frac{\partial \psi}{\partial \theta} + p\frac{\partial \psi}{\partial q} - \big(f_{\mathrm{RF}}(q) - I\,F(q,\theta)\big)\frac{\partial \psi}{\partial p} = \texttt{del\_coeff}\,\frac{\partial}{\partial p}\!\left(p\psi + \frac{\partial \psi}{\partial p}\right)$$

- **RF & damping convention**: $f_{\mathrm{RF}}(q) = V'_{\mathrm{RF}}(q)$ defaults to linear RF $f_{\mathrm{RF}}(q) = q$ (override via `rf_force` for sinusoidal or harmonic-cavity RF); $\texttt{del\_coeff} = 2\beta = \dfrac{2}{\omega_s \tau_d}$.
- **Time integration**: Standard 2nd-order symmetric 5-operator 1D Strang splitting $D_q(\Delta\theta/2)\circ[\mathrm{FP}_p(\Delta\theta/2)\circ K_p(\Delta\theta)\circ \mathrm{FP}_p(\Delta\theta/2)]\circ D_q(\Delta\theta/2)$ (half-drift $\Delta\theta/2$, merged full-drift $\Delta\theta$, RF+wake kick $\Delta\theta$) with global $C^2$ 1D Cubic B-Spline advection and Chang–Cooper exponential-fitted TR-BDF2 (L-stable) Fokker–Planck steps.
- **Pure on-chip FFT wakefield**: Zero `cuFFT` dependency; uses shared-memory 2× zero-padded half-size Real FFT ($N_{\mathrm{fft}} = 2^{\lceil\log_2(2n-1)\rceil}$):
  $$F(q) = \mathrm{IRFFT}\!\left(\mathrm{RFFT}(\lambda, N_{\mathrm{fft}})\cdot Z_{\mathrm{rfft}},\, N_{\mathrm{fft}}\right)[:n], \qquad \nu_k = \frac{2\pi k}{N_{\mathrm{fft}}\,\Delta q} = \frac{\omega_k\sigma_{z0}}{c}$$
- **Dual-engine FP32 CUDA architecture** (FP64 CPU precomputation + exact FP64 scalar charge correction):
  - **Engine A (`run_vfp_trbdf2_fft_fp32`)**: Persistent multi-SM cooperative kernel for single-current runs (`n <= 1024`), supporting custom initial $\psi_0$ and full $\lambda(q,t)/\lambda_p(p,t)$ time series.
  - **Engine B (`run_scan_trbdf2_fft_fp32`)**: Parallel multi-current sweep with adaptive `float`/`float2`/`float4` AoSoA SIMD vectorization and L2-resident automatic wave batching.

---

## 2. Requirements

- **Python**: `numpy` only (no `scipy`, `cupy`, or `numba` required).
- **GPU**: NVIDIA GPU with CUDA driver + NVRTC library (auto-detected from PyTorch CUDA, `nvidia-cuda-nvrtc-cu12`, or CUDA Toolkit; set `VFP_NVRTC_DIR` if installed in a custom directory).
- First run compiles and caches CUBINs under `./__cuda_cache__/`.

---

## 3. Public API Summary

| Function | Description |
| :--- | :--- |
| `gpu_info()` | Returns active GPU name, SM count, L2 cache size, and NVRTC version |
| `fft_size_for_grid(n, pad_factor=2)` | Smallest power-of-2 $N_{\mathrm{fft}} \ge 2n - 1$ for alias-free linear convolution |
| `wake_to_z_rfft(wake, dq, n=None, n_fft=None)` | Converts centered discrete wake array `wake` to exact zero-padded `z_rfft` |
| `impedance_bbr_rfft(n, dq, omega_r=1.0, Q=1.0, W=1.0)` | Analytic BBR impedance (`omega_r` is dimensionless $\Omega = \omega_r^{\mathrm{phys}}\sigma_{z0}/c$) |
| `impedance_csr_freespace_rfft(n, dq, dealiased=True)` | Dimensionless free-space CSR impedance (de-aliased; pass `curr` $= \xi = I_n\rho^{1/3}/\sigma_{z0}^{4/3}$) |
| `impedance_csr_shielded_rfft(n, dq, pi_shield, method='auto')` | Parallel-plate shielded CSR impedance ($\Pi = \sigma_{z0}\rho^{1/2}/h^{3/2}$, MKG Airy series with pure-NumPy fallback; `pi_shield=0` reduces to free-space) |
| `run_vfp_trbdf2_fft_fp32(psi, q, z_rfft, curr, del_coeff, ndt, n_steps, stats_every, lam_stack, lam_p_stack, rf_force=None)` | **Engine A** single-current solver; updates `psi` in-place and fills projection stacks; optional `rf_force` for nonlinear RF |
| `run_scan_trbdf2_fft_fp32(q, z_rfft, curr_list, del_coeff, ndt, n_steps, stats_every, start_snap, vec_width='auto', psi0=None, rf_force=None)` | **Engine B** parallel current sweep; returns steady-state `(means, stds)` of $\sigma_p$; optional `rf_force` for nonlinear RF |
| `rms_series(proj_stack, q, dq)` / `calc(lam_p_stack, q, dq, start_snap)` | Centroid/RMS time series and steady-state mean/std statistics |

---

## 4. Minimal Usage Examples

### Example 1: Single-Current BBR (Engine A)

```python
import numpy as np
from vfp_bspline_trbdf2_fft_fp32 import (
    gpu_info, wake_to_z_rfft, run_vfp_trbdf2_fft_fp32, calc
)

print(gpu_info())

nn, qmax, ndt, n_periods = 100, 8.0, 256, 300
n = 2 * nn + 1
dq = qmax / nn
q = np.linspace(-qmax, qmax, n)

# 1) Build BBR wake and transform to frequency-domain impedance z_rfft
om = 1.0
wake = np.exp(om * q / 2.0) * (
    np.cos(np.sqrt(3.0) / 2.0 * om * q) + np.sin(np.sqrt(3.0) / 2.0 * om * q) / np.sqrt(3.0)
)
wake[q > 0] = 0.0
z_rfft = wake_to_z_rfft(wake, dq, n=n)

# 2) Initialize Gaussian distribution and run Engine A
g = np.exp(-0.5 * q**2) / np.sqrt(2.0 * np.pi)
psi = np.outer(g, g)
n_steps, stats_every = n_periods * ndt, 12
n_snap = (n_steps + stats_every - 1) // stats_every
lam_stack = np.empty((n_snap, n), dtype=np.float64)
lam_p_stack = np.empty((n_snap, n), dtype=np.float64)

run_vfp_trbdf2_fft_fp32(
    psi, q, z_rfft, curr=15.0, del_coeff=0.03085,
    ndt=ndt, n_steps=n_steps, stats_every=stats_every,
    lam_stack=lam_stack, lam_p_stack=lam_p_stack,
)
mean_p, std_p = calc(lam_p_stack, q, dq, start_snap=int(n_snap * 0.65))
print(f"Q={psi.sum()*dq*dq:.7f}, sigma_p={mean_p:.6f} +/- {std_p:.6f}")
```

### Example 2: Parallel Multi-Current Sweep (Engine B)

```python
from vfp_bspline_trbdf2_fft_fp32 import run_scan_trbdf2_fft_fp32

curr_list = np.linspace(0.5, 30.0, 60)
means, stds = run_scan_trbdf2_fft_fp32(
    q, z_rfft, curr_list, del_coeff=0.03085,
    ndt=256, n_steps=300 * 256, stats_every=12,
    start_snap=4167, vec_width="auto",
)
```

### Example 3: Free-Space / Parallel-Plate Shielded CSR Scan

```python
from vfp_bspline_trbdf2_fft_fp32 import (
    impedance_csr_freespace_rfft, impedance_csr_shielded_rfft, run_scan_trbdf2_fft_fp32
)

nn, qmax = 150, 8.0   # 301x301 grid (N_fft=1024)
n = 2 * nn + 1
dq = qmax / nn
q = np.linspace(-qmax, qmax, n)

# Free-space CSR (Pi=0) or parallel-plate shielded CSR (e.g., Pi=2.0)
z_csr = impedance_csr_freespace_rfft(n, dq, dealiased=True)
# z_csr = impedance_csr_shielded_rfft(n, dq, pi_shield=2.0)

xi_list = np.round(np.arange(0.30, 0.505, 0.01), 2)   # curr == dimensionless xi = S_csr
means, stds = run_scan_trbdf2_fft_fp32(
    q, z_csr, xi_list, del_coeff=2.5e-3,              # 2*beta (beta=1.25e-3)
    ndt=256, n_steps=400 * 256, stats_every=16,
    start_snap=6000, vec_width="auto",
)
```

---

## 5. Practical Guidelines

- **Time step `ndt`**: `ndt=256` gives converged 2nd-order accuracy; use `ndt=128` for fast 2× coarse scans.
- **Periods to steady state**: One damping time is $N_d = \frac{1}{\pi\,\texttt{del\_coeff}}$ synchrotron periods; simulate at least $3\text{–}5\,N_d$, and `300–400` periods near threshold.
- **Engine A vs Engine B**: Use **Engine B** for large uniform-init sweeps ($\ge 48$ currents, exploiting `float2`/`float4` SIMD); use **Engine A** for single currents, fine scans ($\le 24$ points), per-current Haïssinski initializations, or when full $\lambda(q,t)$ histories are needed.
- **Nonlinear RF**: Pass a length-$n$ array `rf_force = dV_RF/dq` (e.g., sinusoidal RF or main + harmonic cavity) to Engine A or Engine B; defaults to linear `q` when `None`, with zero speed overhead.
- **Custom impedance tables**: Sample your complex impedance at physical angular frequencies $\omega_k = \frac{c}{\sigma_{z0}}\,\nu_k = \frac{2\pi c\,k}{N_{\mathrm{fft}}\,\Delta q\,\sigma_{z0}}$ ($k=0\dots N_{\mathrm{fft}}/2$), normalize to dimensionless units, enforce real DC/Nyquist bins, and pass directly as `z_rfft`.
