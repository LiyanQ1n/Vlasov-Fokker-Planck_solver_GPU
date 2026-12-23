# VFP GPU 求解器操作手册（纯频域 FFT 尾场 + 向量化 FP32 版）

单文件独立模块：`vfp_bspline_trbdf2_fft_fp32.py`

---

## 1. 算法与方程简介

求解无量纲纵向 Vlasov–Fokker–Planck (VFP) 方程（$q = z/\sigma_{z0}$，$p = -\delta/\sigma_{\delta 0}$，$\theta = \omega_s t$）：

$$\frac{\partial \psi}{\partial \theta} + p\frac{\partial \psi}{\partial q} - \big(f_{\mathrm{RF}}(q) - I\,F(q,\theta)\big)\frac{\partial \psi}{\partial p} = \texttt{del\_coeff}\,\frac{\partial}{\partial p}\!\left(p\psi + \frac{\partial \psi}{\partial p}\right)$$

- **RF 势与阻尼参数约定**：$f_{\mathrm{RF}}(q) = V'_{\mathrm{RF}}(q)$ 默认为线性 RF $f_{\mathrm{RF}}(q) = q$，可通过 `rf_force` 传入任意非线性 RF 回复力（如正弦 RF 或主腔+谐波腔）；阻尼参数 $\texttt{del\_coeff} = 2\beta = \dfrac{2}{\omega_s \tau_d}$。
- **时间推进**：标准 2 阶全对称 5 算子 1D Strang 分裂 $D_q(\Delta\theta/2)\circ[\mathrm{FP}_p(\Delta\theta/2)\circ K_p(\Delta\theta)\circ \mathrm{FP}_p(\Delta\theta/2)]\circ D_q(\Delta\theta/2)$（半步漂移 $\Delta\theta/2$、合并全步漂移 $\Delta\theta$、RF+尾场踢动 $\Delta\theta$）；漂移与踢动采用全局 $C^2$ 1D 三次 B-Spline，阻尼扩散采用 Chang–Cooper 指数拟合 + TR-BDF2（L-稳定）。
- **纯频域片上 FFT 尾场**：零 `cuFFT` 依赖，在 GPU 共享内存中计算 2× 补零半长实数 FFT（$N_{\mathrm{fft}} = 2^{\lceil\log_2(2n-1)\rceil}$）：
  $$F(q) = \mathrm{IRFFT}\!\left(\mathrm{RFFT}(\lambda, N_{\mathrm{fft}})\cdot Z_{\mathrm{rfft}},\, N_{\mathrm{fft}}\right)[:n], \qquad \nu_k = \frac{2\pi k}{N_{\mathrm{fft}}\,\Delta q} = \frac{\omega_k\sigma_{z0}}{c}$$
- **双引擎 GPU 架构（纯 FP32 热循环 + FP64 预计算与电荷守恒修正）**：
  - **Engine A（`run_vfp_trbdf2_fft_fp32`）**：单流强多 SM 协同持久核，支持任意独立初值与完整相空间/投影时间序列输出（`n <= 1024`）。
  - **Engine B（`run_scan_trbdf2_fft_fp32`）**：多流强并行扫流核，自适应 `float`/`float2`/`float4` AoSoA SIMD 向量化与 L2 驻留自动分批。

---

## 2. 运行环境

- **Python 依赖**：仅需 `numpy`（零 `scipy`/`cupy`/`numba` 依赖）。
- **GPU 依赖**：NVIDIA GPU（CUDA 驱动）+ NVRTC 动态库（自动搜索 PyTorch CUDA、`nvidia-cuda-nvrtc-cu12` 或 CUDA Toolkit；如未自动找到，设置环境变量 `VFP_NVRTC_DIR` 指向 `nvrtc64_*.dll` / `libnvrtc.so` 所在目录）。
- 首次运行会自动编译并缓存 CUBIN 到同目录 `__cuda_cache__/`，后续调用秒级启动。

---

## 3. 核心函数速查

| 函数 | 用途 |
| :--- | :--- |
| `gpu_info()` | 返回当前 GPU 型号、SM 数、L2 大小与 NVRTC 版本 |
| `fft_size_for_grid(n, pad_factor=2)` | 返回 2× 补零最小 2 的幂 $N_{\mathrm{fft}} \ge 2n-1$ |
| `wake_to_z_rfft(wake, dq, n=None, n_fft=None)` | 将中心对齐的离散尾场数组 `wake` 转为精确补零频域阻抗 `z_rfft` |
| `impedance_bbr_rfft(n, dq, omega_r=1.0, Q=1.0, W=1.0)` | 宽带谐振腔解析阻抗（`omega_r` 为无量纲 $\Omega = \omega_r^{\mathrm{phys}}\sigma_{z0}/c$） |
| `impedance_csr_freespace_rfft(n, dq, dealiased=True)` | 无量纲自由空间稳态 CSR 阻抗（去周期混叠；此时 `curr` 即 $\xi = I_n\rho^{1/3}/\sigma_{z0}^{4/3}$） |
| `impedance_csr_shielded_rfft(n, dq, pi_shield, method='auto')` | 平行板屏蔽 CSR 阻抗（$\Pi = \sigma_{z0}\rho^{1/2}/h^{3/2}$，默认纯频域 MKG Airy 级数；`pi_shield=0` 退化为自由空间） |
| `run_vfp_trbdf2_fft_fp32(psi, q, z_rfft, curr, del_coeff, ndt, n_steps, stats_every, lam_stack, lam_p_stack, rf_force=None)` | **Engine A** 单流强模拟，原地更新 `psi` 并写出 $\lambda(q,t)$ 与 $\lambda_p(p,t)$；可选 `rf_force` 指定非线性 RF |
| `run_scan_trbdf2_fft_fp32(q, z_rfft, curr_list, del_coeff, ndt, n_steps, stats_every, start_snap, vec_width='auto', psi0=None, rf_force=None)` | **Engine B** 多流强并行扫描，返回各流强稳态 $\sigma_p$ 的 `(means, stds)`；可选 `rf_force` 指定非线性 RF |
| `rms_series(proj_stack, q, dq)` / `calc(lam_p_stack, q, dq, start_snap)` | 计算质心/RMS 时间序列及稳态窗口均值与标准差 |

---

## 4. 快速上手示例

### 示例 1：单流强 BBR（Engine A）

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

# 1) 构造 BBR 尾场并转为频域阻抗 z_rfft
om = 1.0
wake = np.exp(om * q / 2.0) * (
    np.cos(np.sqrt(3.0) / 2.0 * om * q) + np.sin(np.sqrt(3.0) / 2.0 * om * q) / np.sqrt(3.0)
)
wake[q > 0] = 0.0
z_rfft = wake_to_z_rfft(wake, dq, n=n)

# 2) 初始高斯分布并运行 Engine A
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

### 示例 2：多流强并行扫流（Engine B）

```python
from vfp_bspline_trbdf2_fft_fp32 import run_scan_trbdf2_fft_fp32

curr_list = np.linspace(0.5, 30.0, 60)
means, stds = run_scan_trbdf2_fft_fp32(
    q, z_rfft, curr_list, del_coeff=0.03085,
    ndt=256, n_steps=300 * 256, stats_every=12,
    start_snap=4167, vec_width="auto",
)
```

### 示例 3：自由空间 / 平行板屏蔽 CSR 阻抗扫描

```python
from vfp_bspline_trbdf2_fft_fp32 import (
    impedance_csr_freespace_rfft, impedance_csr_shielded_rfft, run_scan_trbdf2_fft_fp32
)

nn, qmax = 150, 8.0   # 301x301 网格 (N_fft=1024)
n = 2 * nn + 1
dq = qmax / nn
q = np.linspace(-qmax, qmax, n)

# 自由空间 CSR (Pi=0) 或平行板屏蔽 CSR (例如 Pi=2.0)
z_csr = impedance_csr_freespace_rfft(n, dq, dealiased=True)
# z_csr = impedance_csr_shielded_rfft(n, dq, pi_shield=2.0)

xi_list = np.round(np.arange(0.30, 0.505, 0.01), 2)   # curr 即无量纲强度 xi = S_csr
means, stds = run_scan_trbdf2_fft_fp32(
    q, z_csr, xi_list, del_coeff=2.5e-3,              # 2*beta (beta=1.25e-3)
    ndt=256, n_steps=400 * 256, stats_every=16,
    start_snap=6000, vec_width="auto",
)
```

---

## 5. 参数选取建议

- **时间步数 `ndt`**：2 阶对称分裂在 `ndt=256` 已高精度收敛；快速初筛可用 `ndt=128`（提速 2×）。
- **稳定周期数**：单个阻尼时间对应 $N_d = \frac{1}{\pi\,\texttt{del\_coeff}}$ 个同步周期；一般需跑 $3\text{–}5\,N_d$ 以上，阈值附近建议 `300–400` 周期。
- **引擎选择**：大批量统一初值扫流（$\ge 48$ 流强）优先用 **Engine B**（自动启用 `float2`/`float4`）；单流强、少量精细点（$\le 24$ 点）或需要逐点 Haïssinski 初值 / 导出完整 $\lambda(q,t)$ 时优先用 **Engine A**。
- **非线性 RF 用法**：将自定义回复力数组 `f_rf = dV_RF/dq`（长度 $n$，例如谐波腔或正弦 RF 势导数）传入 `rf_force=f_rf` 即可，不传时默认线性 RF $f_{\mathrm{RF}}(q)=q$，计算耗时零增加。
- **外部阻抗导入**：按 $\omega_k = \frac{c}{\sigma_{z0}}\,\nu_k = \frac{2\pi c\,k}{N_{\mathrm{fft}}\,\Delta q\,\sigma_{z0}}$（$k=0\dots N_{\mathrm{fft}}/2$）采样复阻抗并转为无量纲数组，直接传入 `z_rfft` 即可（注意保持直流与 Nyquist 频点虚部为 0）。
