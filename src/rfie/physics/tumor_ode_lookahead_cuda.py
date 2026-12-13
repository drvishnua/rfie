"""Fast FP32 NVRTC CUDA kernel for MPC lookahead E[TCP] across 2,000 particles."""

from __future__ import annotations

import ctypes
import math
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from rfie.physics.repair_cuda import validate_schedule_tensors
from rfie.physics.tumor_ode_cuda import SiteKineticsParams
from rfie.physics.tumor_ode_fused_cuda import _find_nvrtc_and_cuda
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda

_LOOKAHEAD_F32_SRC = r"""
extern "C" __global__ void hybrid_impulse_ode_lookahead_f32(
    const float* __restrict__ d_gy,
    const float* __restrict__ t_h,
    const float* __restrict__ dr_h,
    const unsigned char* __restrict__ mask,
    const long long* __restrict__ sched_idx,
    const float* __restrict__ p_all,
    float* __restrict__ out_tcp,
    const int B,
    const int n_fx,
    const float dt_sub
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int s_row = (int)sched_idx[b] * n_fx;

    const float ik = p_all[0 * B + b], in0 = p_all[1 * B + b], lte = p_all[2 * B + b];
    const float pr = p_all[3 * B + b], ltr = p_all[4 * B + b], gs = p_all[5 * B + b];
    const float rr = p_all[6 * B + b], omrr = p_all[7 * B + b];
    const float n0 = p_all[8 * B + b], fs0 = p_all[9 * B + b], fr0 = p_all[10 * B + b];
    const float fh0 = p_all[11 * B + b], alpha_s = p_all[12 * B + b], beta_s = p_all[13 * B + b];
    const float a_r = p_all[14 * B + b], b_r = p_all[15 * B + b];
    const float a_h = p_all[16 * B + b], b_h = p_all[17 * B + b];
    const float t_k = p_all[18 * B + b], mu_t = p_all[19 * B + b];

    float ns = fs0 * n0, nr = fr0 * n0, nh = fh0 * n0, mt = 0.0f;
    float prev_end = (n_fx > 0) ? t_h[s_row] : 0.0f;

    for (int i = 0; i < n_fx; ++i) {
        const int idx = s_row + i;
        if (!mask[idx]) continue;
        const float ti = t_h[idx];
        const float seg_end = (ti > prev_end) ? ti : prev_end;
        const float dur1 = fmaxf(fminf(seg_end, t_k) - prev_end, 0.0f);
        const float dur2 = fmaxf(seg_end - fmaxf(prev_end, t_k), 0.0f);
        const float gap = fmaxf(seg_end - prev_end, 0.0f);

        for (int seg = 0; seg < 2; ++seg) {
            const float dur = (seg == 0) ? dur1 : dur2;
            if (dur <= 0.0f) continue;
            const int repop = seg;
            const int steps = (int)ceilf(dur / dt_sub);
            const float h = dur / (float)steps;
            const float h2 = 0.5f * h, h6 = h / 6.0f;
            for (int st = 0; st < steps; ++st) {
                float k1s, k1r, k1h, k2s, k2r, k2h, k3s, k3r, k3h, k4s, k4r, k4h;
                float s_v, r_v, h_v, nt, ls, lr, kr_h;
                #define RHS_EVAL(KS, KR, KH, SV, RV, HV) \
                    s_v = (SV); r_v = (RV); h_v = (HV); \
                    nt = s_v + r_v + h_v; \
                    if (repop) { ls = lte * fmaxf(1.0f - nt * ik, 0.0f); lr = pr * ls; } \
                    else { ls = 0.0f; lr = 0.0f; } \
                    kr_h = ltr * (1.0f + gs * fmaxf(1.0f - nt * in0, 0.0f)) * h_v; \
                    KS = ls * s_v + omrr * kr_h; KR = lr * r_v + rr * kr_h; KH = -kr_h;
                RHS_EVAL(k1s, k1r, k1h, ns, nr, nh)
                RHS_EVAL(k2s, k2r, k2h, ns + h2 * k1s, nr + h2 * k1r, nh + h2 * k1h)
                RHS_EVAL(k3s, k3r, k3h, ns + h2 * k2s, nr + h2 * k2r, nh + h2 * k2h)
                RHS_EVAL(k4s, k4r, k4h, ns + h * k3s, nr + h * k3r, nh + h * k3h)
                #undef RHS_EVAL
                ns = fmaxf(ns + h6 * (k1s + 2.0f * k2s + 2.0f * k3s + k4s), 0.0f);
                nr = fmaxf(nr + h6 * (k1r + 2.0f * k2r + 2.0f * k3r + k4r), 0.0f);
                nh = fmaxf(nh + h6 * (k1h + 2.0f * k2h + 2.0f * k3h + k4h), 0.0f);
            }
        }
        mt *= expf(-mu_t * gap);
        const float di = d_gy[idx];
        float slot_end = ti;
        if (di > 0.0f) {
            const float tau_i = di / dr_h[idx];
            slot_end = ti + tau_i;
            const float x = mu_t * tau_i;
            const float phi_x = (fabsf(x) < 1e-4f)
                ? (1.0f - 0.5f*x + (x*x)/6.0f - (x*x*x)/24.0f)
                : (-expm1f(-x) / x);
            const float g_x = (fabsf(x) < 1e-4f)
                ? (1.0f - x/3.0f + (x*x)/12.0f - (x*x*x)/60.0f)
                : (2.0f * (x + expm1f(-x)) / (x * x));
            const float dq = g_x * (di * di) + 2.0f * di * phi_x * mt;
            ns *= expf(-(alpha_s * di + beta_s * dq));
            nr *= expf(-(a_r * di + b_r * dq));
            nh *= expf(-(a_h * di + b_h * dq));
            mt = mt * expf(-x) + di * phi_x;
        }
        if (slot_end > prev_end) prev_end = slot_end;
    }
    out_tcp[b] = expf(-(ns + nr + nh));
}
"""


@lru_cache(maxsize=4)
def _compile_lookahead_f32(major: int, minor: int) -> tuple[ctypes.CDLL, ctypes.c_void_p] | None:
    libs = _find_nvrtc_and_cuda()
    if libs is None:
        return None
    nvrtc, nvcuda = libs
    prog = ctypes.c_void_p()
    src_b = _LOOKAHEAD_F32_SRC.encode("utf-8")
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"ode_la_f32.cu", 0, None, None) != 0:
        return None
    arch = f"--gpu-architecture=compute_{major}{minor}".encode()
    opts = (ctypes.c_char_p * 1)(arch)
    if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return None
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    _ = torch.zeros(1, device="cuda")
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    if nvcuda.cuModuleLoadData(ctypes.byref(mod), ptx) != 0:
        return None
    if nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"hybrid_impulse_ode_lookahead_f32") != 0:
        return None
    return nvcuda, fn


def simulate_tumor_ode_lookahead_tcp_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    mask: Tensor,
    sched_idx: Tensor,
    base: SiteKineticsParams,
    kin: dict[str, Tensor],
    dt_sub: float = 0.5,
) -> Tensor:
    """Fast FP32 CUDA lookahead returning tcp_eot [B] in float64 (CPU fallback uses FP64)."""
    b_sz = int(sched_idx.shape[0])
    if b_sz == 0:
        return torch.empty((0,), dtype=torch.float64, device=d_gy.device)
    maj, minr = torch.cuda.get_device_capability(d_gy.device) if d_gy.is_cuda else (0, 0)
    compiled = _compile_lookahead_f32(maj, minr) if d_gy.is_cuda else None
    if not d_gy.is_cuda or compiled is None:
        return simulate_tumor_ode_batched_params_cuda(
            d_gy, t_start_h, dose_rate_gy_h, mask, sched_idx, base,
            n0=kin["n0_default"], alpha_s=kin["alpha_s"], rho_t_gy=kin["rho_t_gy"],
            t_k_h=kin["t_k_h"], t_eff_h=kin["t_eff_h"], t_half_t_h=kin["t_half_t_h"],
            oer_alpha=kin["oer_alpha"], oer_beta=kin["oer_beta"],
            f_s0=kin["f_s0"], f_r0=kin["f_r0"], f_h0=kin["f_h0"], dt_sub=dt_sub,
        ).tcp_eot

    nvcuda, fn = compiled
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        d32, t32, dr32 = d.to(torch.float32).contiguous(), t.to(torch.float32).contiguous(), dr.to(torch.float32).contiguous()  # noqa: E501
        m_u8 = m.to(torch.uint8).contiguous()
        s_idx = sched_idx.to(torch.int64).contiguous()
        n0 = kin["n0_default"].to(torch.float32)
        al = kin["alpha_s"].to(torch.float32)
        bt = al / kin["rho_t_gy"].to(torch.float32)
        mu = math.log(2.0) / kin["t_half_t_h"].to(torch.float32)
        rr = torch.full_like(n0, base.rho_r)
        p_all = torch.stack((
            1.0 / (base.k_cap_mult * n0), 1.0 / n0, math.log(2.0) / kin["t_eff_h"].to(torch.float32),  # noqa: E501
            torch.full_like(n0, base.psi_r), torch.full_like(n0, math.log(2.0) / base.t_reox_h),
            torch.full_like(n0, base.gamma_shrink), rr, 1.0 - rr, n0,
            kin["f_s0"].to(torch.float32), kin["f_r0"].to(torch.float32), kin["f_h0"].to(torch.float32),  # noqa: E501
            al, bt, base.kappa_r * al, (base.kappa_r**2) * bt,
            al / kin["oer_alpha"].to(torch.float32), bt / (kin["oer_beta"].to(torch.float32) ** 2),
            kin["t_k_h"].to(torch.float32), mu,
        ), dim=0).contiguous()
        out_tcp = torch.empty((b_sz,), dtype=torch.float32, device=d.device)
        ptrs: list[Any] = [
            ctypes.c_void_p(x.data_ptr())
            for x in (d32, t32, dr32, m_u8, s_idx, p_all, out_tcp)
        ] + [ctypes.c_int(b_sz), ctypes.c_int(int(d.shape[1])), ctypes.c_float(dt_sub)]
        args = (ctypes.c_void_p * len(ptrs))(*(ctypes.addressof(v) for v in ptrs))
        block = 256
        grid = (b_sz + block - 1) // block
        stream = ctypes.c_void_p(torch.cuda.current_stream(d.device).cuda_stream)
        rc = nvcuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, args, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with code {rc}")
        return out_tcp.to(torch.float64)
