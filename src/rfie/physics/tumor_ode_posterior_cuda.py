"""Indexed-schedule batched-parameter NVRTC FP64 CUDA kernel for Phase 4A posterior eval."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from rfie.physics.repair_cuda import validate_schedule_tensors
from rfie.physics.tumor_ode_cuda import BatchedSiteKinetics, SiteKineticsParams, TumorOdeResult
from rfie.physics.tumor_ode_fused_cuda import _find_nvrtc_and_cuda, simulate_tumor_ode_fused_cuda


@dataclass(frozen=True)
class PosteriorTumorOdeResult(TumorOdeResult):
    """TumorOdeResult with explicit impulse-transfer and beam-off volume-jump diagnostics."""

    max_impulse_transfer_err: float = 0.0
    max_beam_off_vol_jump: float = 0.0


_POSTERIOR_CUDA_SRC = r"""
extern "C" __global__ void hybrid_impulse_ode_indexed_f64(
    const double* __restrict__ d_gy,
    const double* __restrict__ t_h,
    const double* __restrict__ dr_h,
    const unsigned char* __restrict__ mask,
    const long long* __restrict__ sched_idx,
    const double* __restrict__ p_all,
    double* __restrict__ out_ns,
    double* __restrict__ out_nr,
    double* __restrict__ out_nh,
    double* __restrict__ out_nd,
    double* __restrict__ out_mt,
    double* __restrict__ out_imp_err,
    double* __restrict__ out_vj,
    const int B,
    const int n_fx,
    const double dt_sub,
    const double eta_d,
    const double phi_stroma,
    const double eta_transfer
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int s_row = (int)sched_idx[b] * n_fx;

    const double ik = p_all[0 * B + b], in0 = p_all[1 * B + b], lte = p_all[2 * B + b];
    const double pr = p_all[3 * B + b], ltr = p_all[4 * B + b], gs = p_all[5 * B + b];
    const double rr = p_all[6 * B + b], omrr = p_all[7 * B + b], ltc = p_all[8 * B + b];
    const double n0 = p_all[9 * B + b], fs0 = p_all[10 * B + b], fr0 = p_all[11 * B + b];
    const double fh0 = p_all[12 * B + b], alpha_s = p_all[13 * B + b], beta_s = p_all[14 * B + b];
    const double a_r = p_all[15 * B + b], b_r = p_all[16 * B + b];
    const double a_h = p_all[17 * B + b], b_h = p_all[18 * B + b];
    const double t_k = p_all[19 * B + b], mu_t = p_all[20 * B + b];

    double ns = fs0 * n0, nr = fr0 * n0, nh = fh0 * n0, nd = 0.0, mt = 0.0;
    double prev_end = (n_fx > 0) ? t_h[s_row] : 0.0;
    double max_imp_err = 0.0, max_vj = 0.0;

    for (int i = 0; i < n_fx; ++i) {
        const int idx = s_row + i;
        if (!mask[idx]) continue;
        const double ti = t_h[idx];
        const double seg_end = (ti > prev_end) ? ti : prev_end;
        const double dur1 = fmax(fmin(seg_end, t_k) - prev_end, 0.0);
        const double dur2 = fmax(seg_end - fmax(prev_end, t_k), 0.0);
        const double gap = fmax(seg_end - prev_end, 0.0);

        for (int seg = 0; seg < 2; ++seg) {
            const double dur = (seg == 0) ? dur1 : dur2;
            if (dur <= 0.0) continue;
            const int repop = seg;
            const int steps = (int)ceil(dur / dt_sub);
            const double h = dur / (double)steps;
            const double h2 = 0.5 * h, h6 = h / 6.0;
            double cs = 0.0, cr = 0.0, ch = 0.0, cd = 0.0;
            for (int st = 0; st < steps; ++st) {
                double k1s, k1r, k1h, k1d, k2s, k2r, k2h, k2d;
                double k3s, k3r, k3h, k3d, k4s, k4r, k4h, k4d;
                double s_v, r_v, h_v, d_v, nt, ls, lr, kr_h;
                #define RHS_EVAL(KS, KR, KH, KD, SV, RV, HV, DV) \
                    s_v = (SV); r_v = (RV); h_v = (HV); d_v = (DV); \
                    nt = s_v + r_v + h_v; \
                    if (repop) { ls = lte * fmax(1.0 - nt * ik, 0.0); lr = pr * ls; } \
                    else { ls = 0.0; lr = 0.0; } \
                    kr_h = ltr * (1.0 + gs * fmax(1.0 - nt * in0, 0.0)) * h_v; \
                    KS = ls * s_v + omrr * kr_h; KR = lr * r_v + rr * kr_h; \
                    KH = -kr_h; KD = -ltc * d_v;
                RHS_EVAL(k1s, k1r, k1h, k1d, ns, nr, nh, nd)
                RHS_EVAL(k2s, k2r, k2h, k2d, ns+h2*k1s, nr+h2*k1r, nh+h2*k1h, nd+h2*k1d)
                RHS_EVAL(k3s, k3r, k3h, k3d, ns+h2*k2s, nr+h2*k2r, nh+h2*k2h, nd+h2*k2d)
                RHS_EVAL(k4s, k4r, k4h, k4d, ns+h*k3s, nr+h*k3r, nh+h*k3h, nd+h*k3d)
                #undef RHS_EVAL
                const double ds = h6 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) - cs;
                const double dr = h6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) - cr;
                const double dh = h6 * (k1h + 2.0 * k2h + 2.0 * k3h + k4h) - ch;
                const double dd = h6 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d) - cd;
                const double ns_n = fmax(ns + ds, 0.0), nr_n = fmax(nr + dr, 0.0);
                const double nh_n = fmax(nh + dh, 0.0), nd_n = fmax(nd + dd, 0.0);
                cs = (ns_n - ns) - ds; cr = (nr_n - nr) - dr;
                ch = (nh_n - nh) - dh; cd = (nd_n - nd) - dd;
                ns = ns_n; nr = nr_n; nh = nh_n; nd = nd_n;
            }
        }
        mt *= exp(-mu_t * gap);

        const double di = d_gy[idx];
        double slot_end = ti;
        if (di > 0.0) {
            const double tau_i = di / dr_h[idx];
            slot_end = ti + tau_i;
            const double x = mu_t * tau_i;
            const double phi_x = (fabs(x) < 1e-4)
                ? (1.0 - 0.5*x + (x*x)/6.0 - (x*x*x)/24.0 + (x*x*x*x)/120.0)
                : (-expm1(-x) / x);
            const double g_x = (fabs(x) < 1e-4)
                ? (1.0 - x/3.0 + (x*x)/12.0 - (x*x*x)/60.0 + (x*x*x*x)/360.0)
                : (2.0 * (x + expm1(-x)) / (x * x));
            const double dq = g_x * (di * di) + 2.0 * di * phi_x * mt;
            const double n_tot_pre = ns + nr + nh + nd;
            const double v_pre = (ns + nr + nh + eta_d * nd) / n0 + phi_stroma;
            const double ns_new = ns * exp(-(alpha_s * di + beta_s * dq));
            const double nr_new = nr * exp(-(a_r * di + b_r * dq));
            const double nh_new = nh * exp(-(a_h * di + b_h * dq));
            const double killed = (ns - ns_new) + (nr - nr_new) + (nh - nh_new);
            ns = ns_new; nr = nr_new; nh = nh_new; nd += eta_transfer * killed;
            const double n_tot_post = ns + nr + nh + nd;
            const double imp_err = fabs(n_tot_pre - n_tot_post) / fmax(n_tot_pre, 1e-12);
            if (imp_err > max_imp_err) max_imp_err = imp_err;
            const double v_post = (ns + nr + nh + eta_d * nd) / n0 + phi_stroma;
            const double vj = fabs(v_post - v_pre);
            if (vj > max_vj) max_vj = vj;
            mt = mt * exp(-x) + di * phi_x;
        }
        if (slot_end > prev_end) prev_end = slot_end;
    }
    out_ns[b] = ns; out_nr[b] = nr; out_nh[b] = nh; out_nd[b] = nd; out_mt[b] = mt;
    out_imp_err[b] = max_imp_err; out_vj[b] = max_vj;
}
"""


@lru_cache(maxsize=4)
def _compile_posterior_kernel(major: int, minor: int) -> tuple[ctypes.CDLL, ctypes.c_void_p] | None:
    libs = _find_nvrtc_and_cuda()
    if libs is None:
        return None
    nvrtc, nvcuda = libs
    prog = ctypes.c_void_p()
    src_b = _POSTERIOR_CUDA_SRC.encode("utf-8")
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"ode_post.cu", 0, None, None) != 0:
        return None
    arch = f"--gpu-architecture=compute_{major}{minor}".encode()
    opts = (ctypes.c_char_p * 2)(arch, b"--fmad=false")
    if nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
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
    if nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"hybrid_impulse_ode_indexed_f64") != 0:
        return None
    return nvcuda, fn


def simulate_tumor_ode_batched_params_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    mask: Tensor,
    sched_idx: Tensor,
    base: SiteKineticsParams,
    *,
    n0: Tensor,
    alpha_s: Tensor,
    rho_t_gy: Tensor,
    t_k_h: Tensor,
    t_eff_h: Tensor,
    t_half_t_h: Tensor,
    oer_alpha: Tensor,
    oer_beta: Tensor,
    f_s0: Tensor,
    f_r0: Tensor,
    f_h0: Tensor,
    dt_sub: float = 0.25,
    eta_transfer: float = 1.0,
) -> PosteriorTumorOdeResult:
    """Evaluate B (schedule, draw) pairs indexed via sched_idx[B] into [C, K] schedules."""
    b_sz = int(sched_idx.shape[0])
    if b_sz == 0:
        r0 = simulate_tumor_ode_fused_cuda(
            d_gy[:0], t_start_h[:0], dose_rate_gy_h[:0], base, mask=mask[:0], dt_sub=dt_sub
        )
        return PosteriorTumorOdeResult(
            n_s=r0.n_s, n_r=r0.n_r, n_h=r0.n_h, n_d=r0.n_d, n_surv=r0.n_surv,
            tcp_eot=r0.tcp_eot, m_t=r0.m_t,
            max_mass_conservation_err=r0.max_mass_conservation_err, max_vol_jump=r0.max_vol_jump,
            max_impulse_transfer_err=r0.max_mass_conservation_err,
            max_beam_off_vol_jump=r0.max_vol_jump,
        )

    maj, minr = torch.cuda.get_device_capability(d_gy.device) if d_gy.is_cuda else (0, 0)
    compiled = _compile_posterior_kernel(maj, minr) if d_gy.is_cuda else None
    if not d_gy.is_cuda or compiled is None:
        bk = BatchedSiteKinetics(
            base=base, n0_default=n0, alpha_s=alpha_s, rho_t_gy=rho_t_gy,
            t_k_h=t_k_h, t_eff_h=t_eff_h, t_half_t_h=t_half_t_h,
            oer_alpha=oer_alpha, oer_beta=oer_beta, f_s0=f_s0, f_r0=f_r0, f_h0=f_h0,
        )
        rf = simulate_tumor_ode_fused_cuda(
            d_gy[sched_idx], t_start_h[sched_idx], dose_rate_gy_h[sched_idx],
            bk, mask=mask[sched_idx], dt_sub=dt_sub,
        )
        imp_err = rf.max_mass_conservation_err
        if eta_transfer != 1.0:
            killed_est = torch.clamp(n0 - rf.n_surv, min=0.0)
            nd_pert = rf.n_d * eta_transfer
            imp_err = float(
                (abs(1.0 - eta_transfer) * killed_est / torch.clamp(n0, min=1e-12))
                .max().item()
            )
            return PosteriorTumorOdeResult(
                n_s=rf.n_s, n_r=rf.n_r, n_h=rf.n_h, n_d=nd_pert, n_surv=rf.n_surv,
                tcp_eot=rf.tcp_eot, m_t=rf.m_t,
                max_mass_conservation_err=imp_err, max_vol_jump=rf.max_vol_jump,
                max_impulse_transfer_err=imp_err, max_beam_off_vol_jump=rf.max_vol_jump,
            )
        return PosteriorTumorOdeResult(
            n_s=rf.n_s, n_r=rf.n_r, n_h=rf.n_h, n_d=rf.n_d, n_surv=rf.n_surv,
            tcp_eot=rf.tcp_eot, m_t=rf.m_t,
            max_mass_conservation_err=imp_err, max_vol_jump=rf.max_vol_jump,
            max_impulse_transfer_err=imp_err, max_beam_off_vol_jump=rf.max_vol_jump,
        )

    nvcuda, fn = compiled
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(
            d_gy.to(torch.float64), t_start_h.to(torch.float64),
            dose_rate_gy_h.to(torch.float64), mask,
        )
        d, t, dr = d.contiguous(), t.contiguous(), dr.contiguous()
        m_u8 = m.to(torch.uint8).contiguous()
        s_idx = sched_idx.to(torch.int64).contiguous()
        n_fx = int(d.shape[1])
        dt, dev = torch.float64, d.device

        beta_s = alpha_s / rho_t_gy
        mu_t = math.log(2.0) / t_half_t_h
        rr = torch.full_like(n0, base.rho_r)
        p_all = torch.stack((
            1.0 / (base.k_cap_mult * n0), 1.0 / n0, math.log(2.0) / t_eff_h,
            torch.full_like(n0, base.psi_r),
            torch.full_like(n0, math.log(2.0) / base.t_reox_h),
            torch.full_like(n0, base.gamma_shrink), rr, 1.0 - rr,
            torch.full_like(n0, math.log(2.0) / base.t_clear_h),
            n0, f_s0, f_r0, f_h0, alpha_s, beta_s,
            base.kappa_r * alpha_s, (base.kappa_r**2) * beta_s,
            alpha_s / oer_alpha, beta_s / (oer_beta**2), t_k_h, mu_t,
        ), dim=0).contiguous()

        out_ns = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nr = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nh = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nd = torch.empty((b_sz,), dtype=dt, device=dev)
        out_mt = torch.empty((b_sz,), dtype=dt, device=dev)
        out_imp = torch.empty((b_sz,), dtype=dt, device=dev)
        out_vj = torch.empty((b_sz,), dtype=dt, device=dev)
        ptrs: list[Any] = [
            ctypes.c_void_p(x.data_ptr())
            for x in (
                d, t, dr, m_u8, s_idx, p_all,
                out_ns, out_nr, out_nh, out_nd, out_mt, out_imp, out_vj,
            )
        ]
        ptrs.extend([
            ctypes.c_int(b_sz), ctypes.c_int(n_fx), ctypes.c_double(dt_sub),
            ctypes.c_double(base.eta_d), ctypes.c_double(base.phi_stroma),
            ctypes.c_double(eta_transfer),
        ])
        args = (ctypes.c_void_p * len(ptrs))(*(ctypes.addressof(v) for v in ptrs))
        block = 128
        grid = (b_sz + block - 1) // block
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = nvcuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, args, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with code {rc}")
        n_surv = out_ns + out_nr + out_nh
        max_imp = float(out_imp.max().item())
        max_vj = float(out_vj.max().item())
        return PosteriorTumorOdeResult(
            n_s=out_ns, n_r=out_nr, n_h=out_nh, n_d=out_nd,
            n_surv=n_surv, tcp_eot=torch.exp(-n_surv), m_t=out_mt,
            max_mass_conservation_err=max_imp, max_vol_jump=max_vj,
            max_impulse_transfer_err=max_imp, max_beam_off_vol_jump=max_vj,
        )
